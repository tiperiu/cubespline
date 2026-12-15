"""
grid_video.py -- store a grid fit as a short video and measure what the codec does to
the surface.

    python code/compress/grid_video.py data/work/stanford/fits/bunny_10000:32:scalar:chamfer.json
    python code/compress/grid_video.py FIT ... --out data/compression --jobs 4

The vertex lattice of a grid holds (nx+1)(ny+1)(nz+1) values of G, and for the warp
model 3 numbers of D per vertex. Cut along one axis (z by default), each slice is one
frame: monochrome for G, YUV 4:4:4 for (Dx, Dy, Dz). The values are quantized to 8-16
bits and coded with ffmpeg (x264, x265, AV1 through libaom, FFV1 lossless); the decoded
grid is meshed and its surface compared with the surface of the original grid.

The band (done before coding). The surface depends only on part of the values:
  scalar  a trilinear cell lies between its smallest and largest corner value, so a cell
          whose corners share a sign has no surface. Only the corners of the cells with
          surface (the band) matter; elsewhere only the sign does. G is clamped to
          [-T, T], T = max |G| over the band: the band is unchanged, the other values
          keep their sign, and the mesh stays the same.
  warp    D matters at the corners of the candidate cells, G at the vertices of the
          cells their warped boxes reach (grid_marching.candidate_cells). Elsewhere D is
          set to 0 and G clamped. That alone is not exact (a cell without surface can be
          moved, or a clamped value can change the sign of G inside a cell), so the mesh
          is compared with the original one and the band grown by the cells that
          gained surface until the mesh is the same.

Signs. A lossy codec can flip the sign of a value near 0 and add or remove small surface
pieces. Each result is also given with the signs of G stored losslessly (one bit per
vertex, xz/zstd; as in Tang et al., Deep Implicit Volume Compression, CVPR 2020): after
decoding, a value with the wrong sign is set to one quantization step on the right side.

The surface error is the RMS and the maximum of the point-to-mesh distance between
the two meshes, both ways (4000 samples on each), in cells, plus the number of surface
pieces and the watertightness check.
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_CODE = str(_Path(__file__).resolve().parents[1])          # .../code: makes `import core...` work
if _CODE not in _sys.path:                                  # when this file is run as a script
    _sys.path.insert(0, _CODE)

import argparse
import json
import lzma
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from compression import zstd                               # standard library (Python 3.14)
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

import optimization.optimize as O
from core.geometry import count_pieces, point_mesh_dist2
from core.paths import DATA
from grid.grid import DT, Grid, GridModel
from grid.grid_marching import candidate_cells, extract_topology, mesh_check

AXES = {"z": 0, "y": 1, "x": 2}        # axis of the [c, b, a] lattice array the frames are cut along
FORMAT = {"x264": "h264", "x265": "hevc", "av1": "obu", "ffv1": "nut"}   # elementary streams (least overhead)
BITS = {"x264": (8, 10), "x265": (8,), "av1": (8, 10, 12), "ffv1": (8, 10, 12, 16)}  # this ffmpeg build


# ------------------------------------------------------------------ fits and meshes

def load_grid_fit(path):
    with open(path) as fh:
        d = json.load(fh)
    model = GridModel(Grid.from_dict(d["grid"]), d["model"])
    return model, torch.as_tensor(d["params"], dtype=DT), d


@dataclass
class Mesh:
    V: torch.Tensor
    F: np.ndarray


def mesh(model: GridModel, p, depth) -> Mesh:
    topo = extract_topology(model, p, depth)
    F = np.asarray(topo.F)
    V = topo.vertices(p).detach() if len(F) else torch.zeros(0, 3, dtype=DT)
    return Mesh(V, F)


def same_mesh(a: Mesh, b: Mesh, tol) -> bool:
    return a.F.shape == b.F.shape and np.array_equal(a.F, b.F) and (
        not len(a.V) or float((a.V - b.V).abs().max()) <= tol)


class Reference:
    """The original grid's mesh and its surface samples."""

    def __init__(self, model, p, depth, n=4000):
        self.model, self.depth, self.n = model, depth, n
        self.mesh = mesh(model, p, depth)
        self.S = O.surface_samples(self.mesh.V, self.mesh.F, n, torch.Generator().manual_seed(3))

    def compare(self, q) -> dict:
        """Surface of parameters q against the reference surface (distances in cells)."""
        m = mesh(self.model, q, self.depth)
        if not len(m.F):
            return {"empty": True, "pieces": 0, "watertight": False}
        S = O.surface_samples(m.V, m.F, self.n, torch.Generator().manual_seed(4))
        d_ab = point_mesh_dist2(self.S, m.V, m.F, chunk=1024).sqrt().numpy()
        d_ba = point_mesh_dist2(S, self.mesh.V, self.mesh.F, chunk=1024).sqrt().numpy()
        h = self.model.grid.h
        return {"rms_cells": float(np.sqrt((np.mean(d_ab ** 2) + np.mean(d_ba ** 2)) / 2)) / h,
                "max_cells": float(max(d_ab.max(), d_ba.max())) / h,
                "pieces": count_pieces(m.F), "watertight": bool(mesh_check(m.V, m.F, self.model.grid)["ok"]),
                "faces": len(m.F), "identical": same_mesh(self.mesh, m, 1e-9 * h)}


# ------------------------------------------------------------------ the band

def _corner_mask(grid: Grid, cells) -> np.ndarray:
    m = np.zeros(grid.num_vertices, bool)
    if len(cells):
        m[grid.cell_corner_ids(cells).ravel()] = True
    return m


def _box_vertex_mask(grid: Grid, D: np.ndarray, cells) -> np.ndarray:
    """Vertices of the cells that the warped boxes of `cells` reach (as in candidate_cells)."""
    nx, ny, nz = grid.vdims
    M = np.zeros((nz, ny, nx), bool)                                    # [c, b, a]
    if len(cells):
        n = np.array(grid.dims)
        Dc = D[grid.cell_corner_ids(cells)]
        blo = np.clip(cells + Dc.min(1), 0, n)
        bhi = np.clip(cells + 1 + Dc.max(1), 0, n)
        for lo, hi in zip(np.floor(blo).astype(int), np.ceil(bhi).astype(int)):
            M[lo[2]:hi[2] + 1, lo[1]:hi[1] + 1, lo[0]:hi[0] + 1] = True
    return M.ravel()


def simplify(model: GridModel, p, gmask, dmask):
    """G clamped to [-T, T] (T = max |G| on gmask), D set to 0 off dmask."""
    G, D = model.split(p.detach())
    T = float(G[torch.as_tensor(gmask)].abs().max())
    G = G.clamp(-T, T)
    if D is not None:
        D = D.clone()
        D[torch.as_tensor(~dmask)] = 0
    return model.join(G, D), T


def band(model: GridModel, p, ref: Reference, max_rounds=10) -> dict:
    """The simplified parameters and the band (see the module docstring)."""
    g = model.grid
    cells = candidate_cells(model, p)
    G, D = model.split(p.detach())
    Dn = None if D is None else D.numpy()
    if Dn is None:
        gmask, dmask = _corner_mask(g, cells), None
    else:
        gmask, dmask = _box_vertex_mask(g, Dn, cells), _corner_mask(g, cells)
    seen = {tuple(c) for c in cells}
    for rounds in range(1, max_rounds + 1):
        q, T = simplify(model, p, gmask, dmask)
        m = mesh(model, q, ref.depth)
        exact = same_mesh(ref.mesh, m, 1e-9 * g.h)
        new = np.array([c for c in candidate_cells(model, q) if tuple(c) not in seen], int).reshape(-1, 3)
        if exact or not len(new):
            break
        seen |= set(map(tuple, new))
        if Dn is None:
            gmask = gmask | _corner_mask(g, new)
        else:
            gmask, dmask = gmask | _box_vertex_mask(g, Dn, new), dmask | _corner_mask(g, new)
    return {"q": q, "T": T, "exact": exact, "rounds": rounds, "gmask": gmask, "dmask": dmask,
            "band_G": float(gmask.mean()), "band_D": None if dmask is None else float(dmask.mean())}


# ------------------------------------------------------------------ frames and codecs

def quantize(x, r, bits) -> np.ndarray:
    """[-r, r] -> integers 1 .. 2^bits - 1, with 0 -> 2^(bits-1) exactly."""
    m = 2 ** (bits - 1) - 1
    return (np.rint(np.clip(x / r, -1, 1) * m) + m + 1).astype(np.uint16)


def dequantize(q, r, bits) -> np.ndarray:
    m = 2 ** (bits - 1) - 1
    return (q.astype(np.float64) - m - 1) / m * r


def volumes(model: GridModel, p) -> dict:
    """{'G': (Z, Y, X, 1), 'D': (Z, Y, X, 3)} lattice arrays [c, b, a, channel]."""
    G, D = model.split(p.detach())
    nx, ny, nz = model.grid.vdims
    out = {"G": G.numpy().reshape(nz, ny, nx, 1)}
    if D is not None:
        out["D"] = D.numpy().reshape(nz, ny, nx, 3)
    return out


def from_volumes(model: GridModel, vols) -> torch.Tensor:
    D = vols["D"].reshape(-1, 3) if "D" in vols else None
    return model.join(vols["G"].reshape(-1), D)


def to_frames(vol, axis, layout):
    """Lattice array -> (frames, H, W, k), padded to even sizes by repeating the edge."""
    fr = np.moveaxis(vol, AXES[axis], 0)
    if layout == "mosaic":                                              # all slices tiled into one image
        n, H, W, k = fr.shape
        cols = int(np.ceil(np.sqrt(n)))
        rows = int(np.ceil(n / cols))
        tiles = np.concatenate([fr, np.repeat(fr[-1:], rows * cols - n, 0)])   # spare tiles: the last slice
        fr = tiles.reshape(rows, cols, H, W, k).transpose(0, 2, 1, 3, 4).reshape(1, rows * H, cols * W, k)
    n, H, W, k = fr.shape
    return np.pad(fr, ((0, 0), (0, H % 2), (0, W % 2), (0, 0)), mode="edge")


def from_frames(fr, shape, axis, layout):
    """Inverse of to_frames; shape is the lattice array's shape."""
    moved = np.moveaxis(np.empty(shape, bool), AXES[axis], 0).shape   # (n, H, W, k)
    n, H, W, k = moved
    if layout == "mosaic":
        cols = int(np.ceil(np.sqrt(n)))
        rows = int(np.ceil(n / cols))
        t = fr[0, :rows * H, :cols * W].reshape(rows, H, cols, W, k).transpose(0, 2, 1, 3, 4).reshape(-1, H, W, k)
        fr = t[:n]
    else:
        fr = fr[:, :H, :W]
    return np.moveaxis(fr, 0, AXES[axis])


def pix_fmt(k, bits):
    if k == 1:
        return {8: "gray", 10: "gray10le", 12: "gray12le", 16: "gray16le"}[bits]
    return {8: "yuv444p", 10: "yuv444p10le", 12: "yuv444p12le", 16: "yuv444p16le"}[bits]


def codec_args(codec, q):
    if codec == "x264":
        return ["-c:v", "libx264", "-preset", "veryslow", "-tune", "psnr", "-qp", str(q)]
    if codec == "x265":
        return ["-c:v", "libx265", "-preset", "veryslow", "-tune", "psnr",
                "-x265-params", "log-level=error:" + ("lossless=1:bframes=0" if q == 0 else f"qp={q}")]
        # lossless with B-frames changed a few values by 1 in some runs (monochrome, this build)
    if codec == "av1":
        return ["-c:v", "libaom-av1", "-cpu-used", "2", "-b:v", "0", "-crf", str(q)] + (
            ["-aom-params", "lossless=1"] if q == 0 else [])
    if codec == "ffv1":
        return ["-c:v", "ffv1", "-level", "3", "-g", "1", "-coder", "1", "-context", "1"]
    raise ValueError(codec)


def encode_decode(fr: np.ndarray, codec, bits, q, path: Path):
    """Frames (n, H, W, k) of integers -> (decoded frames, bytes, seconds)."""
    n, H, W, k = fr.shape
    dt = np.uint8 if bits == 8 else np.dtype("<u2")
    raw = np.ascontiguousarray(fr.transpose(0, 3, 1, 2)).astype(dt).tobytes()   # planar per frame
    fmt = pix_fmt(k, bits)
    t0 = time.time()
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", fmt,
                    "-s", f"{W}x{H}", "-r", "25", "-i", "-", *codec_args(codec, q), "-pix_fmt", fmt,
                    "-f", FORMAT[codec], str(path)], input=raw, check=True, capture_output=True)
    secs = time.time() - t0
    out = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", FORMAT[codec], "-i", str(path),
                          "-f", "rawvideo", "-pix_fmt", fmt, "-"], check=True, capture_output=True).stdout
    dec = np.frombuffer(out, dt).reshape(-1, k, H, W).transpose(0, 2, 3, 1)
    if len(dec) != n:
        raise RuntimeError(f"{path.name}: decoded {len(dec)} frames, expected {n}")
    return dec.astype(np.uint16), path.stat().st_size, secs


def xz(a: np.ndarray) -> int:
    """Bytes of the array after the better of xz (-9e) and zstd (level 22)."""
    raw = np.ascontiguousarray(a).tobytes()
    return min(len(lzma.compress(raw, preset=9 | lzma.PRESET_EXTREME)), len(zstd.compress(raw, level=22)))


# ------------------------------------------------------------------ the sweep

SWEEP = ([("ffv1", b, 0) for b in BITS["ffv1"]]
         + [("x264", b, q) for b in BITS["x264"] for q in (0, 10, 18, 26, 34, 42)]
         + [("x265", 8, q) for q in (0, 10, 18, 26, 34, 42)]
         + [("av1", b, q) for b in BITS["av1"] for q in (0, 12, 24, 36, 48, 60)])
EXTRA = ([("av1", 10, q, "video", "z", False) for q in (0, 12, 24, 36, 48)]        # without the band
         + [("x265", 8, q, "video", "z", False) for q in (0, 10, 18, 26, 34)]
         + [("av1", 10, q, "mosaic", "z", True) for q in (0, 12, 24, 36, 48)]       # one tiled image
         + [("x265", 8, q, "mosaic", "z", True) for q in (0, 10, 18, 26, 34)]
         + [("av1", 10, q, "video", ax, True) for ax in ("x", "y") for q in (12, 36)])


def run_fit(path, out_dir, depth=2, threads=2, quick=False):
    torch.set_num_threads(threads)
    path = Path(path)
    model, p, d = load_grid_fit(path)
    name = path.stem
    work = Path(out_dir) / name
    work.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    ref = Reference(model, p, depth)
    b = band(model, p, ref)
    nv = model.nv
    info = {"fit": str(path), "name": name, "model": model.kind, "dims": list(model.grid.dims),
            "values": model.n, "depth": depth, "faces": len(ref.mesh.F), "band_G": b["band_G"],
            "band_D": b["band_D"], "band_exact": b["exact"], "band_rounds": b["rounds"], "T": b["T"],
            "max_abs_G": float(model.split(p)[0].abs().max()), "fit_error": d.get("final_error")}
    rows = []

    def add(row, q_params=None, check=True):
        if check and q_params is not None:
            row.update(ref.compare(q_params))
        rows.append(row)
        print(f"  {name}: {row.get('codec', row.get('kind')):5s} {row.get('bits', '')!s:>2} q={row.get('q', '')!s:>2} "
              f"{row.get('layout', '')} {row.get('axis', '')} band={row.get('band', '')}: {row['bytes']:7d} B  "
              f"rms {row.get('rms_cells', float('nan')):.4f} max {row.get('max_cells', float('nan')):.3f} cells  "
              f"pieces {row.get('pieces')}  watertight {row.get('watertight')}", flush=True)

    # baselines: float32 and quantized values with xz
    add({"kind": "float32", "bytes": 4 * model.n}, check=False)
    add({"kind": "float32+xz", "bytes": xz(p.numpy().astype(np.float32))}, check=False)
    add({"kind": "band float32+xz", "bytes": xz(b["q"].numpy().astype(np.float32))}, b["q"])
    vols_band, vols_raw = volumes(model, b["q"]), volumes(model, p)
    ranges = {"G": b["T"]}
    if "D" in vols_band:
        ranges["D"] = max(float(np.abs(vols_band["D"]).max()), 1e-12)
    raw_ranges = {"G": info["max_abs_G"], **({"D": float(np.abs(vols_raw["D"]).max())} if "D" in vols_raw else {})}
    signs = vols_raw["G"] >= 0                                          # the band keeps every sign
    info["sign_bytes"] = sign_bytes = xz(np.packbits(signs.ravel()))

    def add_both(row, dec_vols, bits, rng):
        """The decoded grid as it is, and with the stored signs put back: a value whose
        sign changed is set to one quantization step on the right side."""
        add(dict(row), from_volumes(model, dec_vols))
        G = dec_vols["G"]
        wrong = (G >= 0) != signs
        eps = rng["G"] / (2 ** (bits - 1) - 1)
        fixed = {**dec_vols, "G": np.where(wrong, np.where(signs, eps, -eps), G)}
        add({**row, "signs": True, "bytes": row["bytes"] + sign_bytes, "flipped": int(wrong.sum())},
            from_volumes(model, fixed))

    for bits in (8, 10, 12, 16):
        for use_band in (True, False):
            vols, rng = (vols_band, ranges) if use_band else (vols_raw, raw_ranges)
            qv = {k: quantize(v, rng[k], bits) for k, v in vols.items()}
            nbytes = sum(xz(a.astype(np.uint8 if bits == 8 else np.uint16)) for a in qv.values())
            dq = {k: dequantize(a, rng[k], bits) for k, a in qv.items()}
            add_both({"kind": "quantized+xz", "bits": bits, "band": use_band, "bytes": nbytes}, dq, bits, rng)

    jobs = [(c, bb, q, "video", "z", True) for c, bb, q in SWEEP] + ([] if quick else EXTRA)
    for codec, bits, q, layout, axis, use_band in jobs:
        vols, rng = (vols_band, ranges) if use_band else (vols_raw, raw_ranges)
        dec_vols, nbytes, secs = {}, {}, 0.0
        for key, vol in vols.items():
            fr = to_frames(quantize(vol, rng[key], bits), axis, layout)
            tag = f"{key}_{codec}_{bits}b_q{q}_{layout}_{axis}{'' if use_band else '_noband'}.{FORMAT[codec]}"
            dec, nbytes[key], s = encode_decode(fr, codec, bits, q, work / tag)
            secs += s
            dec_vols[key] = dequantize(from_frames(dec, vol.shape, axis, layout), rng[key], bits)
        add_both({"codec": codec, "bits": bits, "q": q, "layout": layout, "axis": axis, "band": use_band,
                  "bytes": int(sum(nbytes.values())), "bytes_parts": nbytes, "encode_s": secs}, dec_vols, bits, rng)
    info["seconds"] = time.time() - t0
    result = {"info": info, "rows": rows}
    with open(work / "results.json", "w") as fh:
        json.dump(result, fh, indent=1)
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("fits", nargs="+", help="grid fit files (.json)")
    ap.add_argument("--out", default=str(DATA / "compression"), help="output folder (one subfolder per fit)")
    ap.add_argument("--depth", type=int, default=2, help="marching-cubes depth for the comparison")
    ap.add_argument("--jobs", type=int, default=1, help="fits run in parallel")
    ap.add_argument("--threads", type=int, default=2, help="torch threads per job")
    ap.add_argument("--quick", action="store_true", help="only the main sweep (no layouts, axes, no-band runs)")
    args = ap.parse_args()
    if args.jobs == 1:
        for f in args.fits:
            run_fit(f, args.out, args.depth, args.threads, args.quick)
    else:
        with ProcessPoolExecutor(args.jobs) as ex:
            for r in ex.map(run_fit, args.fits, [args.out] * len(args.fits), [args.depth] * len(args.fits),
                            [args.threads] * len(args.fits), [args.quick] * len(args.fits)):
                print(f"done {r['info']['name']} in {r['info']['seconds']:.0f} s", flush=True)


if __name__ == "__main__":
    main()
