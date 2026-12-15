"""
viewer_page.py -- one HTML page to compare each fit with its decoded "3D video" versions.

    python code/compress/viewer_page.py [--out data/compression] [--page data/compression/grid_video_viewer.html]

Reads the results of grid_video.py (OUT/<fit>/results.json and the bitstreams next to it),
decodes every bitstream again with ffmpeg (decoding only: the bytes are the ones measured),
and writes a single HTML file that opens from disk. The page rebuilds the meshes in the
browser from the grid values, with the same lattice, case table, face decider and welding
as grid_marching.extract_topology (the case table is exported from core.marching), so only
the grids are stored, not meshes:

  A    the fit after the band (grid_video.band): the same mesh as the fit, float32.
  B    a decoded grid: the integers the decoder gave, stored as the difference from the
       integers that went into the encoder (quantize(A or the raw fit, range, bits)), which
       are stored once per bit depth. The page dequantizes them as grid_video.dequantize.

Per fit everything is packed into one binary blob (zlib, base64) that the page inflates
with DecompressionStream when the fit is picked. The layout of each blob and the measured
numbers (bytes, surface change, pieces, ...) are in a JSON block.
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_CODE = str(_Path(__file__).resolve().parents[1])
if _CODE not in _sys.path:
    _sys.path.insert(0, _CODE)

import argparse
import base64
import json
import subprocess
import time
import zlib
from pathlib import Path

import numpy as np

from compress.grid_video import (FORMAT, Reference, band, from_frames, load_grid_fit, pix_fmt, quantize, to_frames,
                                 volumes)
from core.cube import CORNER_IJK, CUBE_EDGES
from core.marching import FACE_CORNERS, _case_triangles
from core.paths import DATA, REPO

TEMPLATE = _Path(__file__).with_name("viewer.html")
ROW_KEYS = ("codec", "kind", "bits", "q", "layout", "axis", "band", "bytes", "bytes_parts", "rms_cells", "max_cells",
            "pieces", "watertight", "faces", "identical", "flipped", "encode_s")


def case_table() -> dict:
    """{config * 64 + decisions: flat edge ids} for every config and every choice on its
    ambiguous faces (the only faces whose decision bit _mesh_cells can set)."""
    out = {}
    for config in range(256):
        inside = np.array([(config >> n) & 1 for n in range(8)], bool)
        fin = inside[FACE_CORNERS]
        amb = (fin[:, 0] == fin[:, 2]) & (fin[:, 1] == fin[:, 3]) & (fin[:, 0] != fin[:, 1])
        faces = np.flatnonzero(amb)
        for s in range(1 << len(faces)):
            dec = sum(1 << int(f) for i, f in enumerate(faces) if (s >> i) & 1)
            tris = _case_triangles(config, dec)
            if tris:
                out[config * 64 + dec] = [int(e) for t in tris for e in t]
    return out


class Blob:
    """Arrays packed one after another (each 8-byte aligned); index name -> [offset, dtype, length]."""

    def __init__(self):
        self.parts, self.off, self.index = [], 0, {}

    def add(self, name, a):
        a = np.ascontiguousarray(a)
        b = a.tobytes()
        self.index[name] = [self.off, a.dtype.str.lstrip("<|"), int(a.size)]
        b += b"\0" * (-len(b) % 8)
        self.parts.append(b)
        self.off += len(b)

    def pack(self) -> str:
        return base64.b64encode(zlib.compress(b"".join(self.parts), 9)).decode("ascii")


def planes(r: np.ndarray) -> np.ndarray:
    """int residual -> zigzag uint16, written as its low bytes then its high bytes (deflates
    much better than interleaved int16: the high bytes are almost all 0)."""
    z = ((r.astype(np.int32) << 1) ^ (r.astype(np.int32) >> 31)).astype(np.uint16).ravel()
    return np.concatenate([(z & 0xFF).astype(np.uint8), (z >> 8).astype(np.uint8)])


def decode(path: Path, codec, bits, frames_shape) -> np.ndarray:
    n, H, W, k = frames_shape
    dt = np.uint8 if bits == 8 else np.dtype("<u2")
    out = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", FORMAT[codec], "-i", str(path),
                          "-f", "rawvideo", "-pix_fmt", pix_fmt(k, bits), "-"], check=True, capture_output=True).stdout
    dec = np.frombuffer(out, dt).reshape(-1, k, H, W).transpose(0, 2, 3, 1)
    if len(dec) != n:
        raise RuntimeError(f"{path}: {len(dec)} frames, expected {n}")
    return dec.astype(np.uint16)


def export_fit(work: Path, cloud: dict):
    res = json.load(open(work / "results.json"))
    info, rows = res["info"], res["rows"]
    fit = Path(info["fit"]) if Path(info["fit"]).is_absolute() else REPO / info["fit"]
    model, p, d = load_grid_fit(fit)
    ref = Reference(model, p, info["depth"], n=500)
    b = band(model, p, ref)
    assert b["exact"], info["name"]
    vols_band, vols_raw = volumes(model, b["q"]), volumes(model, p)
    ranges = {"G": b["T"]}
    if "D" in vols_band:
        ranges["D"] = max(float(np.abs(vols_band["D"]).max()), 1e-12)
    raw_ranges = {"G": info["max_abs_G"], **({"D": float(np.abs(vols_raw["D"]).max())} if "D" in vols_raw else {})}

    blob = Blob()
    for k, v in vols_band.items():
        blob.add(f"A/{k}", v.astype(np.float32).ravel())
    refs = {}

    def reference(bits, use_band, key):
        name = f"ref/{bits}/{'band' if use_band else 'raw'}/{key}"
        if name not in refs:
            vols, rng = (vols_band, ranges) if use_band else (vols_raw, raw_ranges)
            refs[name] = quantize(vols[key], rng[key], bits)
            blob.add(name, refs[name].ravel())
        return name

    out_rows = []
    for i, r in enumerate(rows):
        row = {k: r[k] for k in ROW_KEYS if k in r}
        if r.get("signs"):
            row["signs"] = True
        if "codec" in r or r.get("kind") == "quantized+xz":
            use_band, bits = r["band"], r["bits"]
            rng = ranges if use_band else raw_ranges
            row["range"] = {k: rng[k] for k in vols_band}
            row["ref"] = {k: reference(bits, use_band, k) for k in vols_band}
            if "codec" in r and not r.get("signs"):
                row["res"] = {}
                for k in vols_band:
                    qref = refs[row["ref"][k]]
                    fr = to_frames(qref, r["axis"], r["layout"])
                    tag = (f"{k}_{r['codec']}_{bits}b_q{r['q']}_{r['layout']}_{r['axis']}"
                           f"{'' if use_band else '_noband'}.{FORMAT[r['codec']]}")
                    dec = from_frames(decode(work / tag, r["codec"], bits, fr.shape), qref.shape, r["axis"], r["layout"])
                    res_ = dec.astype(np.int32) - qref.astype(np.int32)
                    if res_.any():
                        name = f"res/{i}/{k}"
                        blob.add(name, planes(res_))
                        row["res"][k] = name
        out_rows.append(row)
    g = model.grid
    meta = {"name": info["name"], "model": info["model"], "dims": list(g.dims), "lo": list(map(float, g.lo_np)),
            "h": float(g.h), "depth": info["depth"], "values": info["values"], "faces": info["faces"],
            "band_G": info["band_G"], "band_D": info["band_D"], "T": info["T"], "max_abs_G": info["max_abs_G"],
            "sign_bytes": info["sign_bytes"], "fit_error": {k: (info.get("fit_error") or {}).get(k) for k in
                                                             ("rms", "rms_in_cells", "rms_floor", "surface_pieces")},
            "rows": out_rows, "blob": blob.index, "cloud_check": cloud.get(info["name"])}
    return meta, blob.pack()


def safe(text: str) -> str:
    return text.replace("<", "\\u003c")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default=str(DATA / "compression"), help="the folder grid_video.py wrote")
    ap.add_argument("--page", default=None, help="the HTML file to write (default OUT/grid_video_viewer.html)")
    args = ap.parse_args()
    out = Path(args.out)
    page = Path(args.page) if args.page else out / "grid_video_viewer.html"
    cc = out / "cloud_check.json"
    cloud = {r["name"]: r for r in json.load(open(cc))} if cc.exists() else {}
    fits, blocks = [], []
    for work in sorted(p.parent for p in out.glob("*/results.json")):
        t0 = time.time()
        meta, packed = export_fit(work, cloud)
        meta["id"] = f"f{len(fits)}"
        fits.append(meta)
        blocks.append(f'<script type="application/octet-stream" id="blob:{meta["id"]}">{packed}</script>')
        print(f"{meta['name']}: {len(packed) / 1e6:.2f} MB, {time.time() - t0:.1f} s", flush=True)
    data = {"fits": fits, "cases": case_table(), "corner_ijk": CORNER_IJK.tolist(), "cube_edges": CUBE_EDGES.tolist(),
            "face_corners": FACE_CORNERS.tolist(), "built": time.strftime("%Y-%m-%d")}
    html = TEMPLATE.read_text(encoding="utf-8")
    assert html.count("/*__DATA__*/null") == 1 and html.count("<!--__BLOBS__-->") == 1
    html = html.replace("/*__DATA__*/null", safe(json.dumps(data, separators=(",", ":"))))
    html = html.replace("<!--__BLOBS__-->", "\n".join(blocks))
    page.write_text(html, encoding="utf-8")
    print(f"{page}: {page.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
