"""
mesh_baseline.py -- the grids coded as video against triangle meshes, all measured against the scan.

    OMP_NUM_THREADS=4 python code/compress/mesh_baseline.py [--out data/compression] [--samples 100000] [--depth 2]

For each shape (bunny, armadillo):

  mesh       the scanned mesh, simplified with pyfqmr (quadric edge collapse) to 125 ... all
             of its triangles, each stored with Draco (DracoPy, compression level 10) at 7-16
             bits per coordinate: the usual way to store a surface in few bytes
  grid mesh  the mesh of each grid fit (marching cubes at --depth) stored with Draco: the
             grid's own surface kept as triangles instead of as a grid
  video      the grid fit itself (float32) and every run of grid_video.py without stored
             signs, decoded from the bitstreams it saved

Error: two-sided RMS distance to the scanned mesh, sqrt((mean d(S->scan)^2 + mean
d(scan->S)^2) / 2), each side from --samples points spread uniformly over the surface it
starts from, with exact point-to-triangle distances (pymeshlab), in cells of the 32^3 grids.
This is the scan itself, not the point cloud the grids were fitted to, so there is no floor
from the cloud's spacing. The bunny scan has holes in its base, which the closed grid surfaces
cover; that adds to their S->scan side (printed as to_scan / from_scan).

Writes OUT/mesh_baseline.json (with a summary per fit) and OUT/mesh_baseline.png.
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_CODE = str(_Path(__file__).resolve().parents[1])
if _CODE not in _sys.path:
    _sys.path.insert(0, _CODE)

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch                 # before pymeshlab: imported after it, torch crashes (two OpenMP runtimes)

import DracoPy
import pyfqmr
import pymeshlab

from compress.grid_video import (FORMAT, Reference, band, dequantize, from_frames, from_volumes, load_grid_fit, mesh,
                                 quantize, to_frames, volumes)
from compress.viewer_page import decode
from core.paths import DATA, REPO

SCANS = DATA / "work" / "stanford"
TRIANGLES = (125, 250, 500, 1000, 2000, 4000, 8000, 16000, 32000, 64000, 128000)
DRACO_BITS = (7, 8, 9, 10, 11, 12, 14, 16)


def scan(shape):
    z = np.load(SCANS / f"{shape}_mesh.npz")
    return np.asarray(z["V"], np.float64), np.asarray(z["F"], np.int64)


class Ruler:
    """Two-sided RMS distance to one fixed mesh (the scan)."""

    def __init__(self, V, F, samples):
        self.V, self.F, self.n = np.ascontiguousarray(V, np.float64), np.ascontiguousarray(F, np.int32), samples

    def __call__(self, V, F) -> dict:
        ms = pymeshlab.MeshSet()
        ms.add_mesh(pymeshlab.Mesh(vertex_matrix=np.ascontiguousarray(V, np.float64),
                                   face_matrix=np.ascontiguousarray(F, np.int32)))
        ms.add_mesh(pymeshlab.Mesh(vertex_matrix=self.V, face_matrix=self.F))
        kw = dict(samplevert=False, sampleface=True, samplenum=self.n, maxdist=pymeshlab.PercentageValue(100))
        a = ms.get_hausdorff_distance(sampledmesh=0, targetmesh=1, **kw)
        b = ms.get_hausdorff_distance(sampledmesh=1, targetmesh=0, **kw)
        return {"rms": float(np.sqrt((a["RMS"] ** 2 + b["RMS"] ** 2) / 2)), "to_scan": float(a["RMS"]),
                "from_scan": float(b["RMS"]), "max": float(max(a["max"], b["max"]))}


def cells(e: dict, h) -> dict:
    return {"rms_cells": e["rms"] / h, "to_scan_cells": e["to_scan"] / h, "from_scan_cells": e["from_scan"] / h,
            "max_cells": e["max"] / h}


def draco_encode(V, F, bits) -> bytes:
    return DracoPy.encode(np.ascontiguousarray(V, np.float32), np.ascontiguousarray(F, np.uint32),
                          quantization_bits=bits, compression_level=10)


def draco_decode(buf):
    m = DracoPy.decode(buf)
    return np.asarray(m.points, np.float64), np.asarray(m.faces, np.int64).reshape(-1, 3)


def draco(V, F, bits):
    buf = draco_encode(V, F, bits)
    return (len(buf), *draco_decode(buf))


def simplify(V, F, target):
    if target >= len(F):
        return V, F
    s = pyfqmr.Simplify()
    s.setMesh(V, F.astype(np.int32))
    s.simplify_mesh(target_count=target, aggressiveness=7, preserve_border=True, verbose=False)
    v, f, _ = s.getMesh()
    return np.asarray(v, np.float64), np.asarray(f, np.int64)


def mesh_rows(V, F, ruler, h):
    rows = []
    for target in [t for t in TRIANGLES if t < len(F)] + [len(F)]:
        v, f = simplify(V, F, target)
        rows.append({"kind": "mesh", "triangles": len(f), "vertices": len(v), "bits": None,
                     "bytes": 12 * len(v) + 12 * len(f), **cells(ruler(v, f), h)})
        for bits in DRACO_BITS:
            nbytes, dv, df = draco(v, f, bits)
            rows.append({"kind": "mesh", "triangles": len(f), "vertices": len(v), "bits": bits, "bytes": nbytes,
                         **cells(ruler(dv, df), h)})
    return rows


class Decoder:
    """The grid after coding as in a row of results.json, from the bitstreams grid_video.py
    saved (the same band and ranges as grid_video.run_fit)."""

    def __init__(self, work: Path, model, p, info):
        self.work, self.model = work, model
        b = band(model, p, Reference(model, p, info["depth"], n=500))
        assert abs(b["T"] - info["T"]) <= 1e-12 * max(1.0, info["T"]), (info["name"], b["T"], info["T"])
        vb, vr = volumes(model, b["q"]), volumes(model, p)
        self.vols = {True: vb, False: vr}
        self.rng = {True: {"G": b["T"], **({"D": max(float(np.abs(vb["D"]).max()), 1e-12)} if "D" in vb else {})},
                    False: {"G": info["max_abs_G"], **({"D": float(np.abs(vr["D"]).max())} if "D" in vr else {})}}

    def __call__(self, r):
        vols, rng = self.vols[bool(r["band"])], self.rng[bool(r["band"])]
        dec = {}
        for k in vols:
            q = quantize(vols[k], rng[k], r["bits"])
            if "codec" in r:
                fr = to_frames(q, r["axis"], r["layout"])
                tag = (f"{k}_{r['codec']}_{r['bits']}b_q{r['q']}_{r['layout']}_{r['axis']}"
                       f"{'' if r['band'] else '_noband'}.{FORMAT[r['codec']]}")
                q = from_frames(decode(self.work / tag, r["codec"], r["bits"], fr.shape), q.shape, r["axis"],
                                r["layout"])
            dec[k] = dequantize(q, rng[k], r["bits"])
        return from_volumes(self.model, dec)


def grid_rows(work: Path, ruler, depth):
    res = json.load(open(work / "results.json"))
    info, rows = res["info"], res["rows"]
    path = Path(info["fit"]) if Path(info["fit"]).is_absolute() else REPO / info["fit"]
    model, p, _ = load_grid_fit(path)
    h = model.grid.h
    base = {r["kind"]: r for r in rows if r.get("kind") in ("float32", "float32+xz", "band float32+xz")}
    name = info["name"]
    shape, n = name.split(":")[0].rsplit("_", 1)
    common = {"fit": name, "shape": shape, "points": int(n), "model": info["model"]}

    m = mesh(model, p, depth)
    V, F = m.V.numpy(), m.F
    e_fit = cells(ruler(V, F), h)
    out = [{**common, "kind": "fit", "method": "float32", "bytes": base["float32"]["bytes"], "triangles": len(F), **e_fit},
           {**common, "kind": "fit", "method": "band float32+xz", "bytes": base["band float32+xz"]["bytes"],
            "triangles": len(F), **e_fit}]
    for bits in DRACO_BITS:
        nbytes, dv, df = draco(V, F, bits)
        out.append({**common, "kind": "grid mesh", "method": f"draco {bits}b", "bits": bits, "bytes": nbytes,
                    "triangles": len(F), **cells(ruler(dv, df), h)})
    decoder = Decoder(work, model, p, info)
    for r in rows:
        if r.get("signs") or not ("codec" in r or r.get("kind") == "quantized+xz"):
            continue
        q = decoder(r)
        md = mesh(model, q, depth)
        method = (f"{r['codec']} {r['bits']}b q{r['q']} {r['layout']} {r['axis']}" if "codec" in r
                  else f"quantized {r['bits']}b + xz") + ("" if r["band"] else " noband")
        out.append({**common, "kind": "video", "method": method, "codec": r.get("codec", "quant"), "bits": r["bits"],
                    "q": r.get("q"), "bytes": r["bytes"], "triangles": len(md.F), "pieces": r["pieces"],
                    "change_cells": r["rms_cells"], **cells(ruler(md.V.numpy(), md.F), h)})
    return out, h


def front(rows, key="rms_cells"):
    """The rows no other row beats on both bytes and error, by size."""
    out, best = [], np.inf
    for r in sorted(rows, key=lambda r: (r["bytes"], r[key])):
        if r[key] < best:
            out.append(r)
            best = r[key]
    return out


def smallest(rows, limit, key="rms_cells"):
    ok = [r for r in rows if r[key] <= limit]
    return min(ok, key=lambda r: r["bytes"]) if ok else None


def summary(result, slack=1.1):
    """Per fit: the smallest video run and the smallest simplified + Draco mesh within
    `slack` times the error of the fit itself (float32)."""
    out = []
    for fit in sorted({g["fit"] for g in result["grids"]}):
        G = [g for g in result["grids"] if g["fit"] == fit]
        f0 = next(g for g in G if g["kind"] == "fit" and g["method"] == "float32")
        lim = slack * f0["rms_cells"]
        v = smallest([g for g in G if g["kind"] == "video"], lim)
        gm = smallest([g for g in G if g["kind"] == "grid mesh"], lim)
        m = smallest([r for r in result["shapes"][f0["shape"]]["meshes"] if r["bits"]], lim)
        out.append({"fit": fit, "shape": f0["shape"], "points": f0["points"], "model": f0["model"],
                    "fit_cells": f0["rms_cells"], "limit_cells": lim, "fit_float32_bytes": f0["bytes"],
                    "video": v and {k: v[k] for k in ("method", "bytes", "rms_cells", "pieces")},
                    "grid_mesh": gm and {k: gm[k] for k in ("method", "bytes", "rms_cells")},
                    "mesh": m and {k: m[k] for k in ("triangles", "bits", "bytes", "rms_cells")}})
    return out


def print_summary(rows):
    print(f"{'fit':32s} {'fit err':>8s} | {'video':>8s} {'err':>6s} | {'mesh+Draco':>10s} {'err':>6s} {'tris':>6s} | "
          f"{'grid mesh+Draco':>15s} | video / mesh")
    for r in rows:
        v, m, gm = r["video"], r["mesh"], r["grid_mesh"]
        print(f"{r['fit']:32s} {r['fit_cells']:8.3f} | {v['bytes'] if v else '-':>8} {v['rms_cells'] if v else 0:6.3f} | "
              f"{m['bytes'] if m else '-':>10} {m['rms_cells'] if m else 0:6.3f} {m['triangles'] if m else 0:6d} | "
              f"{gm['bytes'] if gm else '-':>15} | {v['bytes'] / m['bytes'] if v and m else float('nan'):.2f}")


COLORS = {"mesh": "#2a78d6", "scalar": "#eb6834", "warp": "#1baf7a", "grid mesh": "#6b6b6b"}


def plot(result, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    shapes = list(result["shapes"])
    fig, axes = plt.subplots(1, len(shapes), figsize=(6.4 * len(shapes), 5.0), squeeze=False)
    for ax, shape in zip(axes[0], shapes):
        M = [r for r in result["shapes"][shape]["meshes"] if r["bits"]]
        G = [g for g in result["grids"] if g["shape"] == shape]
        ax.scatter([r["bytes"] for r in M], [r["rms_cells"] for r in M], s=9, color=COLORS["mesh"], alpha=0.25, lw=0)
        f = front(M)
        ax.plot([r["bytes"] for r in f], [r["rms_cells"] for r in f], color=COLORS["mesh"], lw=2, drawstyle="steps-post",
                label="scan, simplified + Draco")
        for model in ("scalar", "warp"):
            V = [g for g in G if g["kind"] == "video" and g["model"] == model]
            if not V:
                continue
            ax.scatter([g["bytes"] for g in V], [g["rms_cells"] for g in V], s=9, color=COLORS[model], alpha=0.25, lw=0)
            f = front(V)
            ax.plot([g["bytes"] for g in f], [g["rms_cells"] for g in f], color=COLORS[model], lw=2, drawstyle="steps-post",
                    label=f"{model} grid as video")
        GM = front([g for g in G if g["kind"] == "grid mesh"])
        ax.plot([g["bytes"] for g in GM], [g["rms_cells"] for g in GM], color=COLORS["grid mesh"], lw=1.5, ls="--", drawstyle="steps-post",
                label="a grid's own mesh + Draco")
        for model in ("scalar", "warp"):
            F0 = [g for g in G if g["kind"] == "fit" and g["model"] == model and g["method"] == "band float32+xz"]
            if F0:
                ax.scatter([g["bytes"] for g in F0], [g["rms_cells"] for g in F0], s=36, marker="D",
                           facecolor="none", edgecolor=COLORS[model], lw=1.5)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_ylim(3e-3, 1.0)
        ax.set_xlim(400, 2e5)
        ax.grid(True, which="major", color="#e4e4e4", lw=0.8)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.set_xlabel("bytes (log)")
        ax.set_title(f"{shape} (scan: {result['shapes'][shape]['triangles']:,} triangles)", fontsize=11, loc="left")
    axes[0][0].set_ylabel("RMS distance to the scan, cells of the 32\u00b3 grid (log)")
    axes[0][0].legend(frameon=False, fontsize=9, loc="lower left")
    fig.text(0.01, 0.005, "Lines: the least error for each size. Faint dots: every run. Diamonds: the fits stored "
             "exactly (band, float32 + xz). Grids: 2.5k, 10k and 40k point clouds together.", fontsize=8, color="#555555")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default=str(DATA / "compression"), help="the folder grid_video.py wrote")
    ap.add_argument("--samples", type=int, default=100000, help="points per surface for each side of the distance")
    ap.add_argument("--depth", type=int, default=2, help="marching cubes depth of the grid surfaces")
    ap.add_argument("--only", default=None, help="only fits whose name contains this")
    ap.add_argument("--plot-only", default=None, metavar="JSON", help="only redo the summary and the plot from this file")
    args = ap.parse_args()
    if args.plot_only:
        result = json.load(open(args.plot_only))
        print_summary(summary(result))
        plot(result, Path(args.plot_only).with_suffix(".png"))
        return
    out = Path(args.out)
    works = sorted(p.parent for p in out.glob("*/results.json") if not args.only or args.only in p.parent.name)
    result = {"samples": args.samples, "depth": args.depth, "shapes": {}, "grids": []}
    for shape in sorted({w.name.split(":")[0].rsplit("_", 1)[0] for w in works}):
        V, F = scan(shape)
        ruler = Ruler(V, F, args.samples)
        rows, h = [], None
        for w in [w for w in works if w.name.startswith(shape + "_")]:
            t0 = time.time()
            g, h = grid_rows(w, ruler, args.depth)
            result["grids"] += g
            fit = g[0]
            print(f"{w.name}: fit {fit['rms_cells']:.3f} cells to the scan ({fit['to_scan_cells']:.3f} / "
                  f"{fit['from_scan_cells']:.3f}), {len(g)} rows, {time.time() - t0:.0f} s", flush=True)
        t0 = time.time()
        rows = mesh_rows(V, F, ruler, h)
        result["shapes"][shape] = {"triangles": len(F), "vertices": len(V), "h": h, "meshes": rows}
        print(f"{shape}: {len(rows)} meshes, {time.time() - t0:.0f} s", flush=True)
        (out / "mesh_baseline.json").write_text(json.dumps(result, indent=1))
    result["summary"] = summary(result)
    (out / "mesh_baseline.json").write_text(json.dumps(result, indent=1))
    print_summary(result["summary"])
    plot(result, out / "mesh_baseline.png")
    print(out / "mesh_baseline.json", out / "mesh_baseline.png")


if __name__ == "__main__":
    main()
