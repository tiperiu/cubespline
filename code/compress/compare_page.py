"""
compare_page.py -- a page to compare grids coded as video with triangle meshes, from saved results.

    OMP_NUM_THREADS=4 python code/compress/compare_page.py [--out data/compression]

Reads OUT/mesh_baseline.json (mesh_baseline.py) and the results and bitstreams of
grid_video.py, and computes in Python everything the page shows:

  - the surfaces it can draw: the scan; every simplified + Draco mesh (the measured Draco
    file itself); each grid fit, and of each fit the coded runs on its size / error front,
    AV1 10-bit tiled at every CRF and the run in the summary (decoded from the saved
    bitstreams and meshed at the depth of mesh_baseline.json);
  - for each of them the distance of every vertex to the scan (pymeshlab), its pieces and
    where the extra ones are;
  - the fronts and the summary (mesh_baseline.front, mesh_baseline.summary).

Sizes and RMS distances to the scan are the ones in mesh_baseline.json. Every other coded run
is in the chart and the numbers, without a 3D view.

Writes OUT/grid_vs_mesh.html and OUT/grid_vs_mesh_files/s<n>.js, one file per surface that the
page loads when it shows that surface (a <script> tag, so it works from disk, without a
server). Each surface is stored for display as a Draco 16-bit file (vertices within 0.0005
cells) after its triangles longer than FINE_CELLS were split into smaller flat ones, so the
colours (distance to the scan at the vertices) show a coarse mesh's error inside its triangles
too. Draco drops zero-area triangles, so a displayed grid surface can have a few triangles fewer;
the counts given are those of the Python meshes. The page decodes the files with Draco's
JavaScript decoder and draws; it computes nothing.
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
import time
import zlib
from pathlib import Path

import numpy as np
import torch                 # before pymeshlab (see mesh_baseline.py)

import pymeshlab

from compress.grid_video import load_grid_fit, mesh
from compress.mesh_baseline import (TRIANGLES, Decoder, draco_decode, draco_encode, front, scan, simplify,
                                    summary)
from compress.viewer_page import safe
from core.paths import DATA, REPO

TEMPLATE = _Path(__file__).with_name("compare.html")
CRFS = (0, 12, 24, 36, 48)          # AV1 10-bit tiled (band) runs drawn for every fit
DIST_STEP = 2e-4                     # vertex distances stored as uint16 in steps of this many cells
MAX_RINGS = 200
FINE_CELLS = 0.5                     # display triangles are split until no edge is longer than this (cells)


def vertex_distances(V, F, sV, sF):
    """Distance of every vertex of (V, F) to the scan (sV, sF), exact point-to-triangle."""
    ms = pymeshlab.MeshSet()
    ms.add_mesh(pymeshlab.Mesh(vertex_matrix=np.ascontiguousarray(V, np.float64),
                               face_matrix=np.ascontiguousarray(F, np.int32)))
    ms.add_mesh(pymeshlab.Mesh(vertex_matrix=sV, face_matrix=sF))
    ms.compute_scalar_by_distance_from_another_mesh_per_vertex(measuremesh=0, refmesh=1, signeddist=False,
                                                               maxdist=pymeshlab.PercentageValue(100))
    d = np.abs(ms.mesh(0).vertex_scalar_array())
    assert len(d) == len(V), (len(d), len(V))
    return d


def fine(V, F, L):
    """The same flat surface with each triangle split into k^2 (k = ceil(longest edge / L)),
    so the colours (distance to the scan at the vertices) are sampled at most about L apart:
    a coarse mesh's vertices lie on the scan, its error is inside the triangles. Split
    triangles get vertices of their own (not shared with neighbours)."""
    V, F = np.asarray(V, np.float64), np.asarray(F, np.int64)
    e = np.max([np.linalg.norm(V[F[:, i]] - V[F[:, (i + 1) % 3]], axis=1) for i in range(3)], axis=0)
    k = np.maximum(1, np.ceil(e / L).astype(np.int64))
    if (k == 1).all():
        return V, F
    outV, outF, off = [V], [F[k == 1]], len(V)
    for n in np.unique(k[k > 1]):
        T = F[k == n]
        ij = [(i, j) for i in range(n + 1) for j in range(n + 1 - i)]
        at = {q: t for t, q in enumerate(ij)}
        w = np.array([[(n - i - j) / n, i / n, j / n] for i, j in ij])          # weights of the three corners
        tri = []
        for i in range(n):
            for j in range(n - i):
                tri.append((at[i, j], at[i + 1, j], at[i, j + 1]))
                if i + j + 1 < n:
                    tri.append((at[i + 1, j], at[i + 1, j + 1], at[i, j + 1]))
        outV.append(np.einsum("pc,mcd->mpd", w, V[T]).reshape(-1, 3))
        outF.append((off + np.arange(len(T))[:, None, None] * len(ij) + np.array(tri)[None]).reshape(-1, 3))
        off += len(T) * len(ij)
    return np.concatenate(outV), np.concatenate(outF)


def pieces(V, F):
    """Number of pieces (faces joined through shared vertices) and the centres of all but the largest."""
    F = np.asarray(F, np.int64)
    if not len(F):
        return 0, []
    lab = np.arange(len(V))
    while True:                                     # label propagation, as core.geometry.count_pieces
        new = lab.copy()
        np.minimum.at(new, F.ravel(), np.repeat(lab[F].min(1), 3))
        new = new[new]
        if np.array_equal(new, lab):
            break
        lab = new
    fl = lab[F[:, 0]]
    ids, cnt = np.unique(fl, return_counts=True)
    main = ids[cnt.argmax()]
    extras = [np.asarray(V)[np.unique(F[fl == i])].mean(0).round(5).tolist() for i in ids[ids != main][:MAX_RINGS]]
    return len(ids), extras


class Store:
    """Display files: OUT/grid_vs_mesh_files/s<n>.js, each GVM_ADD(id, draco base64, distances)."""

    def __init__(self, folder: Path):
        self.folder = folder
        folder.mkdir(parents=True, exist_ok=True)
        for old in folder.glob("s*.js"):
            old.unlink()
        self.n, self.bytes = 0, 0

    def add(self, buf: bytes, dist_cells) -> str:
        sid = f"s{self.n}"
        self.n += 1
        q = np.minimum(np.round(np.asarray(dist_cells) / DIST_STEP), 65535).astype("<u2")
        d64 = base64.b64encode(zlib.compress(q.tobytes(), 9)).decode("ascii")
        text = f'GVM_ADD("{sid}","{base64.b64encode(buf).decode("ascii")}","{d64}");\n'
        (self.folder / f"{sid}.js").write_text(text, encoding="ascii")
        self.bytes += len(text)
        return sid


def drawable(store, V, F, sV, sF, h, ring_from=None):
    """Store a display file for the mesh (V, F): split into small flat triangles (fine), as
    Draco 16-bit, with the distance of every vertex of the decoded file to the scan.
    Pieces from ring_from (V, F) if given, else from (V, F)."""
    buf = draco_encode(*fine(V, F, FINE_CELLS * h), 16)
    dv, df = draco_decode(buf)
    d = vertex_distances(dv, df, sV, sF) / h
    n, extras = pieces(*(ring_from if ring_from is not None else (V, F)))
    return {"file": store.add(buf, d), "pieces": n, "extras": extras}


def short_video(r):
    """The run as in viewer.html shortName, e.g. 'AV1 10-bit tiled CRF 24'."""
    if "codec" not in r:
        head = f"quantized {r['bits']}-bit + xz"
    else:
        head = {"av1": "AV1", "x264": "x264", "x265": "x265", "ffv1": "FFV1"}[r["codec"]] + f" {r['bits']}-bit"
        head += {"mosaic": " tiled"}.get(r["layout"], "" if r["axis"] == "z" else f" {r['axis']} frames")
    q = "" if "codec" not in r else " lossless" if r["codec"] == "ffv1" else \
        f" CRF {r['q']}" if r["codec"] == "av1" else f" QP {r['q']}"
    return head + ("" if r["band"] else " no band") + q


def frames_of(r):
    return "values" if "codec" not in r else "tiled" if r["layout"] == "mosaic" else r["axis"]


def kpts(n):
    return f"{n // 1000}k" if n >= 1000 and n % 1000 == 0 else f"{n / 1000:g}k" if n >= 1000 else str(n)


def build(out: Path, base: dict, files: Path):
    store = Store(files)
    items, shapes = [], {}

    def add(item):
        item["id"] = f"i{len(items)}"
        items.append(item)
        return item

    summ = summary(base)
    for shape, S in base["shapes"].items():
        t0 = time.time()
        sV, sF = scan(shape)
        sF32 = np.ascontiguousarray(sF, np.int32)
        h = S["h"]
        height = float(np.ptp(sV[:, 1]))
        buf = draco_encode(sV, sF, 16)
        dv, df = draco_decode(buf)
        n, _ = pieces(sV, sF)
        scan_item = add({"shape": shape, "kind": "scan", "name": f"the scan ({len(sF):,} triangles, float32)",
                         "short": "the scan", "bytes": 12 * len(sV) + 12 * len(sF), "rms_cells": 0.0,
                         "to_scan_cells": 0.0, "from_scan_cells": 0.0, "max_cells": 0.0, "triangles": len(sF),
                         "pieces": n, "extras": [], "file": store.add(buf, np.zeros(len(dv)))})
        # the scan, simplified and stored with Draco: the measured files themselves
        by_tris = {}
        for target in [t for t in TRIANGLES if t < len(sF)] + [len(sF)]:
            v, f = simplify(sV, sF, target)
            if len(f) in by_tris:               # two targets can give the same mesh (the bunny's open borders stay)
                continue
            rows = {r["bits"]: r for r in S["meshes"] if r["triangles"] == len(f) and r["bits"]}
            for r in rows.values():
                buf = draco_encode(v, f, r["bits"])
                assert len(buf) == r["bytes"], (shape, target, r["bits"], len(buf), r["bytes"])
                dv, df = draco_decode(buf)              # the measured file, decoded: what is drawn
                it = add({"shape": shape, "kind": "mesh", "triangles": len(f), "vertices": len(v), "bits": r["bits"],
                          "name": f"{len(f):,} triangles, Draco {r['bits']}-bit",
                          "short": f"mesh {len(f):,} tri, {r['bits']}-bit",
                          **{k: r[k] for k in ("bytes", "rms_cells", "to_scan_cells", "from_scan_cells", "max_cells")},
                          **drawable(store, dv, df, sV, sF32, h)})
                by_tris.setdefault(len(f), {})[r["bits"]] = it["id"]
        print(f"{shape}: scan and {sum(len(v) for v in by_tris.values())} meshes, {time.time() - t0:.0f} s", flush=True)

        # the grid fits and their coded runs
        fronts = {"mesh": [], "scalar": [], "warp": [], "grid mesh": []}
        fits = {}
        for fit in sorted({g["fit"] for g in base["grids"] if g["shape"] == shape}):
            t0 = time.time()
            G = [g for g in base["grids"] if g["fit"] == fit]
            work = out / fit
            res = json.load(open(work / "results.json"))
            info, rows = res["info"], res["rows"]
            path = Path(info["fit"]) if Path(info["fit"]).is_absolute() else REPO / info["fit"]
            model, p, _ = load_grid_fit(path)
            assert abs(model.grid.h - h) < 1e-12
            m0 = mesh(model, p, base["depth"])
            V0, F0 = m0.V.numpy(), m0.F
            common = {"shape": shape, "fit": fit, "points": G[0]["points"], "model": G[0]["model"]}
            f0 = next(g for g in G if g["kind"] == "fit" and g["method"] == "band float32+xz")
            exact = add({**common, "kind": "fit", "name": f"{G[0]['model']} grid from {kpts(G[0]['points'])} points, "
                         f"stored exactly (band, float32 + xz)", "short": f"{G[0]['model']} {kpts(G[0]['points'])} exact",
                         **{k: f0[k] for k in ("bytes", "rms_cells", "to_scan_cells", "from_scan_cells", "max_cells")},
                         "triangles": len(F0), "float32_bytes": next(g for g in G if g["method"] == "float32")["bytes"],
                         **drawable(store, V0, F0, sV, sF32, h)})
            for g in G:
                if g["kind"] == "grid mesh":
                    it = add({**common, "kind": "grid mesh", "name": f"{G[0]['model']} grid {kpts(G[0]['points'])}: "
                              f"its mesh as triangles, Draco {g['bits']}-bit", "short": f"grid mesh, Draco {g['bits']}-bit",
                              "bits": g["bits"], "file": None,
                              **{k: g[k] for k in ("bytes", "rms_cells", "to_scan_cells", "from_scan_cells", "max_cells",
                                                   "triangles")}})
                    fronts["grid mesh"].append(it)
            # the coded runs, in the order mesh_baseline.grid_rows measured them
            coded = [r for r in rows if not r.get("signs") and ("codec" in r or r.get("kind") == "quantized+xz")]
            V = [g for g in G if g["kind"] == "video"]
            assert len(coded) == len(V) and all(r["bytes"] == g["bytes"] for r, g in zip(coded, V)), fit
            sm = next(s for s in summ if s["fit"] == fit)
            draw = {id(g) for g in front(V)}
            draw |= {id(g) for r, g in zip(coded, V) if r.get("codec") == "av1" and r["bits"] == 10
                     and r["layout"] == "mosaic" and r["band"] and r["q"] in CRFS}
            draw |= {id(g) for g in V if sm["video"] and g["method"] == sm["video"]["method"]}
            decoder = Decoder(work, model, p, info)
            runs = []
            for r, g in zip(coded, V):
                it = {**common, "kind": "video", "codec": r.get("codec", "quant"), "bits": r["bits"],
                      "q": r.get("q", 0), "frames": frames_of(r), "band": bool(r["band"]),
                      "short": short_video(r), "method": g["method"], "name": f"{G[0]['model']} grid from {kpts(G[0]['points'])} points, "
                      f"{short_video(r)}", "change_cells": r["rms_cells"], "pieces": r["pieces"],
                      "watertight": r["watertight"], "triangles": g["triangles"],
                      **{k: g[k] for k in ("bytes", "rms_cells", "to_scan_cells", "from_scan_cells", "max_cells")},
                      "file": None}
                if id(g) in draw:
                    q = decoder(r)
                    md = mesh(model, q, base["depth"])
                    it.update(drawable(store, md.V.numpy(), md.F, sV, sF32, h))
                    if it["pieces"] != r["pieces"]:
                        print(f"  {fit} {it['short']}: {it['pieces']} pieces here, {r['pieces']} in grid_video")
                runs.append(add(it))
            fits[fit] = {**common, "exact": exact["id"], "runs": [u["id"] for u in sorted(runs, key=lambda u: u["bytes"])],
                         "fit_cells": exact["rms_cells"], "float32_bytes": exact["float32_bytes"]}
            fronts[G[0]["model"]] += runs
            print(f"{fit}: {sum(1 for u in runs if u['file'])} of {len(runs)} runs drawn, {time.time() - t0:.0f} s",
                  flush=True)
        mesh_items = [it for it in items if it["shape"] == shape and it["kind"] == "mesh"]
        shapes[shape] = {
            "h": h, "height": height, "triangles": len(sF), "vertices": len(sV), "scan": scan_item["id"],
            "tris": sorted(by_tris), "mesh_ids": {str(t): {str(b): i for b, i in d.items()} for t, d in by_tris.items()},
            "fits": fits,
            "fronts": {"mesh": [u["id"] for u in front(mesh_items)],
                       **{k: [u["id"] for u in front(fronts[k])] for k in ("scalar", "warp", "grid mesh")}}}

    # the summary with the ids of its runs
    table = []
    for s in summ:
        sh = shapes[s["shape"]]
        vid = next((i for i in sh["fits"][s["fit"]]["runs"] if s["video"] and
                    items[int(i[1:])]["method"] == s["video"]["method"]), None)
        mid = sh["mesh_ids"][str(s["mesh"]["triangles"])][str(s["mesh"]["bits"])] if s["mesh"] else None
        table.append({**s, "video_id": vid, "mesh_id": mid, "exact_id": sh["fits"][s["fit"]]["exact"]})
    return {"items": items, "shapes": shapes, "summary": table, "samples": base["samples"], "depth": base["depth"],
            "dist_step": DIST_STEP, "files": files.name, "built": time.strftime("%Y-%m-%d")}, store


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default=str(DATA / "compression"), help="the folder grid_video.py wrote")
    ap.add_argument("--baseline", default=None, help="default OUT/mesh_baseline.json")
    ap.add_argument("--page", default=None, help="default OUT/grid_vs_mesh.html (the surfaces go to <page>_files/)")
    args = ap.parse_args()
    out = Path(args.out)
    base = json.load(open(args.baseline or out / "mesh_baseline.json"))
    page = Path(args.page) if args.page else out / "grid_vs_mesh.html"
    data, store = build(out, base, page.with_name(page.stem + "_files"))
    html = TEMPLATE.read_text(encoding="utf-8")
    assert html.count("/*__DATA__*/null") == 1
    html = html.replace("/*__DATA__*/null", safe(json.dumps(data, separators=(",", ":"))))
    page.write_text(html, encoding="utf-8")
    print(f"{page}: {page.stat().st_size / 1e6:.1f} MB; {store.n} surfaces in {store.folder.name}/, "
          f"{store.bytes / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
