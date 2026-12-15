#!/usr/bin/env python3
"""
build_page.py -- measure every fit of run_fits.py and build the fit explorer, one HTML file.

Python does all the work: meshing (marching cubes at depth 3 for the errors, at depth 2
for display, as the optimizer sees the surface), the errors, the surface pieces and the
compressed display meshes. The page (template code/explorer/page.html) only shows them.
It is one file with the data inside: it opens from disk, no server. (three.js and the
Draco decoder load from cdn.jsdelivr.net, like the earlier pages.)

Both methods are measured the same way, against the true surface (not against the
points, whose distance has a sampling floor):
    functions, example clouds   against the exact function the cloud was sampled from:
                                mesh samples -> |g| / |grad g|, 20000 samples of the
                                function's surface -> mesh (exact point-to-mesh);
                                grid/grid_optimize.py's evaluate()
    scans                       against the scan mesh, exact point-to-mesh both ways
                                (20000 area-uniform samples of the fit, the scan's 20000
                                reference samples)
RMS = sqrt((mean d1^2 + mean d2^2) / 2), maxima both ways, surface pieces and the
watertightness check at depth 3. The measurements are cached per fit in
data/explorer/measured/ (redone when the fit file is newer).

    python code/explorer/build_page.py                 # measure what is new, write the page
    python code/explorer/build_page.py --workers 8
"""
import argparse
import base64
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "code"))
sys.path.insert(0, str(HERE))
import DracoPy                                                   # noqa: E402

import run_fits as R                                             # noqa: E402
from core.geometry import closest_point_triangle, count_pieces   # noqa: E402
from grid import grid_optimize as GO                             # noqa: E402  (evaluate: same for both methods)
from grid import targets as T                                    # noqa: E402  (the reference shapes: no normals needed)
from grid.grid import DT, Grid, GridModel                        # noqa: E402
from grid.grid_marching import extract_topology, mesh_check      # noqa: E402

EXPLORER = REPO / "data" / "explorer"
MEASURED = EXPLORER / "measured"
PAGE = EXPLORER / "cubespline_fit_explorer_normals.html"
TEMPLATE = HERE / "page.html"
DRACO_BITS = 12                     # display meshes: 2^12 steps over each mesh's extent
N_SAMPLES = 20000


# ============================================================================
# reference shapes
# ============================================================================
_FN, _SCAN = {}, {}


def source_function(name):
    """The example function a cloud was sampled from (make_examples.py)."""
    return name.replace("_noisy", "").replace("_no_normals", "")


def function_target(name, dims):
    key = (name, dims)
    if key not in _FN:
        _FN[key] = T.load_target(Grid.cube(dims), function=name)
    return _FN[key]


def scan_mesh(shape):
    if shape not in _SCAN:
        z = np.load(R.SCANS / f"{shape}_mesh.npz")
        _SCAN[shape] = {"V": z["V"], "F": z["F"].astype(np.int64), "ref": z["ref"]}
    return _SCAN[shape]


def nearest_on_mesh(Q, V, F, k=16, budget=3e7):
    """Squared distance from points Q to the mesh (V, F): exact distance to the k triangles
    with the nearest centroids (as data/work/stanford_eval.py)."""
    Q = torch.as_tensor(np.asarray(Q), dtype=torch.float64)
    Tr = torch.as_tensor(np.asarray(V), dtype=torch.float64)[torch.as_tensor(np.asarray(F, np.int64))]
    cen = Tr.mean(1).float()
    k = min(k, len(Tr))
    chunk = max(16, int(budget / len(Tr)))
    out = []
    for i in range(0, len(Q), chunk):
        q = Q[i:i + chunk]
        idx = torch.cdist(q.float(), cen).topk(k, largest=False).indices
        t = Tr[idx]
        cp = closest_point_triangle(q[:, None, :].expand(-1, k, -1), t[..., 0, :], t[..., 1, :], t[..., 2, :])
        out.append((cp - q[:, None, :]).square().sum(-1).min(1).values)
    return torch.cat(out).numpy()


def area_samples(V, F, n, seed):
    rng = np.random.default_rng(seed)
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    f = rng.choice(len(F), n, p=area / area.sum())
    r1, r2 = rng.random(n), rng.random(n)
    s = np.sqrt(r1)
    return (1 - s)[:, None] * a[f] + (s * (1 - r2))[:, None] * b[f] + (s * r2)[:, None] * c[f]


# ============================================================================
# one fit
# ============================================================================
def face_pieces(F):
    """Connected piece label of every face (faces sharing a vertex are connected)."""
    lab = np.arange(F.max() + 1)
    while True:
        new = lab.copy()
        np.minimum.at(new, F.ravel(), np.repeat(lab[F].min(1), 3))
        new = new[new]
        if np.array_equal(new, lab):
            return lab[F[:, 0]]
        lab = new


def draco_b64(V, F):
    if not len(F):
        return None
    buf = DracoPy.encode(np.asarray(V, np.float32), np.asarray(F, np.uint32), quantization_bits=DRACO_BITS,
                         compression_level=10)
    return base64.b64encode(buf).decode("ascii")


def display_meshes(model, p):
    """Depth-2 mesh as two Draco blobs: the largest piece and the rest (drawn red)."""
    with torch.no_grad():
        topo = extract_topology(model, p, 2)
        if not len(topo.F):
            return {"main": None, "extra": None, "nf_main": 0, "nf_extra": 0, "pieces_d2": 0}
        V = topo.vertices(p).numpy()
    F = np.asarray(topo.F, np.int64)
    lab = face_pieces(F)
    ids, counts = np.unique(lab, return_counts=True)
    is_main = lab == ids[np.argmax(counts)]
    return {"main": draco_b64(V, F[is_main]), "extra": draco_b64(V, F[~is_main]) if (~is_main).any() else None,
            "nf_main": int(is_main.sum()), "nf_extra": int((~is_main).sum()), "pieces_d2": int(len(ids))}


def measure_fit(task):
    """(variant, key, fit path, cache path) -> writes {rec, blobs} to the cache path."""
    variant, key, path, cache = task
    torch.set_num_threads(1)
    t0 = time.time()
    d = json.load(open(path))
    name, kind, dims, model_kind, method = key.split(":")
    grid = Grid.from_dict(d["grid"])
    model = GridModel(grid, d["model"])
    p = torch.as_tensor(d["params"], dtype=DT)
    e = d.get("final_error", {})
    stages = {s[0]: s[1] for s in d.get("stages", [])}
    rec = {"name": name, "kind": kind, "dims": int(dims), "model": model_kind, "method": method, "variant": variant,
           "numbers": int(p.numel()), "time": e.get("time"), "accuracy": e.get("accuracy"),
           "max_disp": e.get("max_displacement_cells"), "h": grid.h}
    if method == "chamfer" and model_kind == "warp" and "sampson" in stages and "closed form" in stages:
        rec["warp_stage_kept"] = bool(stages["sampson"] < 0.999 * stages["closed form"])
    with torch.no_grad():
        topo = extract_topology(model, p, 3)
    if not len(topo.F):
        rec["empty"] = True
    elif kind == "scan":
        g = scan_mesh(name.split("_")[0])
        with torch.no_grad():
            V = topo.vertices(p).numpy()
        F = np.asarray(topo.F, np.int64)
        d1 = np.sqrt(nearest_on_mesh(area_samples(V, F, N_SAMPLES, 7), g["V"], g["F"]))     # fit -> scan
        d2 = np.sqrt(nearest_on_mesh(g["ref"], V, F))                                        # scan -> fit
        rec.update(rms=float(np.sqrt((np.mean(d1 ** 2) + np.mean(d2 ** 2)) / 2)),
                   rms_ft=float(np.sqrt(np.mean(d1 ** 2))), rms_tf=float(np.sqrt(np.mean(d2 ** 2))),
                   max_ft=float(d1.max()), max_tf=float(d2.max()), pieces=count_pieces(F), faces=int(len(F)),
                   watertight=bool(mesh_check(torch.as_tensor(V), F, grid)["ok"]))
    else:
        ev = GO.evaluate(model, p, function_target(source_function(name), int(dims)), depth=3, n=N_SAMPLES)
        rms_tf = ev["rms_target_to_fit"]
        rec.update(rms=ev["rms"], rms_ft=float(np.sqrt(max(ev["cd"] - rms_tf ** 2, 0))), rms_tf=rms_tf,
                   max_ft=ev["fit_to_target_max"], max_tf=ev["target_to_fit_max"], pieces=ev["surface_pieces"],
                   faces=ev["faces"], watertight=bool(ev["watertight"]))
    if "rms" in rec:
        rec["rms_cells"] = rec["rms"] / grid.h
    blobs = display_meshes(model, p)
    for k in ("nf_main", "nf_extra", "pieces_d2"):
        rec[k] = blobs.pop(k)
    Path(cache).parent.mkdir(parents=True, exist_ok=True)
    tmp = str(cache) + ".tmp"
    with open(tmp, "w") as fh:
        json.dump({"rec": rec, "blobs": blobs}, fh, separators=(",", ":"))
    os.replace(tmp, cache)
    return key, variant, time.time() - t0


# ============================================================================
# the targets shown in the viewer
# ============================================================================
def q16_b64(P):
    q = np.clip(np.round((np.asarray(P) + 1.0) / 2.0 * 65535), 0, 65535).astype("<u2")
    return base64.b64encode(q.tobytes()).decode("ascii")


def target_blobs():
    """{blob id: base64} and {target id: {surface: blob id, points: blob id, n}}."""
    blobs, meta = {}, {}
    for name in R.FUNCTIONS:
        t = function_target(name, 16)
        blobs[f"s:{name}"] = draco_b64(t.V, t.F)
        meta[f"{name}|function"] = {"surface": f"s:{name}"}
    for name in R.CLOUDS:
        P = T.load_point_cloud(T.resolve_points(name))
        blobs[f"p:{name}"] = q16_b64(P)
        meta[f"{name}|points"] = {"surface": f"s:{source_function(name)}", "points": f"p:{name}", "n": int(len(P))}
    for shape in R.SCAN_SHAPES:
        z = np.load(R.SCANS / f"{shape}_display.npz")
        blobs[f"s:{shape}"] = draco_b64(z["V"], z["F"])
        for n in R.SCAN_SIZES:
            P = T.load_point_cloud(R.SCANS / f"{shape}_{n}.xyz")
            blobs[f"p:{shape}_{n}"] = q16_b64(P)
            meta[f"{shape}_{n}|scan"] = {"surface": f"s:{shape}", "points": f"p:{shape}_{n}", "n": int(len(P))}
    return blobs, meta


# ============================================================================
# main
# ============================================================================
def failure(log: Path):
    """The error of a fit that crashed (its log ends in a traceback), else None."""
    if not log.exists():
        return None
    text = log.read_text(errors="replace")
    if "Traceback" not in text:
        return None
    last = [ln for ln in text.strip().splitlines() if ln.strip()][-1]
    return f"the run crashed: {last.strip()[:160]}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default=str(PAGE))
    ap.add_argument("--fits", help="folder of the fits (default data/explorer/fits); the measurements go next to it")
    args = ap.parse_args()
    global MEASURED
    if args.fits:
        R.OUT = Path(args.fits).resolve()
        MEASURED = R.OUT.parent / "measured"

    todo, have, failed, pending = [], [], [], 0
    for j in R.jobs():
        cache = MEASURED / j["variant"] / f"{j['key']}.json"
        if j["out"].exists():
            have.append((j, cache))
            if not cache.exists() or cache.stat().st_mtime < j["out"].stat().st_mtime:
                todo.append((j["variant"], j["key"], str(j["out"]), str(cache)))
        else:
            msg = failure(j["out"].with_suffix(".log"))
            if msg:
                failed.append((j, msg))
            else:
                pending += 1
    print(f"{len(have)} fits ({len(todo)} to measure), {len(failed)} failed, {pending} not run yet", flush=True)
    t0 = time.time()
    if todo:
        with Pool(args.workers) as pool:
            for i, (key, variant, dt) in enumerate(pool.imap_unordered(measure_fit, todo), 1):
                if i % 25 == 0 or i == len(todo):
                    print(f"  measured {i}/{len(todo)}  ({variant} {key} {dt:.0f} s; {(time.time() - t0) / 60:.1f} min)",
                          flush=True)

    recs, blobs = [], {}
    for i, (j, cache) in enumerate(have):
        c = json.load(open(cache))
        rec = c["rec"]
        for part in ("main", "extra"):
            if c["blobs"].get(part):
                bid = f"m{i}{part[0]}"
                blobs[bid] = c["blobs"][part]
                rec[f"mesh_{part}"] = bid
        recs.append(rec)
    for j, msg in failed:
        name, kind, dims, model, method = j["key"].split(":")
        recs.append({"name": name, "kind": kind, "dims": int(dims), "model": model, "method": method,
                     "variant": j["variant"], "failed": msg})
    tblobs, tmeta = target_blobs()
    blobs.update(tblobs)

    data = {"records": recs, "targets": tmeta, "functions": R.FUNCTIONS, "clouds": R.CLOUDS,
            "scan_shapes": list(R.SCAN_SHAPES), "scan_sizes": list(R.SCAN_SIZES),
            "built": time.strftime("%Y-%m-%d %H:%M"), "pending": pending, "draco_bits": DRACO_BITS}
    html = TEMPLATE.read_text(encoding="utf-8")
    marker = "/*@DATA@*/null"
    assert html.count(marker) == 1
    html = html.replace(marker, json.dumps(data, separators=(",", ":")).replace("</", "<\\/"))
    blob_html = "\n".join(f'<script type="text/plain" id="{k}">{v}</script>' for k, v in blobs.items() if v)
    anchor = "<!--@BLOBS@-->"
    assert html.count(anchor) == 1
    html = html.replace(anchor, blob_html)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        fh.write(html)
    print(f"{args.out}: {len(recs)} fits, {len(blobs)} meshes and clouds, {os.path.getsize(args.out) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
