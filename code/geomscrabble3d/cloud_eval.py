"""
cloud_eval.py -- GeomScrabble3D from point clouds against the true surface and against
the project's own grid fit of the same cloud.

For validation shapes the model never saw, a cloud is taken from the exact surface in
several views (64, 256 or 2048 points; noise of 0.05 or 0.1 cells; one half of the shape;
and a single point, which tells the model almost nothing: what the cloud is worth),
the model builds the 8^3 grid from the densest cell of the cloud (the most likely level
for each value), and the surface is compared with the exact one (a 32^3 mesh of the
shape's field): RMS and mean distance both ways, in cells, from 4000 points on each
surface. For reference, the dataset's own 8^3 grid of the shape (the exact field sampled
at the vertices, 256 levels): what the model was trained to imitate. It is not a floor:
sampled values place the trilinear surface worse than fitted ones (see fitted.py).

The baseline is the cubespline grid fit (code/grid, scalar 8^3, chamfer method, positions
only) of the same cloud in the same box: the same kind of grid, fitted by optimization
(--baseline shapes; about a minute per fit, run in parallel on the CPU, kept in
baseline.json so a rerun does not fit again).

    python code/geomscrabble3d/cloud_eval.py --model data/geomscrabble3d/runs/cloud8/model.pt \\
        --val data/geomscrabble3d/datasets/clouds8_val.npz --out data/geomscrabble3d/clouds/eval \\
        --shapes 200 --baseline 24
    python code/geomscrabble3d/cloud_eval.py --baseline-only ...     # the grid fits alone (no model)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.geometry import count_pieces                      # noqa: E402
from geomscrabble3d import board as B                        # noqa: E402
from geomscrabble3d import clouds as C                       # noqa: E402
from geomscrabble3d import data as D                         # noqa: E402
from geomscrabble3d import tokens as K                       # noqa: E402

# name: (count, noise in cells, half)
VIEWS = {"64 points": (64, 0.0, False), "256 points": (256, 0.0, False), "2048 points": (2048, 0.0, False),
         "256, noise 0.05": (256, 0.05, False), "256, noise 0.1": (256, 0.1, False), "half (512 → ~256)": (512, 0.0, True),
         "1 point (no cloud)": (1, 0.0, False)}          # new views go last: a view's clouds are seeded by its place


def view_cloud(placed: dict, n: int, name: str, i: int, v: int) -> np.ndarray:
    """The cloud of view `name` of shape i (fresh exact points; seeded by (i, v))."""
    count, noise, half = VIEWS[name]
    rng = np.random.default_rng([11, i, v])
    P = C.surface_cloud(placed, n, count, rng)
    return C.view(P, rng, None, noise, half)


def mesh_check_ok(G) -> tuple[bool, int]:
    from grid.grid import Grid
    from grid.grid_marching import mesh_check
    V, F = B.mesh(G, 2)
    if not len(F):
        return False, 0
    chk = mesh_check(V, F, Grid.cube(G.shape[0] - 1))
    return bool(chk["ok"] and chk["boundary_edges"] == 0), int(count_pieces(F))


def to_exact(G: np.ndarray, exact: tuple, rng: np.random.Generator, count: int = 4000) -> dict:
    """Distances between the surface of grid G and the exact surface (V, F), both ways, in cells."""
    from core.geometry import point_mesh_dist2
    from geomscrabble3d.generation import surface_points
    n = G.shape[0] - 1
    V, F = B.mesh(G, 2)
    if not len(F):
        return {"rms": float("nan"), "mean": float("nan"), "p99": float("nan")}
    Ve, Fe = exact
    a = surface_points(V, F, count, rng)
    b = surface_points(Ve, Fe, count, rng)
    d1 = point_mesh_dist2(torch.as_tensor(a), torch.as_tensor(Ve), Fe).sqrt().numpy()
    d2 = point_mesh_dist2(torch.as_tensor(b), torch.as_tensor(V), F).sqrt().numpy()
    d = np.concatenate([d1, d2]) / (2.0 / n)
    return {"rms": float(np.sqrt(np.mean(d ** 2))), "mean": float(d.mean()), "p99": float(np.percentile(d, 99)),
            "to_exact_mean": float(d1.mean() / (2.0 / n)), "from_exact_mean": float(d2.mean() / (2.0 / n))}


def measure(G, exact, seed) -> dict:
    if G is None:
        return {"surface": False}
    ok, pieces = mesh_check_ok(G)
    return dict(to_exact(G, exact, np.random.default_rng(seed)), surface=pieces > 0, watertight=ok, pieces=pieces)


# ------------------------------------------------------------ the grid fit
def _fit_job(job):
    i, name, v, val_path, dims = job
    torch.set_num_threads(1)
    from grid import grid_optimize as GO
    from grid import targets as T
    from grid.grid import Grid, GridModel
    val = _fit_job.cache.get(val_path) or _fit_job.cache.setdefault(val_path, D.load(val_path))
    placed = C.placed_shape(val, i)
    P = view_cloud(placed, dims, name, i, v)
    t0 = time.time()
    grid = Grid.cube(dims)
    try:
        target = T.target_from_points(C.to_world(P, dims), f"shape{i}", grid, n=3000, seed=0)
        model = GridModel(grid, "scalar")
        p, _ = GO.fit(model, target, GO.GridFitConfig(model="scalar", method="chamfer"), verbose=False)
        G = p.detach().numpy().reshape((dims + 1,) * 3).transpose(2, 1, 0)
        err = None
    except Exception as e:                                             # e.g. too few points in the grid
        G, err = None, f"{type(e).__name__}: {e}"
    return {"shape": i, "view": name, "seconds": time.time() - t0, "G": None if G is None else G.tolist(), "error": err}


_fit_job.cache = {}


def run_baseline(val_path: str, shapes: int, dims: int, out: Path, workers: int) -> dict:
    path = out / "baseline.json"
    done = json.loads(path.read_text()) if path.exists() else {}
    jobs = [(i, name, v, val_path, dims) for i in range(shapes) for v, name in enumerate(VIEWS)
            if f"{i}|{name}" not in done]
    t0 = time.time()
    if jobs:
        with Pool(workers) as pool:
            for k, r in enumerate(pool.imap_unordered(_fit_job, jobs)):
                done[f"{r['shape']}|{r['view']}"] = r
                if (k + 1) % 8 == 0 or k + 1 == len(jobs):
                    path.write_text(json.dumps(done))
                    print(f"  grid fits {k + 1} / {len(jobs)}  ({time.time() - t0:.0f} s)", flush=True)
    return done


# ------------------------------------------------------------ the model
def run_model(model, val: dict, shapes: int, dims: int, dev, batch: int = 100, max_moves: int = 300) -> dict:
    """{view: [G or None per shape]} played by the model (most likely levels), plus
    teacher-forced bits per value of the true games given each view."""
    from geomscrabble3d.play import play_batch
    import torch.nn.functional as F
    placed = [C.placed_shape(val, i) for i in range(shapes)]
    grids, bits, seconds = {}, {}, {}
    for v, name in enumerate(VIEWS):
        clouds = [view_cloud(placed[i], dims, name, i, v) for i in range(shapes)]
        t0 = time.time()
        out = []
        for s in range(0, shapes, batch):
            cl = clouds[s:s + batch]
            starts = np.array([C.densest_cell(P, dims) for P in cl])
            games = play_batch(model, len(cl), dims, temperature=0, starts=starts, cond=C.cloud_batch(cl, dims),
                               max_moves=max_moves)
            for g in games:
                try:
                    out.append(g.grid_values() if g.closed else None)
                except ValueError:
                    out.append(None)
        seconds[name] = time.time() - t0
        grids[name] = out
        tot = n = 0.0
        with torch.no_grad():
            for s in range(0, shapes, 50):
                idx = range(s, min(s + 50, shapes))
                b = K.collate([K.game_tokens(D.game(val, i)) for i in idx])
                b.update(C.cloud_batch([clouds[i] for i in idx], dims))
                b = {k: t.to(dev) for k, t in b.items()}
                logits = model(b)
                free = b["state"] != B.KNOWN
                tot += float(F.cross_entropy(logits[free], b["target"][free], reduction="sum"))
                n += int(free.sum())
        bits[name] = tot / n / np.log(2)
        print(f"  model, {name}: played in {seconds[name]:.0f} s; {bits[name]:.3f} bits per value", flush=True)
    return {"grids": grids, "bits": bits, "seconds": seconds}


def summarize(rows: list[dict]) -> dict:
    ok = [r for r in rows if r.get("surface")]
    out = {"shapes": len(rows), "with_surface": len(ok) / len(rows),
           "valid": float(np.mean([bool(r.get("watertight")) and r.get("pieces") == 1 for r in rows]))}
    for k in ("rms", "mean", "p99", "to_exact_mean", "from_exact_mean"):
        vals = np.array([r[k] for r in ok if np.isfinite(r.get(k, np.nan))])
        out[k + "_median"] = float(np.median(vals)) if len(vals) else float("nan")
    rms = np.array([r.get("rms", np.inf) if r.get("surface") else np.inf for r in rows])     # no surface: a miss
    out["rms_p90"] = float(np.percentile(rms, 90))
    out["rms_over_0.25"] = float(np.mean(rms > 0.25))                       # a quarter of a cell off, or worse
    out["rms_per_shape"] = [float(x) for x in rms]
    return out


def figure(path, rows: list, dims: int):
    """Per shape: the cloud, the model's surface, the grid fit's, the sampled 8^3 grid."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cols = max(len(r) for r in rows)
    fig = plt.figure(figsize=(3.6 * cols, 3.7 * len(rows)))
    for ri, row in enumerate(rows):
        pts = np.concatenate([C.to_world(item[1], dims) if item[0] == "cloud" else B.mesh(item[1], 2)[0]
                              for _, item in row if item is not None and (item[0] == "cloud" or len(B.mesh(item[1], 2)[1]))])
        mid, half = (pts.max(0) + pts.min(0)) / 2, (pts.max(0) - pts.min(0)).max() / 2 * 1.05
        for ci, (title, item) in enumerate(row):
            ax = fig.add_subplot(len(rows), cols, ri * cols + ci + 1, projection="3d")
            if item is not None and item[0] == "cloud":
                W = C.to_world(item[1], dims)
                ax.scatter(W[:, 0], W[:, 1], W[:, 2], s=3, color="#333333", depthshade=False)
            elif item is not None:
                V, F = B.mesh(item[1], 2)
                if len(F):
                    ax.plot_trisurf(V[:, 0], V[:, 1], V[:, 2], triangles=F, color="#4a7fd4", edgecolor="none", linewidth=0)
            ax.set(xlim=(mid[0] - half, mid[0] + half), ylim=(mid[1] - half, mid[1] + half), zlim=(mid[2] - half, mid[2] + half))
            ax.set_title(title, y=0.95, fontsize=9)
            ax.set_box_aspect((1, 1, 1), zoom=1.25)
            ax.view_init(20, 35, vertical_axis="y")
            ax.set_axis_off()
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model")
    ap.add_argument("--val", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--shapes", type=int, default=200)
    ap.add_argument("--baseline", type=int, default=0, help="shapes fitted by the grid fit (the first ones)")
    ap.add_argument("--baseline-only", action="store_true")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args(argv)
    dev = args.device if args.device != "auto" else ("mps" if torch.backends.mps.is_available() else "cpu")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    val = D.load(args.val)
    dims = int(val["dims"])
    t0 = time.time()
    base = run_baseline(args.val, args.baseline, dims, out, args.workers) if args.baseline else {}
    if args.baseline_only:
        return
    from geomscrabble3d.model import load
    model = load(args.model, dev)
    played = run_model(model, val, args.shapes, dims, dev)

    exact = [C.exact_mesh(C.placed_shape(val, i)) for i in range(args.shapes)]
    floor = [measure(B.Game.replay(D.game(val, i)).grid_values(), exact[i], [5, i]) for i in range(args.shapes)]
    rep = {"model": args.model, "val": args.val, "shapes": args.shapes, "views": {k: list(v) for k, v in VIEWS.items()},
           "floor": summarize(floor), "model_results": {}, "baseline_results": {}, "same_shapes": {}}
    nb = args.baseline
    for name in VIEWS:
        rows = [measure(G, exact[i], [6, i]) for i, G in enumerate(played["grids"][name])]
        rep["model_results"][name] = dict(summarize(rows), bits_per_value=played["bits"][name],
                                          play_seconds=played["seconds"][name])
        if nb:
            brows, mrows = [], rows[:nb]
            for i in range(nb):
                r = base.get(f"{i}|{name}")
                G = None if r is None or r["G"] is None else np.array(r["G"])
                brows.append(dict(measure(G, exact[i], [6, i]), seconds=None if r is None else r["seconds"]))
            rep["baseline_results"][name] = dict(summarize(brows),
                                                 seconds_median=float(np.median([b["seconds"] for b in brows if b["seconds"]])))
            rep["same_shapes"][name] = {"model": summarize(mrows), "floor": summarize(floor[:nb]),
                                        "model_better": float(np.mean([m.get("rms", np.inf) < b.get("rms", np.inf)
                                                                       for m, b in zip(mrows, brows)]))}
        m = rep["model_results"][name]
        line = (f"{name:20s} model: surface {m['with_surface']:.0%}, valid {m['valid']:.0%}, RMS to the exact surface "
                f"median {m['rms_median']:.3f} cells (90 % {m['rms_p90']:.3f}, over 0.25: {m['rms_over_0.25']:.0%}), "
                f"{m['bits_per_value']:.2f} bits/value")
        if nb:
            b, sm = rep["baseline_results"][name], rep["same_shapes"][name]
            line += (f" | first {nb}: model {sm['model']['rms_median']:.3f} (over 0.25: {sm['model']['rms_over_0.25']:.0%}), "
                     f"grid fit {b['rms_median']:.3f} (90 % {b['rms_p90']:.3f}, over 0.25: {b['rms_over_0.25']:.0%}, "
                     f"valid {b['valid']:.0%}, {b['seconds_median']:.0f} s), model better on {sm['model_better']:.0%}")
        print(line, flush=True)
    f = rep["floor"]                                   # key kept for older results; it is the sampled grid, not a floor
    print(f"the sampled 8^3 grid (the exact field at the vertices, 256 levels; what the model imitates): "
          f"RMS median {f['rms_median']:.3f} cells")

    rows = []
    for i in range(min(4, args.shapes)):
        placed = C.placed_shape(val, i)
        row = [("cloud, 256 points", ("cloud", view_cloud(placed, dims, "256 points", i, 1)))]
        for name in ("64 points", "256 points", "256, noise 0.1", "half (512 → ~256)"):
            G = played["grids"][name][i]
            row.append((f"model, {name}", None if G is None else ("grid", G)))
        r = base.get(f"{i}|256 points")
        if r is not None and r["G"] is not None:
            row.append(("grid fit, 256 points", ("grid", np.array(r["G"]))))
        row.append(("sampled 8³ grid", ("grid", B.Game.replay(D.game(val, i)).grid_values())))
        rows.append(row)
    figure(out / "examples.png", rows, dims)
    rep["seconds"] = time.time() - t0
    (out / "cloud_eval.json").write_text(json.dumps(rep, indent=1, default=float))
    print(f"wrote {out}  ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
