"""
fitted.py -- GeomScrabble3D training grids fitted to the surface, not sampled.

The corner values have no meaning of their own: only the isosurface they make counts.
A grid made by evaluating a shape's field at the vertices ("sampled", as data.py and
clouds.py do) gives the values a meaning (a distance) and places the trilinear surface
worse than a fit of the same values (0.14 against about 0.05 cells at 8^3). Here each
random shape's 8^3 scalar grid is fitted by the project's grid fit (code/grid,
grid_optimize.fit, chamfer method) to exact points of its surface, with the exact
inside/outside of the shape's field instead of the ray vote of a scanned cloud.

    python code/geomscrabble3d/fitted.py --pilot 300 --out data/geomscrabble3d/fitted/pilot
        fits validation shapes 0..299 (seed 1) twice (all stages; without the chamfer
        refinement), and reports the time of each stage, the distance to the exact surface
        (fitted against sampled), the values' range in levels, and whether the game works.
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
from geomscrabble3d import board as B       # noqa: E402
from geomscrabble3d import clouds as C      # noqa: E402
from geomscrabble3d import shapes as S      # noqa: E402
from geomscrabble3d import tokens as K      # noqa: E402

POINTS = 1024


class ExactInside:
    """Inside/outside from the shape's own field (for grid_optimize's targets)."""

    def __init__(self, placed: dict):
        self.placed = placed

    def label(self, X: torch.Tensor) -> torch.Tensor:
        f = C.field(self.placed, X.detach().numpy())
        return torch.as_tensor(np.where(f >= 0, 1.0, -1.0), dtype=torch.float64)

    def describe(self) -> str:
        return "exact inside/outside (the shape's field)"


def fit_grid(placed: dict, n: int = 8, points: int = POINTS, seed: int = 0, iters: int = 300) -> tuple:
    """(G [a, b, c] fitted to `points` exact surface points, the fit's info). iters: Adam
    steps of the chamfer refinement (0: closed form and Sampson stages only)."""
    from grid import grid_optimize as GO
    from grid.grid import Grid, GridModel
    from grid.targets import GridTarget
    P = C.to_world(C.surface_cloud(placed, n, points, np.random.default_rng([seed, 1])), n)
    grid = Grid.cube(n)
    target = GridTarget("shape", "points", torch.as_tensor(P, dtype=torch.float64), P,
                        inside=ExactInside(placed), grid=grid)
    model = GridModel(grid, "scalar")
    p, info = GO.fit(model, target, GO.GridFitConfig(model="scalar", method="chamfer", iters=iters, seed=seed),
                     verbose=False)
    return p.detach().numpy().reshape((n + 1,) * 3).transpose(2, 1, 0), info


def grid_report(G: np.ndarray, exact: tuple, seed) -> dict:
    """Distance to the exact surface (before and after the 256 levels), pieces, the values
    of the band cubes' corners in cells, and whether the game can be played."""
    from geomscrabble3d.cloud_eval import measure
    out = {"raw": measure(G, exact, seed)}
    Q, s = K.cells_grid(G)
    out["levels"] = measure(Q, exact, seed)
    band = B.band(Q)
    corners = np.unique(np.concatenate([np.argwhere(band) + d for d in np.argwhere(np.ones((2, 2, 2)))]), axis=0)
    v = B.snap(G)[tuple(corners.T)] / s
    out["band_cells"] = int(band.sum())
    out["values_p"] = [float(x) for x in np.percentile(v, [1, 5, 50, 95, 99])]
    out["clipped"] = float(np.mean(np.abs(v) >= K.VMAX))
    try:
        game = B.walk(Q, border=True)
        out["game"] = {"ok": True, "starts": game.summary()["starts"], "cubes": len(game.moves),
                       "rebuilt": B.same_mesh(game.grid_values(), Q)}
    except ValueError as e:
        out["game"] = {"ok": False, "error": str(e)}
    return out


def _pilot_job(job):
    i, seed = job
    torch.set_num_threads(1)
    G0, placed = S.random_grid(np.random.default_rng([seed, i]), 8)
    exact = C.exact_mesh(placed)
    out = {"shape": i, "sampled": grid_report(G0, exact, [3, i])}
    for name, iters in (("fit", 300), ("fit_no_chamfer", 0)):
        t0 = time.time()
        G, info = fit_grid(placed, 8, POINTS, seed=0, iters=iters)
        out[name] = dict(grid_report(G, exact, [3, i]), seconds=time.time() - t0,
                         stages=[(st[0], float(st[2])) for st in info["stages"]])
        if name == "fit":
            out["G_fit"] = G.tolist()
    return out


def pilot(shapes: int, seed: int, out: Path, workers: int):
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    rows = []
    with Pool(workers) as pool:
        for r in pool.imap_unordered(_pilot_job, [(i, seed) for i in range(shapes)]):
            rows.append(r)
            if len(rows) % 25 == 0:
                print(f"  {len(rows)} / {shapes}  ({time.time() - t0:.0f} s)", flush=True)
    rows.sort(key=lambda r: r["shape"])
    (out / "pilot.json").write_text(json.dumps(rows))
    wall = time.time() - t0

    def col(kind, path):
        vals = []
        for r in rows:
            x = r[kind]
            for p in path:
                x = x[p]
            vals.append(x)
        return np.array(vals, float)

    lines = [f"{shapes} shapes, {POINTS} exact points each, {workers} workers: {wall:.0f} s "
             f"({wall * workers / shapes:.1f} s of one core per shape for both fits)"]
    for kind in ("sampled", "fit_no_chamfer", "fit"):
        rms = col(kind, ["raw", "rms"])
        rq = col(kind, ["levels", "rms"])
        ok = np.array([r[kind]["game"]["ok"] for r in rows])
        one = np.array([r[kind]["game"].get("starts") == 1 for r in rows])
        valid = np.array([r[kind]["raw"].get("watertight") and r[kind]["raw"].get("pieces") == 1 for r in rows])
        line = (f"{kind:15s} RMS to the exact surface median {np.nanmedian(rms):.3f} cells (mean {np.nanmean(rms):.3f}, "
                f"over 0.25: {np.mean(~(rms <= 0.25)):.0%}); with 256 levels {np.nanmedian(rq):.3f}; valid {valid.mean():.0%}; "
                f"game {ok.mean():.0%} (one start {one.mean():.0%}); band corners beyond ±3 cells "
                f"{np.mean(col(kind, ['clipped'])):.2%}; values 1-99 % "
                f"{np.median(col(kind, ['values_p', 0])):.2f} .. {np.median(col(kind, ['values_p', 4])):.2f}")
        if kind != "sampled":
            sec = col(kind, ["seconds"])
            line += f"; {np.median(sec):.1f} s per fit (90 % {np.percentile(sec, 90):.1f})"
        lines.append(line)
    st = {}
    for r in rows:
        prev = 0.0
        for name, t in r["fit"]["stages"]:
            st.setdefault(name, []).append(t - prev)
            prev = t
    lines.append("fit stages, median seconds: " + ", ".join(f"{k} {np.median(v):.1f}" for k, v in st.items()))
    better = np.mean(col("fit", ["raw", "rms"]) < col("sampled", ["raw", "rms"]))
    lines.append(f"the fit is nearer than the sampled grid on {better:.0%} of the shapes")
    text = "\n".join(lines)
    print(text)
    (out / "pilot.txt").write_text(text + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--pilot", type=int, default=300)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    pilot(args.pilot, args.seed, Path(args.out), args.workers)


if __name__ == "__main__":
    main()
