"""
clouds.py -- GeomScrabble3D from point clouds: exact surface points of the random shapes,
datasets of (cloud, game), and the cloud as tokens.

Points. A shape of shapes.py is a field f(X) whose zero set is the exact surface. Its
points: a 32^3 mesh of f (B.mesh) sampled uniformly by area, then 3 Newton steps onto
f = 0 (|f| ~ 1e-16 after). Stored in cell units of the n^3 game box ([0, n]^3), float16.

Start. A cloud gives no start cube, so a cloud game starts in the cell with surface that
holds the most points (densest_cell); the model is then given the same rule's cell for a
new cloud. The game is otherwise the usual one (board.walk from that cell).

Tokens. One token per cell that holds points (cloud_arrays): the points' offsets from the
cell's centre, pooled in the model (PointNet: an MLP per point, max over the cell). The
token sits at its cell in the rotary encoding, so a move sees the points at their offset.

    python code/geomscrabble3d/clouds.py --shapes 100000 --seed 0 --out data/geomscrabble3d/datasets/clouds8_train.npz
    python code/geomscrabble3d/clouds.py --shapes 2000 --seed 1 --out data/geomscrabble3d/datasets/clouds8_val.npz

Shape i is the same as in data.py's datasets of that seed (shapes.random_grid with
default_rng([seed, i])); only the start of its game differs.
"""

from __future__ import annotations

import argparse
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from geomscrabble3d import board as B       # noqa: E402
from geomscrabble3d import data as D        # noqa: E402
from geomscrabble3d import shapes as S      # noqa: E402
from geomscrabble3d import tokens as K      # noqa: E402

POINTS = 512


def field(placed: dict, X: np.ndarray) -> np.ndarray:
    """The shape's field at world points X (..., 3) in [-1, 1]^3; negative inside."""
    return placed["k"] * S.recipe_distance(placed, ((X - placed["t"]) / placed["k"]) @ placed["R"])


def to_cells(X, n):
    return (np.asarray(X) + 1) * n / 2


def to_world(P, n):
    return np.asarray(P) * 2 / n - 1


def exact_mesh(placed: dict, fine: int = 32):
    """(V, F) of the exact surface on a fine^3 lattice, world units."""
    return B.mesh(S.sample(placed, fine), 1)


def surface_cloud(placed: dict, n: int, count: int, rng: np.random.Generator, fine: int = 32) -> np.ndarray:
    """`count` points on the exact surface, uniform by area, in cells of the n^3 box."""
    from geomscrabble3d.generation import surface_points
    V, F = exact_mesh(placed, fine)
    P = surface_points(V, F, count, rng)
    e = 1e-4
    for _ in range(3):
        d = field(placed, P)
        g = np.stack([(field(placed, P + e * np.eye(3)[a]) - field(placed, P - e * np.eye(3)[a])) / (2 * e)
                      for a in range(3)], -1)
        P = P - (d / np.maximum((g ** 2).sum(-1), 1e-12))[:, None] * g
    return to_cells(P, n)


def point_cells(P: np.ndarray, n: int) -> np.ndarray:
    """The cell of each point (in cells), clamped to the box."""
    return np.clip(np.floor(P).astype(np.int64), 0, n - 1)


def densest_cell(P: np.ndarray, n: int, allowed: np.ndarray | None = None) -> tuple:
    """The cell holding the most points (among `allowed` cells (n^3 bool) if given; the
    first in x-major order on ties)."""
    c = point_cells(P, n)
    counts = np.zeros((n,) * 3, np.int64)
    np.add.at(counts, tuple(c.T), 1)
    if allowed is not None:
        counts = np.where(allowed, counts, -1)
    return tuple(int(x) for x in np.unravel_index(np.argmax(counts), counts.shape))


def cloud_game(job) -> dict:
    i, seed, dims, size, shift, count = job
    G, placed = S.random_grid(np.random.default_rng([seed, i]), dims, size, shift)
    P = surface_cloud(placed, dims, count, np.random.default_rng([seed, i, 1]))
    Q, s = K.cells_grid(G)
    start = densest_cell(P, dims, B.band(Q))
    arrays = B.walk(Q, border=True, first=start).to_arrays()
    arrays["scale"] = s
    arrays["points"] = P.astype(np.float16)
    return arrays


def make(shapes: int, seed: int, dims: int = 8, size=(0.3, 0.8), shift: float = 1.0, count: int = POINTS,
         workers: int = 8, progress: bool = False) -> dict:
    jobs = [(i, seed, dims, size, shift, count) for i in range(shapes)]
    games = []
    t0 = time.time()
    with Pool(workers) as pool:
        for g in pool.imap(cloud_game, jobs, chunksize=64):
            games.append(g)
            if progress and len(games) % 5000 == 0:
                print(f"  {len(games)} / {shapes} shapes, {time.time() - t0:.0f} s", flush=True)
    data = D.pack(games, {"seed": seed, "dims": dims, "size": np.array(size), "shift": shift})
    data["points"] = np.stack([g["points"] for g in games])
    return data


def placed_shape(data: dict, i: int) -> dict:
    """Shape i of a dataset made again from its seed (its exact field)."""
    return S.random_grid(np.random.default_rng([int(data["seed"]), i]), int(data["dims"]),
                         tuple(data["size"]), float(data["shift"]))[1]


# ------------------------------------------------------------ views of a cloud
def view(P: np.ndarray, rng: np.random.Generator, count=None, noise: float = 0.0, partial: bool = False,
         min_points: int = 8) -> np.ndarray:
    """A cloud as a scanner might give it: `count` of the points (all if None), Gaussian
    noise of `noise` cells per axis, and with `partial` only the half on one side of a
    random plane through the centroid (at least min_points)."""
    P = np.asarray(P, float)
    if partial:
        v = rng.normal(size=3)
        side = (P - P.mean(0)) @ v
        keep = side >= 0
        if keep.sum() < min_points:
            keep = side >= np.sort(side)[-min_points]
        P = P[keep]
    if count is not None and count < len(P):
        P = P[rng.choice(len(P), count, replace=False)]
    if noise > 0:
        P = P + rng.normal(scale=noise, size=P.shape)
    return P


def random_view(P: np.ndarray, rng: np.random.Generator, counts=(32, 512), noise=0.1, p_noise=0.5,
                p_partial=0.25) -> np.ndarray:
    """The training views: a count log-uniform in `counts`, noise uniform in [0, noise]
    cells for a share p_noise of the clouds, a half cloud for a share p_partial."""
    count = int(round(np.exp(rng.uniform(np.log(counts[0]), np.log(counts[1])))))
    sigma = rng.uniform(0, noise) if rng.random() < p_noise else 0.0
    return view(P, rng, count, sigma, rng.random() < p_partial)


def cloud_arrays(P: np.ndarray, n: int) -> dict:
    """The cloud as tokens: 'cell' (C, 3) the cells holding points (x-major order),
    'point_cell' (N,) each point's token, 'offset' (N, 3) each point from its cell's centre."""
    c = point_cells(P, n)
    cells, which = np.unique(c, axis=0, return_inverse=True)
    return {"cell": cells, "point_cell": which.reshape(-1), "offset": np.asarray(P, float) - c - 0.5}


def cloud_batch(clouds: list, n: int) -> dict:
    """Clouds (each (N_i, 3) in cells) as padded tensors for the model's condition tokens."""
    import torch
    arrs = [cloud_arrays(P, n) for P in clouds]
    B_, N, C = len(arrs), max(len(a["offset"]) for a in arrs), max(len(a["cell"]) for a in arrs)
    out = {"cloud_offset": torch.zeros(B_, N, 3), "cloud_point_cell": torch.zeros(B_, N, dtype=torch.long),
           "cloud_point_valid": torch.zeros(B_, N, dtype=torch.bool), "cloud_cell": torch.zeros(B_, C, 3, dtype=torch.long),
           "cloud_valid": torch.zeros(B_, C, dtype=torch.bool)}
    for i, a in enumerate(arrs):
        k, c = len(a["offset"]), len(a["cell"])
        out["cloud_offset"][i, :k] = torch.as_tensor(a["offset"], dtype=torch.float32)
        out["cloud_point_cell"][i, :k] = torch.as_tensor(a["point_cell"])
        out["cloud_point_valid"][i, :k] = True
        out["cloud_cell"][i, :c] = torch.as_tensor(a["cell"])
        out["cloud_valid"][i, :c] = True
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="Make a GeomScrabble3D dataset of random shapes with point clouds.")
    ap.add_argument("--shapes", type=int, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dims", type=int, default=8)
    ap.add_argument("--size", type=float, nargs=2, default=(0.3, 0.8))
    ap.add_argument("--shift", type=float, default=1.0)
    ap.add_argument("--points", type=int, default=POINTS)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    t0 = time.time()
    data = make(args.shapes, args.seed, args.dims, tuple(args.size), args.shift, args.points, args.workers, progress=True)
    D.save(data, args.out)
    L = np.diff(data["offset"])
    print(f"{args.out}: {D.count(data)} shapes, {L.sum()} moves (median {int(np.median(L))}), "
          f"{args.points} points each, {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
