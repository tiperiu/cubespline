"""
data.py -- GeomScrabble3D datasets: many random shapes, their games packed in one file.

    python code/geomscrabble3d/data.py --shapes 50000 --seed 0 --out data/geomscrabble3d/datasets/train8.npz
    python code/geomscrabble3d/data.py --shapes 1000 --seed 1 --out data/geomscrabble3d/datasets/val8.npz

Shape i is shapes.random_grid(default_rng([seed, i]), dims): turned by a random rotation
and moved by up to --shift cells, so it can be made again from (seed, i) (a validation
set uses another seed). Its game (tokens.encode: values in cells, 256 levels, the border
rule) is stored packed: the moves of all games one after another, with an offset per game.
"""

from __future__ import annotations

import argparse
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from geomscrabble3d import shapes as S      # noqa: E402
from geomscrabble3d import tokens as K      # noqa: E402

FIELDS = ("cell", "parent", "direction", "state", "level")


def shape_game(job) -> dict:
    i, seed, dims, size, shift = job
    G, _ = S.random_grid(np.random.default_rng([seed, i]), dims, size, shift)
    return K.encode(G, border=True)


def make(shapes: int, seed: int, dims: int = 8, size=(0.3, 0.8), shift: float = 1.0, workers: int = 8,
         progress: bool = False) -> dict:
    jobs = [(i, seed, dims, size, shift) for i in range(shapes)]
    games = []
    t0 = time.time()
    with Pool(workers) as pool:
        for g in pool.imap(shape_game, jobs, chunksize=64):
            games.append(g)
            if progress and len(games) % 5000 == 0:
                print(f"  {len(games)} / {shapes} shapes, {time.time() - t0:.0f} s", flush=True)
    return pack(games, {"seed": seed, "dims": dims, "size": np.array(size), "shift": shift})


def pack(games: list[dict], meta: dict | None = None) -> dict:
    lengths = np.array([len(g["cell"]) for g in games])
    out = {"offset": np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64),
           "cell": np.concatenate([g["cell"] for g in games]).astype(np.int8),
           "parent": np.concatenate([g["parent"] for g in games]).astype(np.int32),
           "direction": np.concatenate([g["direction"] for g in games]).astype(np.int8),
           "state": np.concatenate([g["state"] for g in games]).astype(np.int8),
           "level": K.to_level(np.concatenate([g["values"] for g in games])).astype(np.uint8),
           "scale": np.array([g["scale"] for g in games]),
           "dims": int(games[0]["dims"]), "border": bool(games[0]["border"])}
    out.update(meta or {})
    return out


def save(data: dict, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **data)


def load(path) -> dict:
    with np.load(path) as f:
        return {k: f[k] for k in f.files}


def count(data: dict) -> int:
    return len(data["offset"]) - 1


def game(data: dict, i: int) -> dict:
    """Game i as Game.to_arrays (values at the middle of their levels)."""
    a, b = int(data["offset"][i]), int(data["offset"][i + 1])
    return {"dims": int(data["dims"]), "border": bool(data["border"]), "scale": float(data["scale"][i]),
            "cell": data["cell"][a:b].astype(np.int64), "parent": data["parent"][a:b].astype(np.int64),
            "direction": data["direction"][a:b].astype(np.int64), "state": data["state"][a:b].astype(np.int64),
            "values": K.from_level(data["level"][a:b])}


class Batches:
    """Random batches of games of similar length (a random window of the games sorted
    by length), so little of a batch is padding."""

    def __init__(self, data: dict, batch: int, rng: np.random.Generator):
        self.data, self.batch, self.rng = data, batch, rng
        self.order = np.argsort(np.diff(data["offset"]), kind="stable")

    def indices(self) -> np.ndarray:
        n = len(self.order)
        if n <= self.batch:
            return self.order.copy()
        start = self.rng.integers(0, n - self.batch + 1)
        return self.order[start:start + self.batch]

    def sample(self) -> dict:
        return K.collate([K.game_tokens(game(self.data, int(i))) for i in self.indices()])


def main(argv=None):
    ap = argparse.ArgumentParser(description="Make a GeomScrabble3D dataset of random shapes.")
    ap.add_argument("--shapes", type=int, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dims", type=int, default=8)
    ap.add_argument("--size", type=float, nargs=2, default=(0.3, 0.8), help="largest half-extent, of the box's half-width")
    ap.add_argument("--shift", type=float, default=1.0, help="random shift, up to this many cells per axis")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    t0 = time.time()
    data = make(args.shapes, args.seed, args.dims, tuple(args.size), args.shift, args.workers, progress=True)
    save(data, args.out)
    L = np.diff(data["offset"])
    free = int((data["state"] != 1).sum())
    print(f"{args.out}: {count(data)} shapes, {L.sum()} moves (per shape {L.min()}-{L.max()}, median {int(np.median(L))}), "
          f"{free} free values, {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
