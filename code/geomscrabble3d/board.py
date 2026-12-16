"""
board.py -- the board of GeomScrabble3D: a scalar grid built one cube at a time.

The game (scalar model; inside is f < 0; corners n = i + 2j + 4k as everywhere):
  * A cube is one cell with the values at its 8 corners. Neighbouring cubes share
    corners, so when a cube is placed, a corner that already belongs to a placed cube is
    KNOWN (copied, never chosen again); the others are FREE. With `border`, a free corner
    on the border of the box is OUTSIDE: free, but its value must be >= 0, so the
    surface closes inside the box.
  * Only cubes the surface passes through are placed: cubes whose corners have both
    signs. A face of a placed cube whose 4 corners have both signs is OPEN: the surface
    crosses it, so the cube behind it has surface too and must be placed. A move enters
    that cube through the open face: the face's 4 corners are known, the free ones are on
    the far face (fewer when other placed cubes have fixed some).
  * Moves take the oldest open face first (breadth-first; a cube's faces in the order
    -x, +x, -y, +y, -z, +z). When no open face is left the surface piece is closed:
    watertight inside the box. A start begins the next piece; its 8 corners are free.
  * Which move comes next depends only on the starts and the values placed, so a game
    can be replayed from its values (Game.replay): the training sequences and the
    generation later follow exactly the same rules.

walk(G) plays the game with a grid's own values. Every cube with surface is reached (a
crossed grid edge joins the 4 cubes around it through open faces), and the grid rebuilt
from the placed cubes (Game.grid_values: every other vertex takes the side of the
vertices it shares a cell with) gives the same mesh as the original grid.

Arrays are indexed [a, b, c] along (x, y, z); a fit's G vector (vertex id
a + (nx+1) (b + (ny+1) c)) is G.reshape(nz+1, ny+1, nx+1).transpose(2, 1, 0).

    python code/geomscrabble3d/board.py data/explorer/fits/positions/*:8:scalar:chamfer.json
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter, deque
from dataclasses import dataclass
from itertools import permutations, product
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.marching import SNAP_REL       # noqa: E402
from grid.grid import CORNER_IJK         # noqa: E402

FREE, KNOWN, OUTSIDE = 0, 1, 2
DIRECTIONS = np.array([[-1, 0, 0], [1, 0, 0], [0, -1, 0], [0, 1, 0], [0, 0, -1], [0, 0, 1]])
# FACE_CORNERS[d]: the 4 corners of a cube on its face towards DIRECTIONS[d]
FACE_CORNERS = np.array([[n for n in range(8) if CORNER_IJK[n, d // 2] == d % 2] for d in range(6)])
NEIGHBOURS = np.array([o for o in product((-1, 0, 1), repeat=3) if any(o)])   # vertices sharing a cell


@dataclass
class Move:
    """One cube to place. `state` and the known `values` are fixed when the move is
    offered; the free values are set by Game.place."""
    index: int
    cell: tuple
    parent: int            # the move whose open face this one enters through; -1 for a start
    direction: int         # 0..5, from the parent's cube to this one; -1 for a start
    state: np.ndarray      # (8,) FREE / KNOWN / OUTSIDE per corner
    values: np.ndarray     # (8,) the known values, NaN at the free corners until placed

    @property
    def free(self) -> int:
        return int((self.state != KNOWN).sum())


class Game:
    """The board: vertex values set so far, the placed cubes and the open faces."""

    def __init__(self, dims: int = 8, border: bool = True):
        self.dims, self.border = int(dims), bool(border)
        n = self.dims
        self.values = np.full((n + 1,) * 3, np.nan)          # NaN: not set yet
        self.owner = np.full((n,) * 3, -1, np.int64)          # index of the move placed in each cell
        self.queued = np.zeros((n,) * 3, bool)
        self.frontier: deque = deque()                        # open faces: (cell, parent move, direction)
        self.moves: list[Move] = []
        self.cut_faces = 0                                    # open faces on the box (only without border)
        self._offered: Move | None = None

    # ------------------------------------------------------------ moves
    def _offer(self, cell, parent: int, direction: int) -> Move:
        cell = tuple(int(v) for v in cell)
        if not all(0 <= v < self.dims for v in cell):
            raise ValueError(f"cell {cell} is outside the {self.dims}^3 box")
        if self.owner[cell] >= 0:
            raise ValueError(f"cell {cell} already has a cube")
        V = np.asarray(cell) + CORNER_IJK
        values = self.values[V[:, 0], V[:, 1], V[:, 2]].copy()
        state = np.where(np.isnan(values), FREE, KNOWN).astype(np.int8)
        if self.border:
            state[(state == FREE) & ((V == 0) | (V == self.dims)).any(1)] = OUTSIDE
        self._offered = Move(len(self.moves), cell, parent, direction, state, values)
        return self._offered

    def next(self) -> Move | None:
        """The move through the oldest open face, or None when the piece is closed."""
        while self.frontier:
            cell, parent, d = self.frontier.popleft()
            if self.owner[cell] < 0:
                return self._offer(cell, parent, d)
        return None

    def start(self, cell) -> Move:
        """A move that starts a new surface piece at `cell` (only when no face is open)."""
        if any(self.owner[c] < 0 for c, _, _ in self.frontier):
            raise ValueError("a start while open faces are left")
        return self._offer(cell, -1, -1)

    def place(self, move: Move, values) -> None:
        """Put the cube of the last offered move on the board. `values` (8,): the known
        corners may be NaN or must equal their values; OUTSIDE corners must be >= 0."""
        if move is not self._offered:
            raise ValueError("place the move that was offered last")
        v = np.asarray(values, float).reshape(8).copy()
        known = move.state == KNOWN
        v[known & np.isnan(v)] = move.values[known & np.isnan(v)]
        if np.isnan(v).any():
            raise ValueError("a free corner has no value")
        if not np.array_equal(v[known], move.values[known]):
            raise ValueError("a known corner was changed")
        if (v[move.state == OUTSIDE] < 0).any():
            raise ValueError("a corner on the border must be outside (>= 0)")
        V = np.asarray(move.cell) + CORNER_IJK
        self.values[V[:, 0], V[:, 1], V[:, 2]] = v
        move.values = v
        self.owner[move.cell] = move.index
        self.moves.append(move)
        self._offered = None
        inside = v < 0
        for d in range(6):
            if 0 < inside[FACE_CORNERS[d]].sum() < 4:                   # open face
                nb = tuple(int(x) for x in np.asarray(move.cell) + DIRECTIONS[d])
                if not all(0 <= x < self.dims for x in nb):
                    self.cut_faces += 1
                elif self.owner[nb] < 0 and not self.queued[nb]:
                    self.queued[nb] = True
                    self.frontier.append((nb, move.index, d))

    @property
    def closed(self) -> bool:
        return all(self.owner[c] >= 0 for c, _, _ in self.frontier)

    # ------------------------------------------------------------ checks and results
    def loose_cells(self) -> np.ndarray:
        """(m, 3) cells without a cube whose set corners have both signs: surface the game
        did not place. Empty in a closed game played from a grid."""
        n = self.dims
        S = np.where(np.isnan(self.values), 0, np.where(self.values < 0, -1, 1))
        has_in = np.zeros((n,) * 3, bool)
        has_out = np.zeros((n,) * 3, bool)
        for i, j, k in CORNER_IJK:
            c = S[i:i + n, j:j + n, k:k + n]
            has_in |= c < 0
            has_out |= c > 0
        return np.argwhere(has_in & has_out & (self.owner < 0))

    def grid_values(self) -> np.ndarray:
        """(n+1)^3 vertex values: the placed ones, and +-T elsewhere (T the largest |value|
        placed), on the side of the vertices each shares a cell with (spread outwards from
        the placed cubes; +T where nothing reaches). Raises if a vertex is reached from
        both sides: surface the game did not place."""
        S = np.where(np.isnan(self.values), 0, np.where(self.values < 0, -1, 1)).astype(np.int8)
        while True:
            P = np.pad(S, 1)
            pos = np.zeros(S.shape, bool)
            neg = np.zeros(S.shape, bool)
            for o in NEIGHBOURS:
                sl = P[1 + o[0]:P.shape[0] - 1 + o[0], 1 + o[1]:P.shape[1] - 1 + o[1], 1 + o[2]:P.shape[2] - 1 + o[2]]
                pos |= sl > 0
                neg |= sl < 0
            unset = S == 0
            if (unset & pos & neg).any():
                raise ValueError("a vertex next to both sides: the surface is not closed")
            if not (unset & (pos | neg)).any():
                break
            S[unset & pos] = 1
            S[unset & neg] = -1
        S[S == 0] = 1
        set_ = ~np.isnan(self.values)
        T = float(np.abs(self.values[set_]).max()) if set_.any() else 1.0
        return np.where(set_, self.values, S * T)

    def to_arrays(self) -> dict:
        """The game as arrays (the training sequence)."""
        m = self.moves
        return {"dims": self.dims, "border": self.border,
                "cell": np.array([mv.cell for mv in m], np.int16).reshape(-1, 3),
                "parent": np.array([mv.parent for mv in m], np.int32),
                "direction": np.array([mv.direction for mv in m], np.int8),
                "state": np.array([mv.state for mv in m], np.int8).reshape(-1, 8),
                "values": np.array([mv.values for mv in m], float).reshape(-1, 8)}

    @classmethod
    def replay(cls, arrays: dict) -> "Game":
        """Play a game again from its arrays: only the start cells and the values are used;
        every move must come out as recorded."""
        g = cls(int(arrays["dims"]), bool(arrays["border"]))
        for t in range(len(arrays["cell"])):
            if arrays["parent"][t] < 0:
                if g.next() is not None:
                    raise ValueError(f"move {t}: a start while open faces are left")
                mv = g.start(arrays["cell"][t])
            else:
                mv = g.next()
                if mv is None:
                    raise ValueError(f"move {t}: no open face left")
            rec = (tuple(int(v) for v in arrays["cell"][t]), int(arrays["parent"][t]), int(arrays["direction"][t]))
            if (mv.cell, mv.parent, mv.direction) != rec or not np.array_equal(mv.state, arrays["state"][t]):
                raise ValueError(f"move {t}: the game offers {mv.cell} from {mv.parent}, the record says {rec}")
            g.place(mv, arrays["values"][t])
        return g

    def summary(self) -> dict:
        free = Counter(mv.free for mv in self.moves)
        return {"cubes": len(self.moves), "starts": sum(mv.parent < 0 for mv in self.moves),
                "free_values": sum(mv.free for mv in self.moves),
                "free_per_cube": dict(sorted(free.items())),
                "cut_faces": self.cut_faces, "closed": self.closed, "loose_cells": len(self.loose_cells())}


# ---------------------------------------------------------------- from a grid
def snap(G: np.ndarray) -> np.ndarray:
    """Values within round-off of 0 set to 0 (outside), as the mesher does."""
    G = np.asarray(G, float)
    return np.where(np.abs(G) < SNAP_REL * max(float(np.abs(G).max()), 1e-300), 0.0, G)


def band(G: np.ndarray) -> np.ndarray:
    """(n, n, n) bool: the cells whose corners have both signs (the cells with surface)."""
    n = G.shape[0] - 1
    inside = np.asarray(G) < 0
    count = sum(inside[i:i + n, j:j + n, k:k + n].astype(int) for i, j, k in CORNER_IJK)
    return (count > 0) & (count < 8)


def cube_values(G: np.ndarray, cell) -> np.ndarray:
    V = np.asarray(cell) + CORNER_IJK
    return G[V[:, 0], V[:, 1], V[:, 2]]


def walk(G: np.ndarray, border: bool = True, rng: np.random.Generator | None = None, first=None) -> Game:
    """Play the game with the values of a cubic scalar grid G [a, b, c] ((n+1)^3). Each
    piece starts at its first cell with surface (x-major order), or a random one with
    `rng`; with `first` (a cell with surface), the first piece starts there. With
    `border`, the surface must not reach the border vertices."""
    G = snap(G)
    n = G.shape[0] - 1
    if G.shape != (n + 1,) * 3:
        raise ValueError(f"need a cubic grid, got vertex array {G.shape}")
    if border:
        inner = np.zeros(G.shape, bool)
        inner[1:-1, 1:-1, 1:-1] = True
        if (G[~inner] < 0).any():
            raise ValueError("the surface reaches the border of the box: walk with border=False")
    todo = np.argwhere(band(G))
    game = Game(n, border)
    if first is not None:
        first = tuple(int(x) for x in first)
        if not band(G)[first]:
            raise ValueError(f"the start cell {first} has no surface")
    while True:
        move = game.next()
        if move is None and first is not None:
            move, first = game.start(first), None
        if move is None:
            left = todo[game.owner[tuple(todo.T)] < 0] if len(todo) else todo
            if not len(left):
                break
            move = game.start(left[0] if rng is None else left[rng.integers(len(left))])
        game.place(move, cube_values(G, move.cell))
    return game


def symmetries() -> list:
    """The 48 rotations and reflections of the cube: (axis permutation, flips)."""
    return [(p, f) for p in permutations(range(3)) for f in product((False, True), repeat=3)]


def transform(G: np.ndarray, perm, flips) -> np.ndarray:
    A = np.transpose(G, perm)
    for ax in range(3):
        if flips[ax]:
            A = np.flip(A, ax)
    return np.ascontiguousarray(A)


# ---------------------------------------------------------------- fits and meshes
def fit_values(path) -> np.ndarray:
    """G [a, b, c] of a scalar grid fit with equal dims (grid_optimize.load_fit)."""
    from grid.grid_optimize import load_fit
    f = load_fit(path)
    if f["model"].kind != "scalar":
        raise ValueError(f"{path}: a {f['model'].kind} fit (the board is scalar only for now)")
    nx, ny, nz = f["grid"].vdims
    if not nx == ny == nz:
        raise ValueError(f"{path}: dims {f['grid'].dims}, the board needs a cubic grid")
    G = f["model"].split(f["params"])[0].detach().numpy()
    return G.reshape(nz, ny, nx).transpose(2, 1, 0).copy()


def mesh(G: np.ndarray, depth: int = 2):
    """(V, F) of the scalar grid G [a, b, c] on [-1, 1]^3 (the project's mesher)."""
    import torch
    from grid.grid import DT, Grid, GridModel
    from grid.grid_marching import marching_cubes
    n = G.shape[0] - 1
    model = GridModel(Grid.cube(n), "scalar")
    V, F, _ = marching_cubes(model, torch.as_tensor(G.transpose(2, 1, 0).reshape(-1), dtype=DT), depth)
    return V.detach().numpy(), np.asarray(F)


def same_mesh(G1: np.ndarray, G2: np.ndarray, depth: int = 2) -> bool:
    V1, F1 = mesh(G1, depth)
    V2, F2 = mesh(G2, depth)
    return V1.shape == V2.shape and np.array_equal(F1, F2) and np.allclose(V1, V2, rtol=0, atol=1e-12)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Play GeomScrabble3D with the values of scalar grid fits and check the game.")
    ap.add_argument("fits", nargs="+", help="scalar grid fit files (.json)")
    ap.add_argument("--depth", type=int, default=2, help="mesh depth for the round-trip check")
    args = ap.parse_args(argv)
    total = Counter()
    for path in args.fits:
        G = snap(fit_values(path))
        try:
            game, border = walk(G, border=True), "yes"
        except ValueError:
            game, border = walk(G, border=False), "no "
        s = game.summary()
        reached = np.array_equal(game.owner >= 0, band(G))
        same = same_mesh(G, game.grid_values(), args.depth)
        total.update({k: v for k, v in s["free_per_cube"].items()})
        print(f"{Path(path).name:48s} border {border}  cubes {s['cubes']:4d}  starts {s['starts']}  "
              f"free values {s['free_values']:4d} ({s['free_values'] / s['cubes']:.2f}/cube)  cut faces {s['cut_faces']:2d}  "
              f"all reached {'yes' if reached else 'NO'}  same mesh {'yes' if same else 'NO'}")
    n = sum(total.values())
    print("free corners per cube over all fits: " + ", ".join(f"{k}: {100 * v / n:.0f}%" for k, v in sorted(total.items())))


if __name__ == "__main__":
    main()
