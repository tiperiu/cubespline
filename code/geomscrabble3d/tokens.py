"""
tokens.py -- GeomScrabble3D games as model inputs: values in cells, 256 levels, tokens.

Values. The values have no meaning of their own: only the surface G = 0 counts, and it
does not change when G is multiplied by a positive number. That scale is free, so each
grid is divided by the median |grad G| per cell over its cells with surface: a choice of
units (G then changes by about 1 per cell near the surface), not a statement about the
values. Each value is then one of 256 levels over [-3, 3] (steps of 3/128 = 0.023): 128
levels below 0 and 128 at or above, so a level never changes a sign (0 is outside). The
grid is quantized before the game is played, so the game, the tokens and the model all
see the same values, and the moves are the same as with the original values (the signs
are).

Tokens. A game of m moves is 2m tokens, per move:
  move token   the cube about to be placed: its known values (0 where free), the state
               of each corner (free / known / outside), the direction it came from
  cube token   the placed cube: its 8 values
Both carry the cube's cell (a, b, c), used only as relative 3D rotary encoding in
attention. The model predicts each move's free values at its move token.
"""

from __future__ import annotations

import numpy as np
import torch

from geomscrabble3d import board as B
from grid.grid import CORNER_IJK

LEVELS = 256
VMAX = 3.0                                   # cells
STEP = VMAX / (LEVELS // 2)
MOVE_FEATURES = 8 + 8 * 3 + 7                # known values, corner states, direction (start = 0)


def to_level(v) -> np.ndarray:
    """Level 0..255 of each value (in cells): 0..127 below 0, 128..255 at or above."""
    v = np.asarray(v, float)
    k = np.minimum(np.floor(np.abs(v) / STEP), LEVELS // 2 - 1).astype(np.int64)
    return np.where(v < 0, LEVELS // 2 - 1 - k, LEVELS // 2 + k)


def from_level(k) -> np.ndarray:
    """The value (in cells) at the middle of each level."""
    k = np.asarray(k, np.int64)
    return np.where(k < LEVELS // 2, -(LEVELS // 2 - 1 - k + 0.5), k - LEVELS // 2 + 0.5) * STEP


def quantize(v) -> np.ndarray:
    return from_level(to_level(v))


def cell_scale(G: np.ndarray) -> float:
    """Median |grad G| per cell (trilinear gradient at the cell centres) over the cells
    with surface; 1 if there are none."""
    G = np.asarray(G, float)
    n = G.shape[0] - 1
    corner = [G[i:i + n, j:j + n, k:k + n] for i, j, k in CORNER_IJK]
    grad = [sum(c * (1 if CORNER_IJK[m, ax] else -1) for m, c in enumerate(corner)) / 4 for ax in range(3)]
    band = B.band(G)
    if not band.any():
        return 1.0
    return float(np.median(np.sqrt(sum(g ** 2 for g in grad))[band]))


def cells_grid(G: np.ndarray) -> tuple[np.ndarray, float]:
    """(G in cells, quantized to the levels; the scale it was divided by)."""
    G = B.snap(G)
    s = cell_scale(G)
    return quantize(G / s), s


def encode(G: np.ndarray, border: bool = True, rng: np.random.Generator | None = None) -> dict:
    """The game of a grid G [a, b, c], in cells and quantized (Game.to_arrays plus 'scale')."""
    Q, s = cells_grid(G)
    arrays = B.walk(Q, border=border, rng=rng).to_arrays()
    arrays["scale"] = s
    return arrays


def move_features(state, values, direction) -> np.ndarray:
    """(..., MOVE_FEATURES): known values (0 where not known), one-hot corner states,
    one-hot direction (0 for a start, 1 + d otherwise)."""
    state = np.asarray(state, np.int64)
    values = np.asarray(values, float)
    known = state == B.KNOWN
    direction = np.asarray(direction, np.int64)
    return np.concatenate([np.where(known, np.nan_to_num(values), 0.0),
                           np.eye(3)[state].reshape(*state.shape[:-1], 24),
                           np.eye(7)[direction + 1]], -1)


def game_tokens(arrays: dict) -> dict:
    """Tensors of one game for the model (float32)."""
    state = np.asarray(arrays["state"], np.int64)
    values = np.asarray(arrays["values"], float)
    cell = np.asarray(arrays["cell"], np.int64)
    n = int(arrays["dims"])
    return {"move": torch.as_tensor(move_features(state, values, arrays["direction"]), dtype=torch.float32),
            "cube": torch.as_tensor(values, dtype=torch.float32),
            "cell": torch.as_tensor(cell),
            "state": torch.as_tensor(state),
            "target": torch.as_tensor(to_level(values)),
            "start": torch.tensor(int((cell[0, 0] * n + cell[0, 1]) * n + cell[0, 2])),   # the start cube's index
            "size": torch.tensor(float(len(cell)))}                                    # cubes in the shape


def collate(games: list[dict]) -> dict:
    """Pad a list of game_tokens to one batch; 'length' holds the number of moves."""
    m = max(len(g["cell"]) for g in games)
    out = {}
    for key in ("move", "cube", "cell", "state", "target"):
        x = games[0][key]
        pad = torch.zeros((len(games), m) + x.shape[1:], dtype=x.dtype)
        if key == "state":
            pad.fill_(B.KNOWN)                                  # padding: nothing to predict
        for i, g in enumerate(games):
            pad[i, :len(g[key])] = g[key]
        out[key] = pad
    out["length"] = torch.tensor([len(g["cell"]) for g in games])
    out["start"] = torch.stack([g["start"] for g in games])
    out["size"] = torch.stack([g["size"] for g in games])
    return out
