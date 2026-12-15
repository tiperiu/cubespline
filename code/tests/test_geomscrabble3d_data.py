"""
Tests for the GeomScrabble3D random shapes and datasets (code/geomscrabble3d/shapes.py,
data.py) and for playing from the beginning of a recorded game.
Run:  python -m pytest code/tests/test_geomscrabble3d_data.py -q
"""

import sys as _sys
from pathlib import Path as _Path
_CODE = str(_Path(__file__).resolve().parents[1])          # .../code: makes `import core...` work
if _CODE not in _sys.path:                                  # when this file is run as a script
    _sys.path.insert(0, _CODE)

import numpy as np
import torch

from core.geometry import count_pieces
from geomscrabble3d import board as B
from geomscrabble3d import data as D
from geomscrabble3d import shapes as S
from geomscrabble3d import tokens as K
from geomscrabble3d.model import Config, GeomScrabble
from geomscrabble3d.play import play


def test_random_shapes_are_valid_and_made_again_from_their_seed():
    sizes = []
    for i in range(12):
        G, rec = S.random_grid(np.random.default_rng([7, i]), 8)
        game = B.walk(G, border=True)                        # inside the box
        s = game.summary()
        assert s["starts"] == 1 and s["cubes"] >= 16 and game.closed
        assert count_pieces(B.mesh(G, 2)[1]) == 1
        assert np.array_equal(G, S.random_grid(np.random.default_rng([7, i]), 8)[0])
        sizes.append(s["cubes"])
    assert len(set(sizes)) > 6                               # different shapes


def test_rotations_are_rotations():
    rng = np.random.default_rng(0)
    for _ in range(20):
        R = S.rotation(rng)
        assert np.allclose(R @ R.T, np.eye(3), atol=1e-12) and abs(np.linalg.det(R) - 1) < 1e-12


def test_a_placed_sphere_keeps_its_distance_and_shifts_by_parts_of_a_cell():
    rec = {"parts": [{"kind": "sphere", "args": {"r": 0.6}, "R": np.eye(3), "at": np.zeros(3)}], "ops": []}
    rng = np.random.default_rng(3)
    a = S.place(rec, rng, 8, size=(0.5, 0.5), shift=0.0)
    G = S.sample(a, 8)
    v = -1 + 2 * np.arange(9) / 8
    X = np.stack(np.meshgrid(v, v, v, indexing="ij"), -1)
    r = 0.5 * 0.6 / (0.6 + 0.05)                              # size 0.5 of the probed half-extent
    assert np.allclose(G, np.linalg.norm(X - a["t"], axis=-1) - r, atol=1e-12)   # a true distance, scaled
    assert np.abs(a["t"]).max() < 0.05                        # shift 0: centred (to the probe's spacing)
    shifts = [S.place(rec, np.random.default_rng(s), 8, size=(0.5, 0.5), shift=1.0)["t"] for s in range(20)]
    d = np.abs(np.array(shifts) - a["t"])
    assert d.max() <= 0.25 + 0.05 and (d > 1e-3).any() and ((d % 0.25) > 1e-3).any()   # within a cell, not whole cells


def test_a_dataset_packs_the_games_of_its_shapes():
    data = D.make(10, seed=4, workers=2)
    assert D.count(data) == 10
    for i in range(10):
        g = D.game(data, i)
        want = K.encode(S.random_grid(np.random.default_rng([4, i]), 8)[0])
        assert all(np.array_equal(g[k], want[k]) for k in ("cell", "parent", "direction", "state"))
        assert np.array_equal(g["values"], want["values"])
        B.Game.replay(g)


def test_batches_take_games_of_similar_length():
    data = D.make(40, seed=5, workers=2)
    L = np.diff(data["offset"])
    bt = D.Batches(data, 8, np.random.default_rng(0))
    for _ in range(10):
        idx = bt.indices()
        assert len(set(idx)) == 8
        assert L[idx].max() - L[idx].min() <= np.sort(L)[-1] - np.sort(L)[0]
    b = bt.sample()
    assert b["move"].shape[0] == 8 and b["length"].max() == b["move"].shape[1]


def test_play_places_the_given_moves_then_the_model_plays():
    torch.manual_seed(0)
    model = GeomScrabble(Config(d=32, layers=1, heads=2))
    target = K.encode(S.random_grid(np.random.default_rng([9, 0]), 8)[0])
    k = len(target["cell"]) // 2
    game = play(model, 8, target["cell"][0], prefix=target, given=k, max_moves=k + 5)
    a = game.to_arrays()
    assert np.array_equal(a["cell"][:k], target["cell"][:k]) and np.array_equal(a["values"][:k], target["values"][:k])
    assert len(a["cell"]) > k                                 # the model went on
