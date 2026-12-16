"""
Tests for GeomScrabble3D conditions, batched play and the generation report
(code/geomscrabble3d/model.py, play.py, generation.py), with tiny models on the CPU.
Run:  python -m pytest code/tests/test_geomscrabble3d_generation.py -q
"""

import sys as _sys
from pathlib import Path as _Path
_CODE = str(_Path(__file__).resolve().parents[1])          # .../code: makes `import core...` work
if _CODE not in _sys.path:                                  # when this file is run as a script
    _sys.path.insert(0, _CODE)

import numpy as np
import torch

from geomscrabble3d import board as B
from geomscrabble3d import generation as GEN
from geomscrabble3d import tokens as K
from geomscrabble3d.model import Config, GeomScrabble, init_from, loss_and_stats, save
from geomscrabble3d.play import play, play_batch
from test_geomscrabble3d import sampled, sphere, torus

TINY = Config(d=64, layers=2, heads=4)
TINY_SIZE = Config(d=64, layers=2, heads=4, cond="size")


def test_the_size_reaches_every_move_and_the_condition_has_no_place():
    torch.manual_seed(0)
    model = GeomScrabble(TINY_SIZE).eval()
    b = K.collate([K.game_tokens(K.encode(sampled(torus(), 8)))])
    assert b["size"][0] == b["length"][0]
    with torch.no_grad():
        ref, start = model.forward_all(b)
        assert start.shape == (1, 8 ** 3)
        moved = dict(b, cell=b["cell"] + torch.tensor([3, -2, 5]))
        assert torch.allclose(model(moved), ref, atol=1e-4)              # still only offsets between cubes
        other = model(dict(b, size=b["size"] * 2))
        assert not torch.allclose(other[0, 0], ref[0, 0], atol=1e-4)     # the first move already sees the size
        dropped = model(dict(b, cond_use=torch.tensor([False])))
        none = model.hidden(b["move"], b["cube"], b["cell"], b["length"], model.prefix(None, 1, "cpu"))[0]
        assert torch.allclose(model.hidden(b["move"], b["cube"], b["cell"], b["length"],
                                           model.prefix(dict(b, cond_use=torch.tensor([False])), 1, "cpu"))[0], none)
        assert not torch.allclose(dropped, ref, atol=1e-4)


def test_a_conditioned_model_starts_from_an_unconditioned_one(tmp_path):
    torch.manual_seed(0)
    plain = GeomScrabble(TINY)
    save(plain, tmp_path / "plain.pt")
    model = GeomScrabble(TINY_SIZE)
    left = init_from(model, tmp_path / "plain.pt")
    assert left and all(k.split(".")[0] in ("null", "size_in", "start_head") for k in left)
    for k, v in plain.state_dict().items():
        assert torch.equal(model.state_dict()[k], v)


def test_batched_play_plays_each_game_as_play_alone():
    torch.manual_seed(3)
    model = GeomScrabble(TINY).eval()
    starts = np.array([[3, 3, 3], [2, 4, 3], [4, 2, 2]])
    games = play_batch(model, 3, 8, starts=starts, temperature=0, max_moves=25)
    for g, s in zip(games, starts):
        alone = play(model, 8, tuple(s), max_moves=25)
        a, b = alone.to_arrays(), g.to_arrays()
        assert np.array_equal(a["cell"], b["cell"]) and np.array_equal(a["values"], b["values"])


def test_a_tiny_conditioned_model_picks_the_start_and_the_shape_by_size():
    torch.manual_seed(0)
    targets = [K.encode(sampled(sphere(r=0.3), 8)), K.encode(sampled(sphere(r=0.55), 8))]
    sizes = [len(t["cell"]) for t in targets]
    assert sizes[0] < sizes[1]
    batch = K.collate([K.game_tokens(t) for t in targets])
    model = GeomScrabble(Config(d=96, layers=2, heads=4, cond="size"))
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3)
    for step in range(1500):
        loss, st = loss_and_stats(model, batch)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if st["level_acc"] == 1.0 and st["start_acc"] == 1.0 and step > 50:
            break
    assert st["level_acc"] == 1.0 and st["start_acc"] == 1.0
    games = play_batch(model, 2, 8, temperature=0, cond={"size": torch.tensor(sizes, dtype=torch.float32)})
    for g, t in zip(games, targets):
        a = g.to_arrays()
        assert g.closed and np.array_equal(a["cell"], t["cell"]) and np.array_equal(a["values"], t["values"])


def test_shape_measures_of_a_sphere_and_a_torus():
    rng = np.random.default_rng(0)
    r = 0.6                                                               # on [-1, 1]^3: 2.4 cells at 8^3
    s = GEN.shape_stats(K.cells_grid(sampled(sphere(r=r), 8))[0], rng)
    assert s["mesh"] and s["watertight"] and s["pieces"] == 1 and s["genus"] == 0
    rc = r * 8 / 2
    assert abs(s["volume"] / (4 / 3 * np.pi * rc ** 3) - 1) < 0.12        # trilinear cells cut a curved surface
    assert abs(s["area"] / (4 * np.pi * rc ** 2) - 1) < 0.12
    assert s["sphericity"] > 0.97 and s["flatness"] > 0.95
    t = GEN.shape_stats(K.cells_grid(sampled(torus(), 8))[0], rng)
    assert t["genus"] == 1 and t["flatness"] < 0.6


def test_canonical_points_forget_rotation_and_shift():
    rng = np.random.default_rng(1)
    P = rng.normal(size=(256, 3)) * [2.0, 1.0, 0.5] + rng.normal(size=(256, 3)) ** 2 * 0.3
    from geomscrabble3d.shapes import rotation
    R = rotation(rng)
    Q = P @ R.T + [3.0, -1.0, 2.0]
    assert np.allclose(GEN.canonical(P), GEN.canonical(Q), atol=1e-8)
    X = torch.as_tensor(GEN.canonical(P)[None], dtype=torch.float32)
    assert GEN.chamfer_matrix(X, torch.as_tensor(GEN.canonical(Q)[None], dtype=torch.float32))[0, 0] < 1e-3
    assert GEN.ks([1, 2, 3], [1, 2, 3]) == 0 and GEN.ks([1, 2], [5, 6]) == 1


def test_open_faces_follow_the_game_until_it_closes():
    a = K.encode(sampled(torus(), 8))
    f = GEN.open_faces(a)
    assert len(f) == len(a["cell"]) and f[-1] == 0 and (f[:-1] > 0).all()
