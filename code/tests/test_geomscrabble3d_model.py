"""
Tests for the GeomScrabble3D tokens and model (code/geomscrabble3d/tokens.py, model.py,
play.py), with tiny models on the CPU.
Run:  python -m pytest code/tests/test_geomscrabble3d_model.py -q
"""

import sys as _sys
from pathlib import Path as _Path
_CODE = str(_Path(__file__).resolve().parents[1])          # .../code: makes `import core...` work
if _CODE not in _sys.path:                                  # when this file is run as a script
    _sys.path.insert(0, _CODE)

import numpy as np
import torch

from geomscrabble3d import board as B
from geomscrabble3d import tokens as K
from geomscrabble3d.model import Config, GeomScrabble, Rope3D, loss_and_stats
from geomscrabble3d.play import compare, play
from test_geomscrabble3d import sampled, sphere, torus

TINY = Config(d=64, layers=2, heads=4)


def test_levels_keep_the_sign_and_their_middle():
    v = np.concatenate([np.linspace(-4, 4, 2001), [0.0, -1e-12, 1e-12, -K.STEP, K.STEP]])
    k = K.to_level(v)
    assert k.min() >= 0 and k.max() < K.LEVELS
    assert np.array_equal(K.from_level(k) < 0, v < 0)                     # 0 stays outside
    assert np.array_equal(K.to_level(K.from_level(np.arange(K.LEVELS))), np.arange(K.LEVELS))
    inside = np.abs(v) < K.VMAX
    assert np.abs(K.quantize(v) - v)[inside].max() <= K.STEP / 2 + 1e-12


def test_values_are_in_cells_and_the_game_keeps_its_moves():
    G = sampled(torus(), 8)
    Q, s = K.cells_grid(G)
    Q3, s3 = K.cells_grid(3.7 * G)                          # any positive scale: the same values in cells
    assert abs(s3 / s - 3.7) < 1e-12 and np.array_equal(Q, Q3)
    _, s_sphere = K.cells_grid(sampled(sphere(), 8))
    assert abs(s_sphere / (2 / 8) - 1) < 0.05               # a distance: |grad G| per cell = h
    a = K.encode(3.7 * G)
    assert np.array_equal(a["cell"], B.walk(G).to_arrays()["cell"])      # the signs, so the moves, unchanged
    assert np.array_equal(a["values"], K.quantize(a["values"]))
    B.Game.replay(a)


def test_tokens_hold_the_known_values_states_and_targets():
    a = K.encode(sampled(sphere(), 8))
    t = K.game_tokens(a)
    known = a["state"] == B.KNOWN
    assert torch.equal(t["move"][:, :8], torch.as_tensor(np.where(known, a["values"], 0), dtype=torch.float32))
    assert torch.equal(t["move"][:, 8:32].reshape(-1, 8, 3).argmax(-1), torch.as_tensor(a["state"], dtype=torch.int64))
    assert torch.equal(t["move"][:, 32:].argmax(-1), torch.as_tensor(a["direction"] + 1, dtype=torch.int64))
    assert torch.equal(t["target"], torch.as_tensor(K.to_level(a["values"])))
    b = K.collate([t, K.game_tokens(K.encode(sampled(torus(), 8)))])
    assert b["move"].shape[1] == max(len(t["cell"]), len(b["cell"][1])) and (b["state"][0, len(t["cell"]):] == B.KNOWN).all()


def test_rope_depends_only_on_the_offset():
    torch.manual_seed(0)
    rope = Rope3D(64, 10, 1.0, 0.05)
    q, k = torch.randn(1, 1, 1, 64), torch.randn(1, 1, 1, 64)
    def score(pq, pk):
        aq, ak = rope.angles(torch.tensor([[pq]])), rope.angles(torch.tensor([[pk]]))
        return float((rope(q, aq) * rope(k, ak)).sum())
    s = score([1, 2, 3], [4, 2, 0])
    assert abs(score([5, 0, 7], [8, 0, 4]) - s) < 1e-4
    assert abs(score([1, 2, 3], [4, 3, 0]) - s) > 1e-3                    # another offset, another score


def test_the_model_sees_offsets_not_places_and_not_the_future():
    torch.manual_seed(0)
    model = GeomScrabble(TINY).eval()
    t = K.game_tokens(K.encode(sampled(torus(), 8)))
    b = K.collate([t])
    with torch.no_grad():
        ref = model(b)
        moved = dict(b, cell=b["cell"] + torch.tensor([3, -2, 5]))
        assert torch.allclose(model(moved), ref, atol=1e-4)              # translation: same predictions
        j = 20
        later = {k: v.clone() for k, v in b.items()}
        later["cube"][0, j:] += 1.0                                       # change cube j and everything after it
        later["move"][0, j + 1:] = 0.0
        out = model(later)
        assert torch.allclose(out[0, :j], ref[0, :j], atol=1e-5)          # the moves before j see nothing of it
        assert not torch.allclose(out[0, j + 1:], ref[0, j + 1:], atol=1e-3)


def test_a_corner_sees_the_free_corners_before_it_only():
    torch.manual_seed(1)
    model = GeomScrabble(TINY).eval()
    b = K.collate([K.game_tokens(K.encode(sampled(sphere(), 8)))])
    t0 = 0                                                                # the start: all 8 corners free
    with torch.no_grad():
        ref = model(b)
        c = {k: v.clone() for k, v in b.items()}
        c["cube"][0, t0, 5] += 0.7                                        # the true value of corner 5
        out = model(c)
    assert torch.allclose(out[0, t0, :6], ref[0, t0, :6], atol=1e-5)
    assert not torch.allclose(out[0, t0, 6:], ref[0, t0, 6:], atol=1e-4)


def test_outside_corners_get_only_levels_at_or_above_0():
    torch.manual_seed(2)
    model = GeomScrabble(TINY).eval()
    a = K.encode(sampled(sphere(r=0.8), 8))                                # reaches the border vertices
    b = K.collate([K.game_tokens(a)])
    with torch.no_grad():
        logits = model(b)
    out = b["state"] == B.OUTSIDE
    assert out.any()
    assert (logits[out].argmax(-1) >= K.LEVELS // 2).all() and (logits[out][:, :K.LEVELS // 2] < -1e8).all()


def test_a_tiny_model_learns_one_shape_and_rebuilds_it():
    torch.manual_seed(0)
    G = sampled(sphere(r=0.4), 8)
    target = K.encode(G)
    batch = K.collate([K.game_tokens(target)])
    model = GeomScrabble(Config(d=96, layers=2, heads=4))
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3)
    for step in range(600):
        loss, st = loss_and_stats(model, batch)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if st["level_acc"] == 1.0 and step > 50:
            break
    assert st["level_acc"] == 1.0
    game = play(model, 8, target["cell"][0])
    c = compare(game, target, G)
    assert c["identical"] and c["closed"] and c["to_target"]["rms"] == 0.0
    assert c["to_original"]["rms"] < 0.01                                 # only the 256 levels
