"""
Tests for GeomScrabble3D from point clouds (code/geomscrabble3d/clouds.py, the cloud tokens
of model.py), with tiny models on the CPU.
Run:  python -m pytest code/tests/test_geomscrabble3d_clouds.py -q
"""

import sys as _sys
from pathlib import Path as _Path
_CODE = str(_Path(__file__).resolve().parents[1])          # .../code: makes `import core...` work
if _CODE not in _sys.path:                                  # when this file is run as a script
    _sys.path.insert(0, _CODE)

import numpy as np
import torch

from geomscrabble3d import board as B
from geomscrabble3d import clouds as C
from geomscrabble3d import shapes as S
from geomscrabble3d import tokens as K
from geomscrabble3d.model import Config, GeomScrabble, loss_and_stats
from geomscrabble3d.play import play, play_batch
from test_geomscrabble3d import sampled, sphere, torus

TINY = Config(d=64, layers=2, heads=4, cond="cloud")


def sphere_cloud(center, r, count, rng):
    """Points on a sphere, in cells of the 8^3 box (center, r in world units)."""
    u = rng.normal(size=(count, 3))
    return C.to_cells(np.asarray(center) + r * u / np.linalg.norm(u, axis=1, keepdims=True), 8)


def test_cloud_points_lie_on_the_exact_surface():
    G, placed = S.random_grid(np.random.default_rng([0, 3]), 8)
    P = C.surface_cloud(placed, 8, 500, np.random.default_rng(0))
    assert P.shape == (500, 3) and (P > 0).all() and (P < 8).all()
    assert np.abs(C.field(placed, C.to_world(P, 8))).max() < 1e-9
    assert np.array_equal(np.sign(C.field(placed, C.to_world(np.argwhere(np.ones((9, 9, 9))), 8))).reshape(9, 9, 9),
                          np.sign(G))                                          # the same field as the grid's


def test_a_walk_can_start_at_a_given_cell_with_surface():
    Q, _ = K.cells_grid(sampled(torus(), 8))
    default = B.walk(Q).to_arrays()
    cells = np.argwhere(B.band(Q))
    first = tuple(cells[len(cells) // 2])
    g = B.walk(Q, first=first)
    a = g.to_arrays()
    assert tuple(a["cell"][0]) == first and g.closed
    assert set(map(tuple, a["cell"])) == set(map(tuple, default["cell"]))
    assert B.same_mesh(g.grid_values(), B.Game.replay(default).grid_values())
    try:
        B.walk(Q, first=(0, 0, 0))
        raise AssertionError("a start without surface was accepted")
    except ValueError:
        pass


def test_cloud_tokens_and_views():
    rng = np.random.default_rng(0)
    P = sphere_cloud([0.1, 0, -0.1], 0.5, 400, rng)
    a = C.cloud_arrays(P, 8)
    assert np.allclose(a["cell"][a["point_cell"]] + 0.5 + a["offset"], P)
    assert np.abs(a["offset"]).max() <= 0.5
    c = C.densest_cell(P, 8)
    counts = [(C.point_cells(P, 8) == np.array(cell)).all(1).sum() for cell in a["cell"]]
    assert (C.point_cells(P, 8) == np.array(c)).all(1).sum() == max(counts)
    half = C.view(P, rng, partial=True)
    assert 0.3 * len(P) < len(half) < 0.7 * len(P)
    assert len(C.view(P, rng, 50)) == 50
    assert np.abs(C.view(P, rng, noise=0.1) - P).std() > 0.05


def test_the_cloud_is_seen_at_its_offset_and_padding_changes_nothing():
    torch.manual_seed(0)
    model = GeomScrabble(TINY).eval()
    rng = np.random.default_rng(1)
    Q, _ = K.cells_grid(sampled(sphere(r=0.5), 8))
    t = K.game_tokens(B.walk(Q).to_arrays() | {"scale": 1.0})
    P = sphere_cloud([0, 0, 0], 0.5, 200, rng)
    b = K.collate([t])
    b.update(C.cloud_batch([P], 8))
    with torch.no_grad():
        ref = model(b)
        sh = torch.tensor([2, -1, 3])
        assert torch.allclose(model(dict(b, cell=b["cell"] + sh, cloud_cell=b["cloud_cell"] + sh)), ref, atol=1e-4)
        assert not torch.allclose(model(dict(b, cloud_cell=b["cloud_cell"] + sh)), ref, atol=1e-4)
        big = sphere_cloud([0.2, 0.1, 0], 0.7, 900, rng)                      # a larger cloud and a longer game
        t2 = K.game_tokens(K.encode(sampled(sphere(r=0.7), 8)))
        b2 = K.collate([t, t2])
        b2.update(C.cloud_batch([P, big], 8))
        out = model(b2)
        m = len(t["cell"])
        assert torch.allclose(out[0, :m], ref[0], atol=1e-4)


def test_a_tiny_cloud_model_rebuilds_two_shapes_from_their_clouds():
    torch.manual_seed(0)
    rng = np.random.default_rng(2)
    shapes = [((-0.2, 0.1, 0.0), 0.35), ((0.15, -0.1, 0.1), 0.5)]
    targets, clouds = [], []
    for c, r in shapes:
        G = sampled(sphere(c=c, r=r), 8)
        Q, _ = K.cells_grid(G)
        P = sphere_cloud(c, r, 300, rng)
        start = C.densest_cell(P, 8, B.band(Q))
        targets.append(B.walk(Q, first=start).to_arrays() | {"scale": 1.0})
        clouds.append(P)
    batch = K.collate([K.game_tokens(t) for t in targets])
    batch.update(C.cloud_batch(clouds, 8))
    model = GeomScrabble(Config(d=96, layers=2, heads=4, cond="cloud"))
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3)
    for step in range(1500):
        loss, st = loss_and_stats(model, batch)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if st["level_acc"] == 1.0 and step > 50:
            break
    assert st["level_acc"] == 1.0
    starts = np.array([t["cell"][0] for t in targets])
    games = play_batch(model, 2, 8, temperature=0, starts=starts, cond=C.cloud_batch(clouds, 8))
    for g, t in zip(games, targets):
        a = g.to_arrays()
        assert g.closed and np.array_equal(a["cell"], t["cell"]) and np.array_equal(a["values"], t["values"])
    alone = play(model, 8, tuple(starts[1]), cond=C.cloud_batch(clouds[1:], 8))
    assert np.array_equal(alone.to_arrays()["values"], targets[1]["values"])
