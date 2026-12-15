"""
Tests for the GeomScrabble3D board (code/geomscrabble3d/board.py), on grids sampled from
simple shapes (no fits needed).
Run:  python -m pytest code/tests/test_geomscrabble3d.py -q
"""

import sys as _sys
from pathlib import Path as _Path
_CODE = str(_Path(__file__).resolve().parents[1])          # .../code: makes `import core...` work
if _CODE not in _sys.path:                                  # when this file is run as a script
    _sys.path.insert(0, _CODE)

import numpy as np
import pytest
import torch

from geomscrabble3d import board as B
from grid.grid import DT, Grid, GridModel
from grid.grid_marching import candidate_cells


def sampled(fn, n):
    """G [a, b, c] = fn(x, y, z) at the vertices of n^3 cells over [-1, 1]^3."""
    t = -1 + 2 * np.arange(n + 1) / n
    X, Y, Z = np.meshgrid(t, t, t, indexing="ij")
    return fn(X, Y, Z)


def sphere(c=(0.07, -0.05, 0.11), r=0.55):
    return lambda x, y, z: np.sqrt((x - c[0]) ** 2 + (y - c[1]) ** 2 + (z - c[2]) ** 2) - r


def torus(R=0.55, r=0.22):                                  # tilted and off-centre: no symmetry of the grid
    def g(x, y, z):
        x, y, z = x - 0.06, y + 0.04, z - 0.03
        x, z = 0.9 * x + 0.436 * z, -0.436 * x + 0.9 * z
        return np.sqrt((np.sqrt(x ** 2 + y ** 2) - R) ** 2 + z ** 2) - r
    return g


def two_spheres(x, y, z):
    return np.minimum(sphere((-0.45, 0.02, 0.0), 0.3)(x, y, z), sphere((0.47, 0.05, 0.03), 0.28)(x, y, z))


def bumps(n, seed=0):
    """A random smooth field with many pieces that reach the box (needs border=False)."""
    rng = np.random.default_rng(seed)
    c, w = rng.uniform(-1.1, 1.1, (14, 3)), rng.uniform(-1, 1, 14)
    return sampled(lambda x, y, z: 0.25 - sum(wi * np.exp(-((x - ci[0]) ** 2 + (y - ci[1]) ** 2 + (z - ci[2]) ** 2) / 0.08)
                                             for ci, wi in zip(c, w)), n)


SHAPES = {"sphere": (sphere(), 1), "torus": (torus(), 1), "two spheres": (two_spheres, 2)}


@pytest.mark.parametrize("n", [8, 16])
@pytest.mark.parametrize("name", list(SHAPES))
def test_the_walk_reaches_every_cube_with_surface_and_closes(name, n):
    fn, pieces = SHAPES[name]
    G = sampled(fn, n)
    game = B.walk(G)
    assert np.array_equal(game.owner >= 0, B.band(G))
    assert game.closed and game.cut_faces == 0 and len(game.loose_cells()) == 0
    assert game.summary()["starts"] == pieces


def test_the_band_is_the_meshers_cells_with_surface():
    for G in (sampled(torus(), 8), bumps(8)):
        model = GridModel(Grid.cube(8), "scalar")
        cells = candidate_cells(model, torch.as_tensor(G.transpose(2, 1, 0).reshape(-1), dtype=DT))
        assert {tuple(c) for c in cells} == {tuple(c) for c in np.argwhere(B.band(G))}


@pytest.mark.parametrize("G, border", [(sampled(sphere(), 8), True), (sampled(torus(), 8), True),
                                       (sampled(two_spheres, 8), True), (sampled(torus(), 16), True),
                                       (bumps(8), False), (bumps(16, 1), False)])
def test_the_rebuilt_grid_gives_the_same_mesh(G, border):
    game = B.walk(G, border=border)
    assert np.isnan(game.values).any()                      # only the cubes with surface were placed
    assert B.same_mesh(G, game.grid_values())


def test_the_vertices_without_a_cube_take_the_side_of_their_neighbours():
    G = sampled(sphere(r=0.8), 16)
    game = B.walk(G)
    unset = np.isnan(game.values)
    assert ((G < 0) & unset).sum() > 50                     # inside vertices away from the surface
    R = game.grid_values()
    assert np.array_equal(R[unset] < 0, G[unset] < 0)
    assert B.same_mesh(G, R)
    outside = np.where(unset, np.abs(R).max(), game.values)
    assert not B.same_mesh(G, outside)                       # a wrong side would change the mesh


def test_a_move_enters_through_an_open_face_and_copies_the_known_corners():
    G = B.snap(sampled(torus(), 16))
    game = B.walk(G)
    corners = set()
    for mv in game.moves:
        V = np.asarray(mv.cell) + B.CORNER_IJK
        known = mv.state == B.KNOWN
        assert np.array_equal(mv.values, G[V[:, 0], V[:, 1], V[:, 2]])
        assert all((tuple(v) in corners) == k for v, k in zip(V, known))    # known = set by an earlier cube
        if mv.parent >= 0:
            par = game.moves[mv.parent]
            assert par.index < mv.index
            assert tuple(np.asarray(par.cell) + B.DIRECTIONS[mv.direction]) == mv.cell
            entry = B.FACE_CORNERS[mv.direction ^ 1]                       # the face shared with the parent
            assert known[entry].all()
            assert 0 < (mv.values[entry] < 0).sum() < 4                     # it was open
            assert set(np.flatnonzero(~known)) <= set(B.FACE_CORNERS[mv.direction])   # free: far face only
        corners.update(map(tuple, V))
    assert sum(mv.free for mv in game.moves) == len(corners)


def test_with_the_border_the_border_corners_must_be_outside():
    game = B.walk(sampled(sphere(), 8))
    for mv in game.moves:
        V = np.asarray(mv.cell) + B.CORNER_IJK
        on_border = ((V == 0) | (V == 8)).any(1)
        assert not (on_border & (mv.state == B.FREE)).any()
    G = sampled(sphere(r=1.1), 8)                           # cut by the box
    with pytest.raises(ValueError):
        B.walk(G)
    game = B.walk(G, border=False)
    assert game.cut_faces > 0 and game.closed
    assert B.same_mesh(G, game.grid_values())


def test_place_keeps_the_rules():
    game = B.Game(8)
    mv = game.start((3, 3, 3))
    with pytest.raises(ValueError):
        game.place(mv, [np.nan] * 8)                         # a free corner without a value
    game.place(mv, [-1, 1, 1, 1, 1, 1, 1, 1])
    nxt = game.next()                                        # through one of the open faces at corner 0
    assert nxt.parent == 0 and nxt.free == 4
    bad = nxt.values.copy()
    bad[np.flatnonzero(nxt.state == B.KNOWN)[0]] += 0.5
    with pytest.raises(ValueError):
        game.place(nxt, bad)                                 # a known corner changed
    with pytest.raises(ValueError):
        game.place(B.Game(8).start((0, 0, 0)), [1] * 8)      # not the move this game offered
    edge = B.Game(8)
    with pytest.raises(ValueError):
        edge.place(edge.start((0, 2, 2)), [-1, 1, 1, 1, 1, 1, 1, 1])   # corner 0 is on the border
    with pytest.raises(ValueError):
        game.start((5, 5, 5))                                # open faces are left


def test_a_game_replays_from_its_values():
    for G, kw in ((sampled(two_spheres, 16), {}), (sampled(torus(), 8), {"rng": np.random.default_rng(3)}),
                  (bumps(8), {"border": False})):
        a = B.walk(G, **kw).to_arrays()
        b = B.Game.replay(a).to_arrays()
        assert all(np.array_equal(a[k], b[k]) for k in a)
    a = B.walk(sampled(torus(), 8)).to_arrays()
    a["cell"][[5, 6]] = a["cell"][[6, 5]]
    with pytest.raises(ValueError):
        B.Game.replay(a)


def test_a_random_start_reaches_the_same_cubes():
    G = sampled(torus(), 8)
    first = B.walk(G)
    for seed in range(3):
        game = B.walk(G, rng=np.random.default_rng(seed))
        assert np.array_equal(game.owner >= 0, first.owner >= 0)
        assert B.same_mesh(G, game.grid_values())
    assert len({B.walk(G, rng=np.random.default_rng(s)).moves[0].cell for s in range(5)}) > 1


def test_the_48_symmetries():
    S = B.symmetries()
    G = B.snap(sampled(torus(), 8))
    images = [B.transform(G, p, f) for p, f in S]
    assert len(S) == 48 and len({A.tobytes() for A in images}) == 48
    faces = len(B.mesh(G)[1])
    for A in images:
        game = B.walk(A)
        assert np.array_equal(game.owner >= 0, B.band(A)) and game.closed
        assert B.same_mesh(A, game.grid_values())
        assert len(B.mesh(A)[1]) == faces
