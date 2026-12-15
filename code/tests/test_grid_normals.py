"""
Tests for the grid fit WITH normals (code/grid_normals), kept apart from code/grid.
Most are the normals tests of code/tests/test_grid.py as of commit 02487f7, pointed at
grid_normals; the last ones check that the two methods stay separate.
Run:  python -m pytest code/tests/test_grid_normals.py -q
"""

import sys as _sys
from pathlib import Path as _Path
_CODE = str(_Path(__file__).resolve().parents[1])          # .../code: makes `import core...` work
if _CODE not in _sys.path:                                  # when this file is run as a script
    _sys.path.insert(0, _CODE)

import json
import os
import tempfile

import numpy as np
import torch

import grid.grid_optimize as GO_P
import grid_normals.grid_optimize as GO
from core.paths import FITS
from grid import targets as T_P
from grid.grid import DT, Grid, GridModel
from grid_normals import targets as T

RNG = np.random.default_rng(0)


def _sphere(c=(0.05, -0.1, 0.02), r=0.55):
    c = np.asarray(c)
    return lambda X: np.linalg.norm(X - c, axis=-1) - r


def test_example_clouds_with_and_without_normals():
    grid = Grid.cube(4)
    t = T.load_target(grid, points="sphere_medium", n=500)
    assert not t.normals_estimated and t.normals.shape == (500, 3)
    assert torch.allclose(t.normals.norm(dim=-1), torch.ones(500, dtype=DT), atol=1e-4)
    t = T.load_target(grid, points="torus_medium_no_normals", n=500)
    assert t.normals_estimated and len(t.points) == 500


def test_point_cloud_files_and_normal_estimation():
    fn = _sphere()
    P, N = T.function_samples(fn, Grid.cube(1), 3000, 0)[:2]
    with tempfile.TemporaryDirectory() as d:
        with_n = os.path.join(d, "a.xyz")
        np.savetxt(with_n, np.concatenate([P, N], 1), header="x y z nx ny nz")
        without = os.path.join(d, "b.csv")
        np.savetxt(without, P, delimiter=",")
        P1, N1 = T.load_point_cloud(with_n)
        assert np.allclose(P1, P) and np.allclose(N1, N)
        P2, N2 = T.load_point_cloud(without)
        assert np.allclose(P2, P) and N2 is None
        assert np.allclose(T_P.load_point_cloud(with_n), P)      # the positions method reads x y z only
    Ne = T.estimate_normals(P)
    cos = (Ne * N).sum(1)
    assert (cos > 0).all() and np.median(cos) > 0.999          # oriented outward, no flips


def test_labels_and_distances_from_tangent_planes():
    grid = Grid.cube(6)
    fn = _sphere()
    X = torch.as_tensor(RNG.uniform(-1, 1, (3000, 3)), dtype=DT)
    truth = np.where(fn(X.numpy()) > 0, 1.0, -1.0)
    P, N = T.function_samples(fn, grid, 5000, 1)[:2]
    tp = T.target_from_points(P, None, "sphere cloud", grid, n=1000)
    assert (tp.label(X).numpy() == truth).mean() > 0.99
    near = np.abs(fn(X.numpy())) < 0.1
    e = np.abs(tp.distance(X)[near] - np.abs(fn(X.numpy()))[near])
    assert np.median(e) < 0.003 and e.max() < 3 * tp.spacing()


def _quick_cfg(kind):
    return GO.GridFitConfig(model=kind, sampson_iters=30, iters=60, samples=1500)


def test_chamfer_fit_of_a_sphere():
    grid = Grid.cube(6)
    target = T.target_from_function(_sphere(), "sphere", grid, n=2000)
    for kind, tol in (("scalar", 0.05), ("warp", 0.03)):
        model = GridModel(grid, kind)
        p, _ = GO.fit(model, target, _quick_cfg(kind), verbose=False)
        err = GO.evaluate(model, p, target, depth=2, n=5000)
        assert err["surface_pieces"] == 1 and err["watertight"], (kind, err)
        assert err["rms_in_cells"] < tol, (kind, err["rms_in_cells"])


def test_chamfer_fit_of_a_point_cloud():
    grid = Grid.cube(6)
    P, _ = T.function_samples(_sphere(), grid, 4000, 2)[:2]
    target = T.target_from_points(P, None, "sphere cloud", grid, n=2000)
    model = GridModel(grid, "scalar")
    p, _ = GO.fit(model, target, _quick_cfg("scalar"), verbose=False)
    err = GO.evaluate(model, p, target, depth=2, n=4000)
    assert err["surface_pieces"] == 1 and err["rms_in_cells"] < 0.08, err


def test_shell_points_along_the_normals():
    grid = Grid.cube(8)
    fn = _sphere()
    target = T.target_from_function(fn, "sphere", grid, n=2000)
    X, y, d = GO.shell_points(target, grid, n=2000)
    g = fn(X.numpy())
    assert np.array_equal(y.numpy(), np.where(g > 0, 1.0, -1.0))
    assert np.allclose(d.numpy(), np.abs(g) / grid.h, atol=1e-6)
    assert d.min() > 0.2 and d.max() < 1.6 and 0.4 < (y > 0).double().mean() < 0.6


def test_fits_are_marked_and_kept_apart():
    assert GO.T is T and GO_P.T is T_P and T is not T_P
    assert GO.GRID_FITS == FITS / "grid_normals" and GO_P.GRID_FITS == FITS / "grid"
    assert not hasattr(T_P.GridTarget, "normals") or "normals" not in T_P.GridTarget.__dataclass_fields__
    grid = Grid.cube(4)
    target = T.load_target(grid, function="sphere_medium", n=1000)
    model = GridModel(grid, "warp")
    cfg = GO.GridFitConfig(model="warp", sampson_iters=10, iters=0)
    p, info = GO.fit(model, target, cfg, verbose=False)
    err = GO.evaluate(model, p, target, depth=2, n=2000)
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "fit.json")
        GO.save_fit(path, model, p.numpy(), target, cfg, err, info)
        assert json.load(open(path))["normals"] is True
        back = GO.load_fit(path)
    assert back["model"].kind == "warp" and torch.allclose(back["params"], p)
    assert back["target"] is not None and back["target"].normals.shape[1] == 3


if __name__ == "__main__":
    import time
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            t0 = time.time()
            fn()
            print(f"ok  {name}  ({time.time() - t0:.1f}s)")
