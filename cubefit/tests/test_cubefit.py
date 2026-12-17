"""
Tests of the cubefit application (about 5 minutes):

    .venv/bin/python -m pytest cubefit/tests -q
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

from cubefit import DATA  # noqa: E402
from cubefit import field as FD  # noqa: E402
from cubefit import inside as IN  # noqa: E402
from cubefit import pipeline as PL  # noqa: E402
from cubefit import shapes as S  # noqa: E402
from grid.grid import DT, Grid, GridModel  # noqa: E402
from grid.grid_marching import mesh_check  # noqa: E402

QUIET = dict(echo=False)


def quick(**kw) -> PL.FitOptions:
    """Few steps: the tests check the plumbing, not the last digit of quality."""
    base = dict(res=8, iters=40, level_iters=20, sampson_iters=40, closed_iters=100, eval_points=4000)
    base.update(kw)
    return PL.FitOptions(**base)


def test_read_obj_polygons_negative_indices_and_slashes(tmp_path):
    p = tmp_path / "q.obj"
    p.write_text("v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nvn 0 0 1\n"
                 "f 1/1/1 2/2/1 3/3/1 4/4/1\nf -4//1 -2//1 -1//1\n")
    V, F = S.read_obj(p)
    assert V.shape == (4, 3)
    assert F.tolist() == [[0, 1, 2], [0, 2, 3], [0, 2, 3]]
    pts = tmp_path / "c.obj"
    pts.write_text("".join(f"v {x} {x * x} 0\n" for x in range(20)))
    sh = S.load_shape([pts])
    assert sh.kind == "points" and len(sh.V) == 20


def test_several_files_are_one_shape():
    sh = S.load_shape(sorted((DATA / "two_parts").glob("*.obj")))
    assert sh.kind == "soup" and len(sh.sources) == 2
    assert set(np.unique(sh.part)) == {0, 1}


def _sphere_inside(method, res=16, **kw):
    sh = S.load_shape([DATA / "sphere_soup.obj"])
    opts = PL.FitOptions(res=res).resolved()
    grid = PL.make_grid(sh.lo, sh.hi, opts)
    samples = S.surface_points(sh, 30000, 4000)
    io = IN.build_inside(sh, samples.cloud, grid, method, log=lambda m: None, **kw)
    return sh, grid, samples, io


def test_normals_of_a_flipped_soup_point_out():
    sh, grid, samples, io = _sphere_inside("rays")
    S.estimate_normals(sh, samples, io, step=min(io.v, grid.h / 2))
    out = (samples.cloud_normals * samples.cloud).sum(1) > 0          # the sphere is centred at 0
    assert out.mean() > 0.995


@pytest.mark.parametrize("method", ["rays", "flood", "winding"])
def test_inside_of_the_sphere(method):
    _, _, _, io = _sphere_inside(method)
    rng = np.random.default_rng(0)
    u = rng.standard_normal((2000, 3))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    for r, want in ((0.5, -1), (0.95, -1), (1.05, 1), (1.4, 1)):
        lab = io.label(torch.as_tensor(r * u)).numpy()
        assert (lab == want).mean() > 0.99, (method, r)


def test_winding_closes_a_large_gap_flood_does_not():
    sh = S.load_shape([DATA / "open_sphere_soup.obj"])
    grid = PL.make_grid(sh.lo, sh.hi, PL.FitOptions(res=16).resolved())
    cloud = S.surface_points(sh, 30000, 4000).cloud
    centre = torch.zeros(1, 3, dtype=DT)
    flood = IN.build_inside(sh, cloud, grid, "flood", log=lambda m: None)
    wind = IN.build_inside(sh, cloud, grid, "winding", log=lambda m: None)
    assert flood.label(centre).item() == 1                              # the outside leaked in
    assert wind.label(centre).item() == -1


@pytest.mark.parametrize("kind", ["scalar", "warp"])
def test_refine_gives_the_same_field(kind):
    g = Grid((-1, -1, -1), 0.5, (4, 4, 4))
    m = GridModel(g, kind)
    gen = torch.Generator().manual_seed(0)
    G = torch.randn(g.num_vertices, generator=gen, dtype=DT)
    D = 0.3 * torch.randn(g.num_vertices, 3, generator=gen, dtype=DT) if kind == "warp" else None
    p = m.join(G, D)
    m2, p2 = FD.refine(m, p)
    assert m2.grid.dims == (8, 8, 8) and m2.grid.h == 0.25
    X = g.uniform(5000, gen)
    assert torch.allclose(m.field(p, X), m2.field(p2, X), atol=1e-12)


def test_mesh_in_blocks_equals_the_whole_mesh():
    g = Grid((-1, -1, -1), 2 / 12, (12, 12, 12))
    m = GridModel(g, "scalar")
    X = torch.as_tensor(g.vertex_positions(), dtype=DT)
    G = X.norm(dim=1) - 0.7 + 0.05 * torch.sin(7 * X[:, 0])
    V1, F1, _ = FD.extract_mesh(m, G, depth=2)
    V2, F2, _ = FD.extract_mesh(m, G, depth=2, max_subcells=600)      # about 10 cells per block
    assert len(V1) == len(V2) and len(F1) == len(F2)
    assert np.allclose(np.sort(V1, axis=0), np.sort(V2, axis=0))
    assert mesh_check(torch.as_tensor(V2), F2, g)["ok"]


def test_fit_a_soup_save_load_remesh(tmp_path):
    res = PL.fit([DATA / "sphere_soup.obj"], quick(), tmp_path, pr=PL.Progress(**QUIET))
    e = res.report["error"]
    assert e["surface_pieces"] == 1 and e["watertight"]
    assert e["rms_in_cells"] < 0.05
    assert "rms_floor" not in e                                         # soup distances are to the triangles
    fld = FD.load_field(res.files["field"])
    assert torch.allclose(fld.p, res.field.p)
    assert fld.meta["options"]["res"] == 8
    V, F = S.read_obj(res.files["mesh"])
    assert len(F) == len(res.mesh[1])
    V3, F3, _ = PL.mesh_field(fld, depth=3)
    assert len(F3) > 3 * len(F) and mesh_check(torch.as_tensor(V3), F3, fld.grid)["ok"]


def test_hierarchical_levels_and_warp(tmp_path):
    o = quick(res=16, model="warp", hierarchical=True, start_res=8)
    res = PL.fit([DATA / "torus_soup.obj"], o, None, pr=PL.Progress(**QUIET))
    assert res.report["levels"] == [8, 16]
    assert res.field.grid.dims[0] == 16 and res.field.model.kind == "warp"
    e = res.report["error"]
    assert e["surface_pieces"] == 1 and e["rms_in_cells"] < 0.1


def test_two_files_two_pieces():
    res = PL.fit(sorted((DATA / "two_parts").glob("*.obj")), quick(res=16), None, pr=PL.Progress(**QUIET))
    assert res.report["error"]["surface_pieces"] == 2


def test_trim_opens_the_surface_over_a_gap():
    o = quick(res=16, inside="winding", trim=1.0)
    res = PL.fit([DATA / "open_sphere_soup.obj"], o, None, pr=PL.Progress(**QUIET))
    V, F, _ = res.mesh
    assert res.report["mesh"]["trimmed"] > 0
    assert not mesh_check(torch.as_tensor(V), F, res.field.grid)["ok"]   # open where the input is open


def test_point_cloud_with_estimated_normals():
    res = PL.fit([DATA / "torus_cloud.obj"], quick(res=16, normals=True), None, pr=PL.Progress(**QUIET))
    assert res.shape.kind == "points"
    assert res.samples.oriented_fraction > 0.9
    assert res.report["error"]["surface_pieces"] == 1


def test_classification_method_runs():
    res = PL.fit([DATA / "sphere_soup.obj"], quick(method="logistic", class_iters=400, chamfer_after=100, iters=100), None,
                 pr=PL.Progress(**QUIET))
    assert res.report["error"]["surface_pieces"] == 1


def test_es_refuses_fine_grids_without_levels():
    with pytest.raises(ValueError):
        PL.FitOptions(res=64, method="es", hierarchical=False).resolved()
    assert PL.FitOptions(res=64, method="es").resolved().levels() == [16, 32, 64]


def test_command_line_has_every_option():
    from cubefit import fit as CLI
    import argparse
    ap = argparse.ArgumentParser()
    CLI.add_options(ap)
    args = ap.parse_args(["--res", "16", "--model", "warp", "--no-hierarchical", "--anchor-weights", "0.1",
                          "--as", "points", "--trim", "1.5"])
    o = CLI.options_from(args)
    assert (o.res, o.model, o.hierarchical, o.anchor_weights, o.as_kind, o.trim) == (16, "warp", False, [0.1],
                                                                                     "points", 1.5)


def _overlapping_boxes(tmp_path):
    """One OBJ file, two closed boxes that overlap (as the rover's parts): box B pokes
    through box A, so B's walls for |x| < 0.3 and A's wall x = 0.3 for |y|, |z| < 0.3 are
    inside the solid. A soup: random order, a third of the triangles flipped."""
    from cubefit import make_test_data as MT
    T = np.concatenate([MT.box((-1, -0.5, -0.5), (0.3, 0.5, 0.5), 8), MT.box((-0.3, -0.3, -0.3), (1, 0.3, 0.3), 8)])
    path = tmp_path / "boxes.obj"
    V, F = MT.soupify(T, np.random.default_rng(0))
    S.write_obj(path, V, F)
    return path


def test_flood_of_a_soup_sees_overlapping_parts_in_one_file(tmp_path):
    sh = S.load_shape([_overlapping_boxes(tmp_path)])
    grid = PL.make_grid(sh.lo, sh.hi, PL.FitOptions(res=16).resolved())
    cloud = S.surface_points(sh, 60000, 4000).cloud
    io = IN.build_inside(sh, cloud, grid, "auto", log=lambda m: None)
    rays = IN.build_inside(sh, cloud, grid, "rays", log=lambda m: None)
    overlap = torch.tensor([[0.0, 0.0, 0.0], [0.1, 0.2, -0.2]], dtype=DT)
    assert io.method == "flood" and io.closed > 0.99
    assert (io.label(overlap) == -1).all()                                # inside both boxes: inside
    assert (rays.label(overlap) == 1).all()                               # two walls on every ray: "outside"
    hidden = np.array([[-0.3, 0.1, 0.1], [0.0, 0.3, 0.0], [0.3, 0.1, -0.1]])     # B's walls in A, A's wall in B
    shown = np.array([[-1.0, 0.1, 0.1], [0.0, 0.5, 0.0], [0.3, 0.4, 0.0], [1.0, 0.0, 0.1], [0.6, 0.3, 0.0]])
    assert not IN.visible(io, hidden).any()
    assert IN.visible(io, shown).all()


def test_auto_inside_leaves_a_leaking_flood():
    sh = S.load_shape([DATA / "open_sphere_soup.obj"])
    grid = PL.make_grid(sh.lo, sh.hi, PL.FitOptions(res=16).resolved())
    io = IN.build_inside(sh, S.surface_points(sh, 30000, 4000).cloud, grid, "auto", log=lambda m: None)
    assert io.method == "rays"                                            # one file: rays, not winding


def test_fit_of_overlapping_parts_drops_the_walls_inside_without_normals(tmp_path):
    res = PL.fit([_overlapping_boxes(tmp_path)], quick(res=16), None, pr=PL.Progress(**QUIET))
    o, rep = res.field.meta["options"], res.report
    assert o["inside"] == "flood" and o["drop_internal"]
    assert rep["oriented_fraction"] is None                               # no normals were estimated
    assert 0.15 < 1 - rep["points"]["cloud"] / rep["points"]["cloud_before_drop"] < 0.3
    V, F, _ = res.mesh
    c = V[F].mean(1)
    walls = (np.abs(c[:, 0] + 0.3) < 0.08) & (np.abs(c[:, 1]) < 0.2) & (np.abs(c[:, 2]) < 0.2)
    assert walls.sum() == 0                                               # no surface on B's end inside A
    assert rep["error"]["surface_pieces"] == 1


def test_overlapping_files_union_without_internal_walls():
    """The dumbbell: two spheres and a bar that overlap, in three files. The flood test reads
    the overlap as inside, the walls inside it are dropped and the fit has no surface inside
    the spheres."""
    res = PL.fit(sorted((DATA / "dumbbell").glob("*.obj")), quick(res=16), None, pr=PL.Progress(**QUIET))
    assert res.field.meta["options"]["inside"] == "flood"
    assert 0.12 < 1 - len(res.samples.cloud) / res.report["points"]["cloud_before_drop"] < 0.25
    V, F, _ = res.mesh
    c = V[F].mean(1)
    d = np.minimum(np.linalg.norm(c - [-1, 0, 0], axis=1), np.linalg.norm(c - [1, 0, 0], axis=1))
    assert (d < 0.45).sum() == 0
    assert res.report["error"]["surface_pieces"] == 1


def test_a_bubble_away_from_the_input_is_removed():
    sh = S.load_shape([DATA / "sphere_soup.obj"])
    o = PL.FitOptions(res=16).resolved()
    grid = PL.make_grid(sh.lo, sh.hi, o)
    samples = S.surface_points(sh, 30000, 8000)
    io = IN.build_inside(sh, samples.cloud, grid, "rays", log=lambda m: None)
    target = PL.make_target(o, samples, io, grid, "sphere", sh)
    m = GridModel(grid, "scalar")
    X = torch.as_tensor(grid.vertex_positions(), dtype=DT)
    G = (X.norm(dim=1) - 1) / grid.h
    corner = (X - torch.tensor([1.25, 1.25, 1.25], dtype=DT)).norm(dim=1).argmin()   # a vertex 1+ cells outside
    G[corner] = -0.5                                                                  # a small bubble there
    from grid import grid_optimize as GO
    assert GO.quick_check(m, G, target, 2)[1] == 2
    G2 = PL.remove_pieces(m, G, target, 2, 1.0, 0.0, PL.Progress(**QUIET))
    assert GO.quick_check(m, G2, target, 2)[1] == 1
    G3 = PL.remove_pieces(m, G, target, 2, 0.0, 1.0, PL.Progress(**QUIET))      # also a speck: under a cell
    assert GO.quick_check(m, G3, target, 2)[1] == 1


def test_the_keep_rule_counts_only_pieces_off_the_input():
    """keep_pieces off-input: the sphere on the input counts 0, a bubble 1+ cells off it counts 1;
    with "all" (the default) every piece counts, as in code/grid."""
    from dataclasses import replace
    from grid import grid_optimize as GO
    sh = S.load_shape([DATA / "sphere_soup.obj"])
    o = PL.FitOptions(res=16, keep_pieces="off-input").resolved()
    grid = PL.make_grid(sh.lo, sh.hi, o)
    samples = S.surface_points(sh, 30000, 8000)
    io = IN.build_inside(sh, samples.cloud, grid, "rays", log=lambda m: None)
    target = PL.make_target(o, samples, io, grid, "sphere", sh)
    m = GridModel(grid, "scalar")
    X = torch.as_tensor(grid.vertex_positions(), dtype=DT)
    G = (X.norm(dim=1) - 1) / grid.h
    assert PL._check(GO, m, G, target, o)[1:] == (0, 1)
    G[(X - torch.tensor([1.25, 1.25, 1.25], dtype=DT)).norm(dim=1).argmin()] = -0.5
    assert PL._check(GO, m, G, target, o)[1:] == (1, 2)
    assert PL._check(GO, m, G, target, replace(o, keep_pieces="all"))[1:] == (2, 2)


def test_viewer_fit_runs_while_the_window_draws(tmp_path):
    """Fit from the viewer, with Polyscope's loop running (mock backend: no window). In a
    thread the fit barely moved, since the loop holds the GIL; in its own process it runs
    at full speed and its result opens when it is saved."""
    import time
    import polyscope as ps
    from cubefit import viewer as VW
    if not ps.is_initialized():
        ps.init("openGL_mock")
    app = VW.App([DATA / "sphere_soup.obj"])
    app.opts.res = 8
    app.out = str(tmp_path)
    ps.set_user_callback(app.ui)
    app.start_fit()
    t0 = time.time()
    while (app.running() or app.queue is not None) and time.time() - t0 < 240:
        ps.show(forFrames=30)
    assert app.error == ""
    assert app.fld is not None and ps.has_surface_mesh("fit")
    assert time.time() - t0 < 120
    assert list(tmp_path.glob("*.field.npz"))


def test_viewer_widgets_have_unique_ids(tmp_path):
    """No two widgets of the panel share an ImGui ID (the same label in the same ID scope).
    The Fit button and the Fit section header once did: ImGui showed a programmer error."""
    import collections
    import polyscope as ps
    import polyscope.imgui as psim
    from cubefit import viewer as VW
    if not ps.is_initialized():
        ps.init("openGL_mock")
    res = PL.fit([DATA / "sphere_soup.obj"], quick(res=8), tmp_path, pr=PL.Progress(**QUIET))
    app = VW.App()
    app.open_field(res.files["field"])
    app.cube_on = True
    stack, seen, saved = [], collections.Counter(), {}

    def record(name, opens_scope=False):
        real = saved[name] = getattr(psim, name)

        def f(label, *a, **k):
            if name == "TreeNode":
                psim.SetNextItemOpen(True)              # look inside "All options" too
            seen[(tuple(stack), label)] += 1
            r = real(label, *a, **k)
            if opens_scope and r is True:
                stack.append(label)
            return r
        setattr(psim, name, f)
    for n in ("Button", "Checkbox", "Combo", "InputText", "InputInt", "InputDouble", "SliderInt", "CollapsingHeader"):
        record(n)
    record("TreeNode", opens_scope=True)
    for n in ("PushID", "PopID", "TreePop"):
        saved[n] = getattr(psim, n)
    psim.PushID = lambda s: (stack.append(s), saved["PushID"](s))[1]
    psim.PopID = lambda: (stack.pop(), saved["PopID"]())[1]
    psim.TreePop = lambda: (stack.pop(), saved["TreePop"]())[1]
    try:
        ps.set_user_callback(app.ui)
        ps.show(forFrames=1)
    finally:
        for n, f in saved.items():
            setattr(psim, n, f)
        ps.clear_user_callback()
    assert len(seen) > 60                               # the whole panel was drawn
    assert [k for k, c in seen.items() if c > 1] == []
