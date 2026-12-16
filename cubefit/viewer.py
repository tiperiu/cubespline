#!/usr/bin/env python3
"""
viewer.py -- look at inputs and fitted grids, and run fits (Polyscope).

    python cubefit/viewer.py                                        # pick inputs and results in the window
    python cubefit/viewer.py cubefit/data/bunny_soup.obj            # open an input
    python cubefit/viewer.py cubefit/data/two_parts/*.obj           # several files, one shape
    python cubefit/viewer.py --field cubefit/results/X.field.npz    # open a saved fit (and its input)
    python cubefit/viewer.py --field X.field.npz --screenshot out.png   # render one picture and quit

The panel:
  Input     a test file, a folder of them (one shape), or any paths; read as a soup or points
  Fit       every option of pipeline.FitOptions (the main ones at the top, the rest under
            "All options"); Fit runs in the background (the window stays live, Cancel stops
            it between stages) and writes the field, mesh and report to the output folder
  Results   saved fits (*.field.npz): open one, mesh it again at another depth, trim it
  Show      the input; the fitted surface; the WHOLE GRID: the domain, the cells the
            surface crosses, every vertex with its value (colour, sign) and, for warp, its
            displacement h D; the value field over the grid as a volume (with its own
            isosurface and slice planes from Polyscope's View menu)
  Cube      one cube (i, j, k): its edges, its 8 corner values (and D), and the piece of
            the surface inside it
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse  # noqa: E402
import glob  # noqa: E402
import threading  # noqa: E402
import traceback  # noqa: E402
import typing  # noqa: E402
from dataclasses import fields  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402,F401  (before polyscope / pymeshlab)
import polyscope as ps  # noqa: E402
import polyscope.imgui as psim  # noqa: E402

from cubefit import DATA, PROJECT, RESULTS  # noqa: E402
from cubefit import field as FD  # noqa: E402
from cubefit import pipeline as PL  # noqa: E402
from cubefit import shapes as S  # noqa: E402
from grid.grid_marching import candidate_cells  # noqa: E402

INPUT_COLOR = (0.95, 0.55, 0.2)
FIT_COLOR = (0.35, 0.6, 0.9)
CELL_COLOR = (0.35, 0.35, 0.35)
CUBE_COLOR = (0.9, 0.15, 0.15)
MAIN = ("res", "model", "method", "normals", "hierarchical", "inside", "mesh_depth", "trim")
CHOICES = {"res": [str(r) for r in PL.RESOLUTIONS], "model": ["scalar", "warp"], "method": list(PL.METHODS),
           "inside": ["auto", "rays", "flood", "winding"], "as_kind": ["auto", "soup", "points"],
           "normal_labels": ["inside", "tangent"], "winding_orientation": ["estimated", "file"],
           "hierarchical": ["auto (on from 64)", "on", "off"]}


def rel(p) -> str:
    try:
        return str(Path(p).resolve().relative_to(PROJECT))
    except ValueError:
        return str(p)


def input_choices() -> list:
    """Test inputs: every OBJ in cubefit/data, and every folder of OBJs there as one shape."""
    out = []
    for p in sorted(DATA.rglob("*.obj")):
        out.append(rel(p))
    for d in sorted({p.parent for p in DATA.rglob("*.obj")} - {DATA}):
        out.append(rel(d) + "/*.obj")
    return out


def result_choices(folder) -> list:
    return sorted(rel(p) for p in Path(folder).glob("*.field.npz"))


def expand(text: str) -> list:
    out = []
    for tok in text.split():
        p = tok if Path(tok).is_absolute() else str(PROJECT / tok)
        out.extend(sorted(glob.glob(p)) or [p])
    return out


class App:
    def __init__(self, inputs=None, field_path=None):
        self.inputs = input_choices()
        self.input_idx = 0
        self.paths = " ".join(rel(p) for p in inputs) if inputs else (self.inputs[0] if self.inputs else "")
        self.out = rel(RESULTS)
        self.results = result_choices(RESULTS)
        self.result_idx = 0
        self.opts = PL.FitOptions()
        self.hier = 0
        self.shape, self.fld, self.mesh = None, None, None
        self.worker, self.pr, self.pending, self.error = None, None, None, ""
        self.status = ""
        self.depth, self.trim = 2, 0.0
        self.show_corners, self.corner_all, self.show_cells, self.show_volume = True, False, False, False
        self.cube_on, self.cube = False, [0, 0, 0]
        self.plane = None
        if inputs:
            self.load_input()
        if field_path:
            self.open_field(field_path)

    # ------------------------------------------------------------------ actions
    def load_input(self):
        try:
            self.shape = S.load_shape(expand(self.paths), self.opts.as_kind)
            self.status = self.shape.describe()
            self.error = ""
            self.draw_input()
        except Exception as e:  # noqa: BLE001
            self.error = f"input: {e}"

    def start_fit(self):
        if self.worker and self.worker.is_alive():
            return
        o = PL.FitOptions(**{f.name: getattr(self.opts, f.name) for f in fields(PL.FitOptions)})
        o.hierarchical = [None, True, False][self.hier]
        paths = expand(self.paths)
        self.pr = PL.Progress(echo=True)
        self.error, self.pending = "", None

        def run():
            try:
                self.pending = PL.fit(paths, o, PROJECT / self.out, pr=self.pr)
            except PL.Cancelled:
                self.error = "cancelled"
            except Exception as e:  # noqa: BLE001
                traceback.print_exc()
                self.error = f"fit: {e}"
        self.worker = threading.Thread(target=run, daemon=True)
        self.worker.start()

    def open_field(self, path):
        try:
            fld = FD.load_field(path)
        except Exception as e:  # noqa: BLE001
            self.error = f"open: {e}"
            return
        self.fld = fld
        o = fld.meta.get("options", {})
        self.depth = int(o.get("mesh_depth") or 2)
        mesh_path = Path(str(path).replace(".field.npz", ".obj"))
        if mesh_path.exists():
            V, F = S.read_obj(mesh_path)
            self.mesh = (V, F)
        else:
            V, F, _ = PL.mesh_field(fld, self.depth)
            self.mesh = (V, F)
        try:
            self.shape = S.load_shape(fld.meta["sources"], fld.meta.get("input_kind", "auto"))
            self.paths = " ".join(rel(p) for p in fld.meta["sources"])
            self.draw_input()
        except Exception as e:  # noqa: BLE001
            self.error = f"input of the fit not found: {e}"
        self.status = self.describe_fit()
        self.draw_fit()

    def remesh(self):
        if self.fld is None:
            return
        near = None
        if self.trim and self.shape is not None:
            near = S.surface_points(self.shape, 200000, 1).cloud
        V, F, _ = PL.mesh_field(self.fld, self.depth, self.trim, near)
        self.mesh = (V, F)
        self.draw_fit()

    def describe_fit(self) -> str:
        if self.fld is None:
            return ""
        m = self.fld.meta
        o, r = m.get("options", {}), m.get("report", {})
        e = r.get("error", {})
        g = self.fld.grid
        txt = (f"{m.get('name')}: {o.get('model')} {'x'.join(map(str, g.dims))}, {o.get('method')}"
               f"{' + normals' if o.get('normals') else ''}{' (hierarchical)' if o.get('hierarchical') else ''}")
        if e and not e.get("empty"):
            txt += (f"\nRMS {e['rms']:.3e} ({e['rms_in_cells']:.3f} cells), {e['surface_pieces']} pieces, "
                    f"watertight {e['watertight']}, {r.get('seconds', 0):.0f} s")
            if "rms_target_to_fit_cells" in e:
                txt += (f"\ninput -> fit {e['rms_target_to_fit_cells']:.3f} cells, "
                        f"fit -> input {e['rms_fit_to_target_cells']:.3f} cells")
        return txt

    # ------------------------------------------------------------------ drawing
    def draw_input(self):
        for n in ("input", "input points"):
            if ps.has_surface_mesh(n):
                ps.remove_surface_mesh(n)
            if ps.has_point_cloud(n):
                ps.remove_point_cloud(n)
        sh = self.shape
        if sh is None:
            return
        if sh.kind == "soup":
            m = ps.register_surface_mesh("input", sh.V, sh.F, color=INPUT_COLOR, transparency=0.6)
            m.set_back_face_policy("identical")
            m.add_scalar_quantity("file", sh.part.astype(float), defined_on="faces", cmap="turbo")
        else:
            pc = ps.register_point_cloud("input points", sh.V, color=INPUT_COLOR)
            pc.set_radius(0.003, relative=True)
        ps.reset_camera_to_home_view()

    def draw_fit(self):
        for n in ("fit", "cube surface"):
            if ps.has_surface_mesh(n):
                ps.remove_surface_mesh(n)
        for n in ("domain", "cells", "cube"):
            if ps.has_curve_network(n):
                ps.remove_curve_network(n)
        if ps.has_point_cloud("corners"):
            ps.remove_point_cloud("corners")
        if ps.has_volume_grid("values"):
            ps.remove_volume_grid("values")
        if self.fld is None:
            return
        for n in ("input", "input points"):                 # the fit in front; the input stays in the list
            if ps.has_surface_mesh(n):
                ps.get_surface_mesh(n).set_enabled(False)
            if ps.has_point_cloud(n):
                ps.get_point_cloud(n).set_enabled(False)
        V, F = self.mesh
        if len(F):
            m = ps.register_surface_mesh("fit", V, F, color=FIT_COLOR, smooth_shade=True)
            m.set_back_face_policy("custom")
            m.set_back_face_color((0.85, 0.2, 0.2))
        g = self.fld.grid
        lo, hi = g.lo_np, g.hi_np
        C = np.array([[(hi if (i >> a) & 1 else lo)[a] for a in range(3)] for i in range(8)])
        E = np.array([[i, i | (1 << a)] for i in range(8) for a in range(3) if not (i >> a) & 1])
        ps.register_curve_network("domain", C, E, color=CELL_COLOR).set_radius(0.002, relative=True)
        self.draw_grid()
        self.draw_cube()

    def draw_grid(self):
        """The vertices (values, signs, displacements), the crossed cells, the value volume."""
        fld = self.fld
        g = fld.grid
        Gv = fld.values()
        cells = candidate_cells(fld.model, fld.p)
        if ps.has_point_cloud("corners"):
            ps.remove_point_cloud("corners")
        if self.show_corners:
            if self.corner_all:
                ijk = np.argwhere(np.ones(Gv.shape, bool))
            else:
                ijk = np.unique((cells[:, None, :] + np.argwhere(np.ones((2, 2, 2), bool))[None]).reshape(-1, 3), axis=0)
            P = g.lo_np + g.h * ijk
            vals = Gv[ijk[:, 0], ijk[:, 1], ijk[:, 2]]
            pc = ps.register_point_cloud("corners", P)
            extent = float((g.hi_np - g.lo_np).max())
            pc.set_radius(min(0.006, 0.12 * g.h / extent), relative=True)      # a fraction of a cell
            vmax = float(np.abs(vals).max()) or 1.0
            pc.add_scalar_quantity("value G", vals, cmap="coolwarm", vminmax=(-vmax, vmax), enabled=True)
            pc.add_scalar_quantity("sign (blue inside)", np.sign(vals), cmap="coolwarm", vminmax=(-1, 1))
            D = fld.displacements()
            if D is not None:
                pc.add_vector_quantity("displacement h D", g.h * D[ijk[:, 0], ijk[:, 1], ijk[:, 2]],
                                       vectortype="ambient", enabled=True)
        if ps.has_curve_network("cells"):
            ps.remove_curve_network("cells")
        if self.show_cells and len(cells):
            corners = np.argwhere(np.ones((2, 2, 2), bool))
            E = np.array([[i, j] for i in range(8) for j in range(8) if j > i and np.abs(corners[i] - corners[j]).sum() == 1])
            vid = cells[:, None, :] + corners[None]                     # (m, 8, 3)
            nx, ny, nz = g.vdims
            lin = (vid[..., 0] * ny + vid[..., 1]) * nz + vid[..., 2]
            ed = np.sort(np.stack([lin[:, E[:, 0]], lin[:, E[:, 1]]], -1).reshape(-1, 2), 1)
            ed = np.unique(ed, axis=0)
            used, inv = np.unique(ed, return_inverse=True)
            ijk = np.stack(np.unravel_index(used, (nx, ny, nz)), -1)
            ps.register_curve_network("cells", g.lo_np + g.h * ijk, inv.reshape(-1, 2), color=CELL_COLOR) \
                .set_radius(0.0008, relative=True)
        if ps.has_volume_grid("values"):
            ps.remove_volume_grid("values")
        if self.plane is not None:
            self.plane.remove()
            self.plane = None
        if self.show_volume:
            # the values over the whole grid, cut open by a slice plane (drag it; it cuts
            # only this volume), with Polyscope's own isosurface of the trilinear field
            vg = ps.register_volume_grid("values", Gv.shape, g.lo_np, g.hi_np, edge_width=0.5)
            vmax = float(np.abs(Gv).max()) or 1.0
            vg.add_scalar_quantity("value G", Gv, defined_on="nodes", cmap="coolwarm", vminmax=(-vmax, vmax),
                                   enabled=True, enable_isosurface_viz=self.fld.model.kind == "scalar",
                                   isosurface_level=0.0, isosurface_color=FIT_COLOR,
                                   slice_planes_affect_isosurface=False)
            self.plane = ps.add_scene_slice_plane()
            try:                                              # keep the half away from the camera
                normal = tuple(float(x) for x in ps.get_view_camera_parameters().get_look_dir())
            except Exception:  # noqa: BLE001
                normal = (0.0, 0.0, -1.0)
            self.plane.set_pose((g.lo_np + g.hi_np) / 2, normal)
            self.plane.set_draw_plane(False)
            for getter, names in ((ps.get_surface_mesh, ("input", "fit", "cube surface")),
                                  (ps.get_point_cloud, ("input points", "corners")),
                                  (ps.get_curve_network, ("domain", "cells", "cube"))):
                for n in names:
                    try:
                        getter(n).set_ignore_slice_plane(self.plane.get_name(), True)
                    except Exception:  # noqa: BLE001  (not registered)
                        pass
            if ps.has_surface_mesh("fit"):
                ps.get_surface_mesh("fit").set_enabled(False)      # the volume's isosurface shows it

    def draw_cube(self):
        for n in ("cube",):
            if ps.has_curve_network(n):
                ps.remove_curve_network(n)
        if ps.has_surface_mesh("cube surface"):
            ps.remove_surface_mesh("cube surface")
        if not self.cube_on or self.fld is None:
            return
        g = self.fld.grid
        c = np.clip(np.array(self.cube), 0, np.array(g.dims) - 1)
        order = np.array([[(n >> a) & 1 for a in range(3)] for n in range(8)])     # n = i + 2j + 4k
        P = g.lo_np + g.h * (c + order)
        E = np.array([[i, i | (1 << a)] for i in range(8) for a in range(3) if not (i >> a) & 1])
        ps.register_curve_network("cube", P, E, color=CUBE_COLOR).set_radius(0.003, relative=True)
        V, F = self.mesh
        if len(F):
            cen = V[F].mean(1)
            inside = np.all((cen >= P[0] - 1e-12) & (cen <= P[7] + 1e-12), axis=1)
            if inside.any():
                ps.register_surface_mesh("cube surface", V, F[inside], color=CUBE_COLOR, smooth_shade=True)

    # ------------------------------------------------------------------ the panel
    def option_widget(self, name):
        o = self.opts
        hint = str(typing.get_type_hints(PL.FitOptions)[name])
        val = getattr(o, name)
        label = name.replace("_", " ")
        if name == "hierarchical":
            _, self.hier = psim.Combo(label, self.hier, CHOICES[name])
            return
        if name in CHOICES:
            items = CHOICES[name]
            cur = items.index(str(val)) if str(val) in items else 0
            ch, cur = psim.Combo(label, cur, items)
            if ch:
                setattr(o, name, int(items[cur]) if name == "res" else items[cur])
            return
        if "bool" in hint:
            state = bool(val) if val is not None else False
            _, state = psim.Checkbox(label, state)
            setattr(o, name, state if (val is not None or state) else None)
            return
        if name == "anchor_weights":
            txt = " ".join(f"{a:g}" for a in val)
            ch, txt = psim.InputText(label, txt)
            if ch:
                try:
                    o.anchor_weights = tuple(float(t) for t in txt.split())
                except ValueError:
                    pass
            return
        optional = "None" in hint
        if "int" in hint and "float" not in hint:
            v = -1 if val is None else int(val)
            ch, v = psim.InputInt(label + (" (-1 auto)" if optional else ""), v)
            if ch:
                setattr(o, name, None if (optional and v < 0) else v)
        elif "float" in hint:
            v = -1.0 if val is None else float(val)
            ch, v = psim.InputDouble(label + (" (-1 auto)" if optional else ""), v, format="%.6g")
            if ch:
                setattr(o, name, None if (optional and v < 0) else v)
        else:
            _, v = psim.InputText(label, str(val))
            setattr(o, name, v)

    def ui(self):
        if self.pending is not None:                          # a fit finished in the background
            res, self.pending = self.pending, None
            self.fld, self.mesh = res.field, (res.mesh[0], res.mesh[1])
            self.shape = res.shape
            self.draw_input()
            self.status = self.describe_fit()
            self.results = result_choices(PROJECT / self.out)
            self.draw_fit()
        psim.PushItemWidth(170)
        if psim.CollapsingHeader("Input", psim.ImGuiTreeNodeFlags_DefaultOpen):
            if self.inputs:
                ch, self.input_idx = psim.Combo("test data", self.input_idx, self.inputs)
                if ch:
                    self.paths = self.inputs[self.input_idx]
            _, self.paths = psim.InputText("paths", self.paths)
            self.option_widget("as_kind")
            if psim.Button("Load"):
                self.load_input()
        if psim.CollapsingHeader("Fit", psim.ImGuiTreeNodeFlags_DefaultOpen):
            for name in MAIN:
                self.option_widget(name)
            if psim.TreeNode("All options"):
                for f in fields(PL.FitOptions):
                    if f.name not in MAIN and f.name != "as_kind":
                        self.option_widget(f.name)
                psim.TreePop()
            _, self.out = psim.InputText("output folder", self.out)
            running = self.worker is not None and self.worker.is_alive()
            if not running and psim.Button("Fit"):
                self.start_fit()
            if running:
                if psim.Button("Cancel"):
                    self.pr.cancelled = True
                psim.SameLine()
                psim.TextUnformatted(f"running: {self.pr.stage}")
            if self.pr is not None:
                psim.TextUnformatted("\n".join(ln for ln in self.pr.lines[-8:] if not ln.startswith("  iter")))
        if psim.CollapsingHeader("Results", psim.ImGuiTreeNodeFlags_DefaultOpen):
            if psim.Button("Refresh"):
                self.results = result_choices(PROJECT / self.out)
            if self.results:
                psim.SameLine()
                _, self.result_idx = psim.Combo("saved", min(self.result_idx, len(self.results) - 1), self.results)
                if psim.Button("Open"):
                    self.open_field(PROJECT / self.results[self.result_idx])
            if self.fld is not None:
                _, self.depth = psim.SliderInt("mesh depth", self.depth, 0, 4)
                _, self.trim = psim.InputDouble("trim (cells, 0 off)", self.trim, format="%.3g")
                if psim.Button("Mesh again"):
                    self.remesh()
        if self.fld is not None and psim.CollapsingHeader("Show the grid", psim.ImGuiTreeNodeFlags_DefaultOpen):
            c1, self.show_corners = psim.Checkbox("vertices (value, sign, D)", self.show_corners)
            psim.SameLine()
            c2, self.corner_all = psim.Checkbox("all, not only the crossed cells'", self.corner_all)
            c3, self.show_cells = psim.Checkbox("cells the surface crosses", self.show_cells)
            c4, self.show_volume = psim.Checkbox("value field as a volume", self.show_volume)
            if c1 or c2 or c3 or c4:
                self.draw_grid()
            c5, self.cube_on = psim.Checkbox("one cube", self.cube_on)
            if self.cube_on:
                g = self.fld.grid
                c6 = False
                for a, axis in enumerate("ijk"):
                    ch, self.cube[a] = psim.SliderInt(axis, self.cube[a], 0, g.dims[a] - 1)
                    c6 |= ch
                if c5 or c6:
                    self.draw_cube()
                self.cube_table()
            elif c5:
                self.draw_cube()
        if self.status:
            psim.Separator()
            psim.TextUnformatted(self.status)
        if self.error:
            psim.TextColored((1, 0.3, 0.3, 1), self.error)
        psim.PopItemWidth()

    def cube_table(self):
        g = self.fld.grid
        Gv = self.fld.values()
        D = self.fld.displacements()
        c = np.clip(np.array(self.cube), 0, np.array(g.dims) - 1)
        lines = ["corner n = i + 2j + 4k:  value" + ("   D (cells)" if D is not None else "")]
        for n in range(8):
            o = np.array([n & 1, (n >> 1) & 1, (n >> 2) & 1])
            v = c + o
            s = f"  {n}  ({o[0]}{o[1]}{o[2]})  {Gv[tuple(v)]:+.5f}"
            if D is not None:
                s += "   " + " ".join(f"{x:+.3f}" for x in D[tuple(v)])
            lines.append(s)
        psim.TextUnformatted("\n".join(lines))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("inputs", nargs="*", help="OBJ files (one shape)")
    ap.add_argument("--field", help="a saved fit (.field.npz)")
    ap.add_argument("--screenshot", help="render one picture to this file and quit")
    ap.add_argument("--show", default="", help="with --screenshot: comma list of cells,volume,all,cube,input")
    ap.add_argument("--up", default="y", choices=["x", "y", "z"], help="the up direction of the models")
    args = ap.parse_args(argv)
    ps.set_program_name("cubefit")
    ps.set_up_dir(f"{args.up}_up")
    ps.init()
    ps.set_ground_plane_mode("shadow_only")
    app = App(args.inputs, args.field)
    if args.screenshot:
        flags = set(args.show.split(","))
        app.show_cells, app.show_volume, app.corner_all = "cells" in flags, "volume" in flags, "all" in flags
        if "cube" in flags and app.fld is not None:
            app.cube_on = True
            app.cube = [d // 2 for d in app.fld.grid.dims]
        if app.fld is not None:
            app.draw_fit()
            if "input" in flags:
                for n in ("input", "input points"):
                    if ps.has_surface_mesh(n):
                        ps.get_surface_mesh(n).set_enabled(True)
                    if ps.has_point_cloud(n):
                        ps.get_point_cloud(n).set_enabled(True)
        ps.set_user_callback(app.ui)
        ps.show(forFrames=3)
        ps.screenshot(args.screenshot, transparent_bg=False)
        print(f"wrote {args.screenshot}")
        return
    ps.set_user_callback(app.ui)
    ps.show()


if __name__ == "__main__":
    main()
