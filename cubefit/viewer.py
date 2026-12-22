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
            "All options"); Fit runs in a separate process (the window stays live; Cancel
            stops it at once) and writes the field, mesh and report to the output folder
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
import os  # noqa: E402
import multiprocessing as mp  # noqa: E402
import queue as queue_mod  # noqa: E402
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
MAIN = ("res", "model", "method", "normals", "hierarchical", "inside", "drop_internal", "mesh_depth", "trim")
CHOICES = {"res": [str(r) for r in PL.RESOLUTIONS], "model": ["scalar", "warp"], "method": list(PL.METHODS),
           "inside": ["auto", "rays", "flood", "winding"], "as_kind": ["auto", "soup", "points"],
           "normal_labels": ["inside", "tangent"], "winding_orientation": ["estimated", "file"],
           "count_pieces": list(PL.COUNT_PIECES)}
# options that are on, off or decided by the fit (None): a choice of three, not a checkbox, which
# cannot show "auto" (an unchecked box read as "off" while the fit turned the option on)
AUTO = {"hierarchical": ["auto (on from 64)", "on", "off"],
        "drop_internal": ["auto (on for soups)", "on: drop walls", "off: keep walls"]}
AUTO_VALUES = [None, True, False]


# The folders the viewer works in. Run directly: the project (inputs from cubefit/data,
# fits to cubefit/results). With --folder DIR (what the cubeview launcher passes, the folder
# it is called from): inputs from DIR, fits to DIR/cubefit_results, paths shown relative to DIR.
BASE, DATA_DIR, RESULTS_DIR = PROJECT, DATA, RESULTS
RESULTS_NAME = "cubefit_results"
MAX_DEPTH, MAX_INPUTS = 2, 300                 # how deep and how many OBJ files the input list looks for


def set_folder(folder):
    global BASE, DATA_DIR, RESULTS_DIR
    BASE = DATA_DIR = Path(folder).resolve()
    RESULTS_DIR = BASE / RESULTS_NAME


def rel(p) -> str:
    try:
        return str(Path(p).resolve().relative_to(BASE))
    except ValueError:
        return str(p)


def find_objs(folder: Path) -> list:
    """The OBJ files in the folder and its subfolders (MAX_DEPTH levels, MAX_INPUTS at most),
    without hidden folders, the results folders and fitted meshes (an OBJ next to its .field.npz)."""
    found = []
    for root, dirs, files in os.walk(folder):
        r = Path(root)
        depth = len(r.relative_to(folder).parts)
        dirs[:] = sorted(d for d in dirs if not d.startswith(".") and d not in (RESULTS_NAME, "results")
                         and depth < MAX_DEPTH)
        for f in sorted(files):
            if f.lower().endswith(".obj") and not (r / (f[:-4] + ".field.npz")).exists():
                found.append(r / f)
        if len(found) >= MAX_INPUTS:
            break
    return found[:MAX_INPUTS]


def input_choices() -> list:
    """Inputs: every OBJ in the data folder, and every subfolder of OBJs as one shape."""
    objs = find_objs(DATA_DIR)
    out = [rel(p) for p in objs]
    for d in sorted({p.parent for p in objs} - {DATA_DIR}):
        out.append(rel(d) + "/*.obj")
    return out


def result_choices(folder) -> list:
    return sorted(rel(p) for p in Path(folder).glob("*.field.npz"))


def expand(text: str) -> list:
    out = []
    for tok in text.split():
        p = tok if Path(tok).is_absolute() else str(BASE / tok)
        out.extend(sorted(glob.glob(p)) or [p])
    return out


class QueueProgress(PL.Progress):
    """The progress of a fit in its own process: every line also goes to the viewer."""

    def __init__(self, queue):
        super().__init__(echo=True)
        self.queue = queue

    def log(self, msg: str):
        super().log(msg)
        self.queue.put(("line", msg))

    def at(self, stage: str):
        self.queue.put(("stage", stage))
        super().at(stage)


def fit_process(paths, opts, out_dir, queue):
    """Run one fit in a separate process. In a thread of the viewer it barely moved:
    Polyscope's window loop holds Python's lock (the GIL) and lets go of it about once
    per frame, so a fit that takes 30 s alone had not left stage 1 after 5 minutes."""
    try:
        res = PL.fit(paths, opts, out_dir, pr=QueueProgress(queue))
        queue.put(("done", res.files["field"]))
    except Exception:  # noqa: BLE001
        queue.put(("error", traceback.format_exc()))


class App:
    def __init__(self, inputs=None, field_path=None):
        self.inputs = input_choices()
        self.input_idx = 0
        self.paths = " ".join(rel(p) for p in inputs) if inputs else (self.inputs[0] if self.inputs else "")
        self.out = rel(RESULTS_DIR)
        self.results = result_choices(RESULTS_DIR)
        self.result_idx = 0
        self.opts = PL.FitOptions()
        self.shape, self.fld, self.mesh = None, None, None
        self.proc, self.queue, self.pr, self.error = None, None, None, ""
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

    def running(self) -> bool:
        return self.proc is not None and self.proc.is_alive()

    def start_fit(self):
        if self.running():
            return
        o = PL.FitOptions(**{f.name: getattr(self.opts, f.name) for f in fields(PL.FitOptions)})
        paths = expand(self.paths)
        if not paths:
            self.error = "fit: no input files (choose test data or type paths, then Fit)"
            return
        self.pr = PL.Progress(echo=False)               # the lines, as the fit's process sends them
        self.error = ""
        ctx = mp.get_context("spawn")
        self.queue = ctx.Queue()
        self.proc = ctx.Process(target=fit_process, args=(paths, o, str(BASE / self.out), self.queue), daemon=True)
        self.proc.start()
        self.pr.log(f"fit started (process {self.proc.pid}); the terminal shows every line")

    def cancel_fit(self):
        if self.running():
            self.proc.terminate()
            self.proc.join(2)
        self.proc, self.queue = None, None
        self.error = "cancelled"

    def poll_fit(self):
        """Take what the fit's process sent since the last frame; open its result when done."""
        if self.queue is None:
            return
        done = None
        while True:
            try:
                kind, value = self.queue.get_nowait()
            except (queue_mod.Empty, OSError, ValueError):
                break
            if kind == "line":
                self.pr.lines.append(value)
            elif kind == "stage":
                self.pr.stage = value
            elif kind == "done":
                done = value
            elif kind == "error":
                print(value, flush=True)
                self.error = "fit: " + value.strip().splitlines()[-1]
                self.proc, self.queue = None, None
                return
        if done is not None:
            self.proc.join(5)
            self.proc, self.queue = None, None
            self.results = result_choices(BASE / self.out)
            self.open_field(done)
        elif self.proc is not None and not self.proc.is_alive():
            self.error = f"fit: the process stopped (exit code {self.proc.exitcode})"
            self.proc, self.queue = None, None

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
        if name in AUTO or ("bool" in hint and "None" in hint):
            items = AUTO.get(name, ["auto", "on", "off"])
            cur = next(i for i, a in enumerate(AUTO_VALUES) if a is val)
            ch, cur = psim.Combo(label, cur, items)
            if ch:
                setattr(o, name, AUTO_VALUES[cur])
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
        self.poll_fit()                                       # a fit running in its own process
        psim.PushItemWidth(170)
        sections = (("Input", self.ui_input), ("Fit", self.ui_fit), ("Results", self.ui_results),
                    ("Show the grid", self.ui_grid))
        for title, draw in sections:
            if title == "Show the grid" and self.fld is None:
                continue
            if psim.CollapsingHeader(title, psim.ImGuiTreeNodeFlags_DefaultOpen):
                psim.PushID(title)        # each section its own ID scope: the Fit button and the Fit header
                draw()                    # had the same ID, which ImGui reports as a programmer error
                psim.PopID()
        if self.status:
            psim.Separator()
            psim.TextUnformatted(self.status)
        if self.error:
            psim.TextColored((1, 0.3, 0.3, 1), self.error)
        psim.PopItemWidth()

    def ui_input(self):
        psim.TextUnformatted(f"folder: {BASE}")
        if self.inputs:
            ch, self.input_idx = psim.Combo("OBJ files", self.input_idx, self.inputs)
            if ch:
                self.paths = self.inputs[self.input_idx]
        _, self.paths = psim.InputText("paths", self.paths)
        self.option_widget("as_kind")
        if psim.Button("Load"):
            self.load_input()

    def ui_fit(self):
        for name in MAIN:
            self.option_widget(name)
        if psim.TreeNode("All options"):
            for f in fields(PL.FitOptions):
                if f.name not in MAIN and f.name != "as_kind":
                    self.option_widget(f.name)
            psim.TreePop()
        _, self.out = psim.InputText("output folder", self.out)
        running = self.running()
        if not running and psim.Button("Fit"):
            self.start_fit()
        if running:
            if psim.Button("Cancel"):
                self.cancel_fit()
            psim.SameLine()
            psim.TextUnformatted(f"running: {self.pr.stage}")
        if self.pr is not None:
            psim.TextUnformatted("\n".join(ln for ln in self.pr.lines[-8:] if not ln.startswith("  iter")))

    def ui_results(self):
        if psim.Button("Refresh"):
            self.results = result_choices(BASE / self.out)
        if self.results:
            psim.SameLine()
            _, self.result_idx = psim.Combo("saved", min(self.result_idx, len(self.results) - 1), self.results)
            if psim.Button("Open"):
                self.open_field(BASE / self.results[self.result_idx])
        if self.fld is not None:
            _, self.depth = psim.SliderInt("mesh depth", self.depth, 0, 4)
            _, self.trim = psim.InputDouble("trim (cells, 0 off)", self.trim, format="%.3g")
            if psim.Button("Mesh again"):
                self.remesh()

    def ui_grid(self):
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
    ap.add_argument("--folder", help="work in this folder: its OBJ files are the inputs, fits go to "
                                     f"FOLDER/{RESULTS_NAME} (default: the project's cubefit/data and cubefit/results)")
    ap.add_argument("--screenshot", help="render one picture to this file and quit")
    ap.add_argument("--show", default="", help="with --screenshot: comma list of cells,volume,all,cube,input")
    ap.add_argument("--up", default="y", choices=["x", "y", "z"], help="the up direction of the models")
    args = ap.parse_args(argv)
    if args.folder:
        set_folder(args.folder)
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
