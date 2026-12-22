#!/usr/bin/env python3
"""
fit.py -- fit a cubespline grid to OBJ files from the command line (README.md here).

    python cubefit/fit.py cubefit/data/bunny_soup.obj                       # scalar 32^3, chamfer
    python cubefit/fit.py cubefit/data/torus_soup.obj --model warp --res 16
    python cubefit/fit.py cubefit/data/two_parts/*.obj --res 32             # several files, one shape
    python cubefit/fit.py cubefit/data/torus_cloud.obj --normals            # with estimated normals
    python cubefit/fit.py cubefit/data/bunny_soup.obj --res 128             # hierarchical 16 -> 128
    python cubefit/fit.py cubefit/data/open_sphere_soup.obj --inside winding --trim 1.5
    python cubefit/fit.py --remesh cubefit/results/X.field.npz --mesh-depth 3   # mesh a saved field again

Writes <out>/<name>__<model>__<method>__<res>.field.npz (the field), .obj (the mesh) and
.json (options and error report). Every option of pipeline.FitOptions is an argument;
`--help` lists them with their defaults.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse  # noqa: E402
import json  # noqa: E402
import typing  # noqa: E402
from dataclasses import fields  # noqa: E402

from cubefit import RESULTS  # noqa: E402
from cubefit import pipeline as PL  # noqa: E402

HELP = {
    "res": "cells on the longest side (8, 16, 32, 64, 128)",
    "model": "scalar | warp",
    "margin": "empty cells around the input (cells of the first level)",
    "grid_offset": "shift the grid by this many finest cells along x, y, z (0.5: vertices at the cells' centres); "
                   "it then has one cell fewer per axis and lies inside the unshifted grid",
    "method": "chamfer | logistic | es | grpo",
    "normals": "use normals (estimated from the triangles or by PCA, oriented by the inside test)",
    "normal_labels": "with normals: point labels from the inside test (inside) or the tangent planes (tangent)",
    "hierarchical": "fit coarse to fine (default: on from 64)",
    "start_res": "hierarchical: cells of the first level",
    "as_kind": "auto | soup | points (points: use only the vertices)",
    "fit_points": "points the stages fit (default: 16 per surface cell, 4000-300000)",
    "cloud_points": "points distances are measured to (default: 32 per surface cell, 30000-400000)",
    "normal_k": "point clouds: neighbours for the PCA normals",
    "drop_internal": "drop points on walls inside the shape (default: on with a soup's flood test or several files)",
    "inside": "auto (soups: thin-shell flood; if it leaks, winding for several files, else rays; clouds: rays) "
              "| rays | flood | winding",
    "inside_radius": "shell radius in point spacings (default 3 rays, 5 flood, 3 a soup's flood; at least 1.5 voxels)",
    "close_gaps": "the shell bridges gaps of this many cells",
    "inside_voxels": "voxels per axis of the ray/flood test (default max(192, 2 res); a soup's flood max(512, 2 res))",
    "winding_orientation": "estimated (turn triangles to face out by the ray test) | file",
    "winding_voxels": "voxels per axis of the winding number lattice",
    "anchor_weights": "stage 1: pulls towards the signed distance estimate (one fit each, the best kept)",
    "smooth_weight": "stage 1: second differences of G",
    "off_weight": "stage 1 without normals: f = signed distance at points off the input",
    "normal_weight": "stage 1 with normals: h grad f = n",
    "closed_iters": "stage 1: L-BFGS iterations",
    "sampson_iters": "stage 2: L-BFGS iterations (0 skips it)",
    "shell_weight": "stage 2: sign term at the labelled points",
    "shell_points": "labelled points 0.25-1.5 cells off the input (default: as many as fit points)",
    "disp_penalty": "warp: lambda mean(D^2)",
    "bubble_cells": "after stage 2: remove surface pieces whose median distance to the input is above this (cells; 0 off)",
    "speck_cells": "after stages 2 and 3: remove surface pieces smaller than this across (cells; 0 off; default 1 with --count-pieces large, else 0)",
    "count_pieces": "a stage is kept only if it lowers the RMS and does not add pieces; the pieces counted: none (only the RMS of the whole surface decides), large (at least a cell across) or all (as code/grid)",
    "iters": "stage 3: Adam steps at the finest level",
    "level_iters": "stage 3: Adam steps at coarser levels",
    "lr": "stage 3: learning rate", "lr_final": "stage 3: final learning rate (cosine)",
    "samples": "stage 3: samples per step (default: a quarter of the surface cells, 3000-4000)",
    "check_every": "stage 3: steps between keep-best checks",
    "fit_depth": "marching-cubes depth while fitting (default 2 up to 32, else 1)",
    "class_iters": "classification steps", "class_level_iters": "classification steps at finer levels",
    "class_lr": "classification learning rate (default 0.05 logistic, 0.01 es)",
    "chamfer_after": "chamfer steps after classification",
    "class_max_res": "es / grpo: the finest level they run at",
    "mesh_depth": "depth of the saved mesh: each cell split into 2^depth per axis (default 2 up to 32, else 1)",
    "trim": "drop mesh parts farther than this many cells from the input (0: keep the closed surface)",
    "eval_points": "points of the error report",
}


CHOICES = {"res": list(PL.RESOLUTIONS), "model": ["scalar", "warp"], "method": list(PL.METHODS),
           "count_pieces": list(PL.COUNT_PIECES),
           "inside": ["auto", "rays", "flood", "winding"], "as_kind": ["auto", "soup", "points"],
           "normal_labels": ["inside", "tangent"], "winding_orientation": ["estimated", "file"]}


def add_options(ap):
    hints = typing.get_type_hints(PL.FitOptions)
    for f in fields(PL.FitOptions):
        flag = "--" + ("as" if f.name == "as_kind" else f.name.replace("_", "-"))
        kw = dict(dest=f.name, default=f.default, help=f"{HELP.get(f.name, '')} [{f.default}]")
        if f.name in CHOICES:
            kw["choices"] = CHOICES[f.name]
        hint = str(hints[f.name])
        if "bool" in hint:
            ap.add_argument(flag, action=argparse.BooleanOptionalAction, **kw)
        elif f.name == "anchor_weights":
            ap.add_argument(flag, type=float, nargs="+", **kw)
        elif "int" in hint and "float" not in hint:
            ap.add_argument(flag, type=int, **kw)
        elif "float" in hint:
            ap.add_argument(flag, type=float, **kw)
        else:
            ap.add_argument(flag, **kw)


def options_from(args) -> PL.FitOptions:
    return PL.FitOptions(**{f.name: getattr(args, f.name) for f in fields(PL.FitOptions)})


def remesh(path, depth, trim, out=None):
    from cubefit import field as FD
    from cubefit import shapes as S
    fld = FD.load_field(path)
    near = None
    if trim:
        shape = S.load_shape(fld.meta["sources"], fld.meta["input_kind"])
        near = S.surface_points(shape, fld.meta["report"]["points"]["cloud"], 1, fld.meta["options"]["seed"]).cloud
    V, F, N = PL.mesh_field(fld, depth, trim, near, log=print)
    out = Path(out) if out else Path(str(path).replace(".field.npz", f"__depth{depth}" + (f"_trim{trim:g}" if trim else "")
                                                         + ".obj"))
    S.write_obj(out, V, F, N, header=f"cubefit: {path}, mesh depth {depth}")
    print(f"{len(V)} vertices, {len(F)} triangles -> {out}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("inputs", nargs="*", help="OBJ files, fitted together as one shape")
    ap.add_argument("--out", default=str(RESULTS), help="output folder")
    ap.add_argument("--name", help="output name (default: the input file names)")
    ap.add_argument("--remesh", help="mesh a saved .field.npz again (with --mesh-depth, --trim)")
    add_options(ap)
    args = ap.parse_args(argv)
    sys.stdout.reconfigure(line_buffering=True)          # live logs also when written to a file
    if args.remesh:
        return remesh(args.remesh, args.mesh_depth if args.mesh_depth is not None else 2, args.trim)
    if not args.inputs:
        ap.error("give one or more OBJ files (or --remesh FIELD)")
    res = PL.fit(args.inputs, options_from(args), args.out, args.name)
    e = res.report["error"]
    keys = ("rms", "rms_in_cells", "rms_target_to_fit_cells", "rms_fit_to_target_cells", "rms_floor",
            "surface_pieces", "watertight")
    print(json.dumps({k: e[k] for k in keys if e.get(k) is not None}, indent=1))


if __name__ == "__main__":
    main()
