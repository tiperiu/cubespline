"""
pipeline.py -- the whole fit: input -> grid -> inside/outside -> (normals) -> fit, level by
level -> error report -> field and mesh files.

The fit methods are the project's, unchanged (code/grid without normals, code/grid_normals
with normals); this file only chains their stages, chooses the sizes for the resolution,
and adds the hierarchical levels. Defaults aim at quality, not speed.

Methods (--method; with --normals the estimated normals are used where the method uses
normals, code/grid_normals):
    chamfer   1. closed-form start (least squares; the start and a weak pull are the
                 distance to the nearest input point, signed by the inside test),
              2. Sampson fit (L-BFGS), 3. chamfer refinement through marching cubes (Adam).
              Results are kept only if they lower the RMS without adding surface pieces.
    logistic, es, grpo
              inside/outside classification from the vertex labels, then the chamfer
              refinement (--chamfer-after). ES and GRPO estimate gradients by random
              trials and are slow beyond a few thousand numbers: they run up to 32^3
              (with --hierarchical the finer levels are refined by stages 2-3).

Hierarchical (--hierarchical; default on from 64^3): the first level (--start-res cells on
the longest side) is fitted with the method; each next level has twice the cells per axis
and starts from the previous one, refined exactly (field.refine: the same field), then
stages 2 and 3 run there. Each level only has to fix what the coarser grid could not show.
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path

import numpy as np
import torch

from cubefit import CODE  # noqa: F401
from cubefit import field as FD
from cubefit import inside as IN
from cubefit import shapes as S
import optimization.classify_optimize as C
from grid.grid import DT, Grid, GridModel

RESOLUTIONS = (8, 16, 32, 64, 128)
METHODS = ("chamfer", "logistic", "es", "grpo")


class Cancelled(Exception):
    pass


@dataclass
class FitOptions:
    # the grid
    res: int = 32                       # cells on the longest side of the finest grid
    model: str = "scalar"               # scalar | warp
    margin: float = 1.0                 # empty cells around the input, in cells of the first level
    grid_offset: float = 0.0            # shift the grid by this many finest cells along x, y and z (0.5: its vertices
                                        # at the cells' centres); it then has one cell fewer and lies inside
    # the method
    method: str = "chamfer"             # chamfer | logistic | es | grpo
    normals: bool = False               # use estimated normals (the code/grid_normals variant)
    normal_labels: str = "inside"       # with normals: labels from the inside test, or "tangent" (as code/grid_normals)
    hierarchical: bool | None = None    # None: on from 64^3
    start_res: int = 16                 # hierarchical: cells on the longest side of the first level
    # the input
    as_kind: str = "auto"               # auto | soup | points
    fit_points: int | None = None       # points the stages fit (None: 16 per surface cell, 4000-300000)
    cloud_points: int | None = None     # points distances are measured to (None: 32 per surface cell, 30000-400000)
    normal_k: int = 16                  # point clouds: neighbours for the PCA normals
    drop_internal: bool | None = None   # drop points on walls inside the shape (None: on with a soup's flood
                                        # test or with several files)
    # inside / outside
    inside: str = "auto"                # rays | flood | winding | auto (soups: flood, if it leaks winding with
                                        # several files, else rays; clouds: rays)
    inside_radius: float | None = None  # shell radius in point spacings (None: 3 rays, 5 flood, 3 a soup's flood)
    close_gaps: float = 0.0             # the shell bridges gaps of this many cells
    inside_voxels: int | None = None    # voxels per axis of the ray / flood test (None: max(192, 2 res);
                                        # a soup's flood max(512, 2 res))
    winding_orientation: str = "estimated"   # estimated | file
    winding_voxels: int = 96
    # stage 1: closed form (chamfer)
    anchor_weights: tuple = (0.03, 0.3)
    smooth_weight: float = 0.01
    off_weight: float = 1.0             # without normals: f = signed distance at points off the input
    normal_weight: float = 1.0          # with normals: h grad f = n at the input points
    closed_iters: int = 300
    # stage 2: Sampson
    sampson_iters: int = 100
    shell_weight: float = 1e-2
    shell_points: int | None = None     # labelled points 0.25-1.5 cells off the input (None: as fit points, >= 6000)
    disp_penalty: float = 1e-3          # warp: lambda mean(D^2), D in cells
    bubble_cells: float = 1.0           # remove surface pieces farther than this from the input (0: off)
    count_pieces: str = "none"          # the pieces the keep rule counts: none (the fit alone decides: a stage is
                                        # kept if the RMS of the whole surface is lower) | large (only those at
                                        # least LARGE cells across) | all (as code/grid)
    speck_cells: float | None = None    # remove surface pieces smaller than this across (cells; 0: off;
                                        # None: LARGE with count_pieces large, else 0)
    # stage 3: chamfer refinement
    iters: int = 300                    # Adam steps at the finest level
    level_iters: int = 150              # Adam steps at the coarser levels (hierarchical)
    lr: float = 1e-3
    lr_final: float = 1e-5
    samples: int | None = None          # samples per step (None: a quarter of the surface cells, 3000-4000)
    check_every: int = 10
    fit_depth: int | None = None        # marching-cubes depth while fitting (None: 2 up to 32^3, else 1)
    # classification (logistic / es / grpo)
    class_iters: int = 400
    class_level_iters: int = 200        # hierarchical: steps at the finer levels (logistic)
    class_lr: float | None = None       # None: 0.05 logistic, 0.01 es
    batch: int = 4000
    band: float = 0.1
    uniform: float = 0.25
    tau: float = 0.02
    weight_decay: float = 1e-3
    pop: int = 32
    sigma: float = 0.1
    group: int = 32
    grpo_epochs: int = 4
    clip: float = 0.2
    kl_coef: float = 0.0
    ref_every: int = 10
    grpo_sigma: float = 0.2
    grpo_lr: float = 0.01
    chamfer_after: int = 300            # chamfer refinement after classification
    class_max_res: int = 32             # es / grpo: finest level they run at
    # output
    mesh_depth: int | None = None       # depth of the saved mesh (None: 2 up to 32^3, else 1)
    trim: float = 0.0                   # drop mesh parts farther than this many cells from the input (0: keep all)
    eval_points: int = 20000
    seed: int = 0

    def resolved(self) -> "FitOptions":
        o = FitOptions(**{f.name: getattr(self, f.name) for f in fields(self)})
        if o.res not in RESOLUTIONS:
            raise ValueError(f"resolution {o.res}: use one of {RESOLUTIONS}")
        if not 0 <= o.grid_offset < 1:
            raise ValueError(f"grid offset {o.grid_offset}: in cells, from 0 up to (not including) 1")
        if o.model not in ("scalar", "warp"):
            raise ValueError(f"model '{o.model}': scalar or warp")
        if o.method not in METHODS:
            raise ValueError(f"method '{o.method}': one of {', '.join(METHODS)}")
        if o.hierarchical is None:
            o.hierarchical = o.res >= 64
        if o.hierarchical:
            o.start_res = min(o.start_res, o.res)
            if o.start_res not in RESOLUTIONS:
                raise ValueError(f"start resolution {o.start_res}: use one of {RESOLUTIONS}")
        if o.fit_depth is None:
            o.fit_depth = 2 if o.res <= 32 else 1
        if o.count_pieces not in COUNT_PIECES:
            raise ValueError(f"count_pieces '{o.count_pieces}': use one of {COUNT_PIECES}")
        if o.speck_cells is None:
            o.speck_cells = LARGE if o.count_pieces == "large" else 0.0
        if o.mesh_depth is None:
            o.mesh_depth = 2 if o.res <= 32 else 1
        if o.method in ("es", "grpo"):
            first = o.start_res if o.hierarchical else o.res
            if first > o.class_max_res:
                raise ValueError(f"{o.method} on {first}^3 cells: too many numbers to estimate gradients by trials; "
                                 f"use --hierarchical with --start-res <= {o.class_max_res}")
        o.anchor_weights = tuple(float(a) for a in np.atleast_1d(o.anchor_weights))
        return o

    def levels(self) -> list:
        if not self.hierarchical:
            return [self.res]
        out = [self.start_res]
        while out[-1] < self.res:
            out.append(out[-1] * 2)
        return out


@dataclass
class Result:
    field: FD.Field
    report: dict
    mesh: tuple                      # (V, F, N)
    shape: S.Shape
    samples: S.Samples
    files: dict = field(default_factory=dict)


class Progress:
    """Log lines, the current stage, and a cancel flag (checked between stages)."""

    def __init__(self, echo=True):
        self.lines, self.stage, self.cancelled, self.echo = [], "", False, echo
        self.t0 = time.time()

    def log(self, msg: str):
        self.lines.append(msg)
        if self.echo:
            print(msg, flush=True)

    def at(self, stage: str):
        if self.cancelled:
            raise Cancelled(stage)
        self.stage = stage
        self.log(f"[{time.time() - self.t0:7.1f}s] {stage}")


# ============================================================================
# Grid and targets
# ============================================================================
def make_grid(lo, hi, opts: FitOptions) -> Grid:
    """The finest grid. The domain is the input's bounding box plus `margin` cells of the
    first level on every side; the longest side has opts.res cells; the other sides are
    rounded up to whole cells of the first level, so every level is the same domain.
    grid_offset: the same grid shifted by that many finest cells along x, y and z, with one
    cell fewer per axis, so it lies inside the unshifted grid (0.5: the vertices at the
    unshifted cells' centres). With levels it is one first-level cell fewer, so the levels
    still nest exactly; the room above the shape is then grid_offset finest cells."""
    levels = opts.levels()
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    ext = hi - lo
    r0 = levels[0]
    if r0 <= 2 * opts.margin:
        raise ValueError(f"a margin of {opts.margin} cells leaves nothing of {r0} cells")
    h0 = float(ext.max()) / (r0 - 2 * opts.margin)
    d0 = np.maximum(np.ceil(ext / h0 + 2 * opts.margin - 1e-9).astype(int), 1)
    d0[np.argmax(ext)] = r0
    f = 2 ** (len(levels) - 1)
    centre = (lo + hi) / 2
    g_lo = centre - h0 * d0 / 2
    if opts.grid_offset:
        g_lo, d0 = g_lo + opts.grid_offset * h0 / f, d0 - 1
    return Grid(tuple(g_lo), h0 / f, tuple(int(d) * f for d in d0))


def coarsen(grid: Grid, k: int) -> Grid:
    return Grid(grid.lo, grid.h * 2 ** k, tuple(d // 2 ** k for d in grid.dims))


def _modules(normals: bool):
    if normals:
        from grid_normals import grid_optimize as GO
        from grid_normals import targets as T
    else:
        from grid import grid_optimize as GO
        from grid import targets as T
    return GO, T


class SoupDistance:
    """Exact distance to a soup's triangles, differentiable in X: the closest point on each
    of the triangles of the k cloud points nearest to X (a cloud point knows its triangle),
    the nearest of them. Exact near the surface, where it matters; no sampling floor."""

    def __init__(self, shape: S.Shape, cloud: np.ndarray, cloud_tri: np.ndarray, k: int = 8):
        # the candidates come from a part of the cloud: at least 40000 points or 2 per
        # triangle (the cloud is in random order); the distances are to the triangles
        m = min(len(cloud), max(40000, 2 * len(shape.F)))
        self.T = torch.as_tensor(shape.V[shape.F], dtype=DT)
        self.cloud = torch.as_tensor(cloud[:m], dtype=DT)
        self.tri = torch.as_tensor(cloud_tri[:m], dtype=torch.long)
        self.k = min(k, len(cloud))

    def __call__(self, X: torch.Tensor) -> torch.Tensor:
        from core.geometry import closest_point_triangle, nearest_k
        out = []
        for i in range(0, len(X), 100000):
            x = X[i:i + 100000]
            t = self.T[self.tri[nearest_k(x, self.cloud, self.k)]]                  # (n, k, 3, 3)
            cp = closest_point_triangle(x[:, None, :].expand(-1, self.k, -1), t[..., 0, :], t[..., 1, :], t[..., 2, :])
            out.append((cp - x[:, None, :]).norm(dim=-1).min(1).values)
        return torch.cat(out) if out else torch.zeros(0, dtype=DT)


def _soup_target_class(T):
    from dataclasses import dataclass as _dc

    @_dc
    class SoupTarget(T.GridTarget):
        """code/grid's point target, with distances to the soup's triangles instead of to the
        nearest sample (spacing 0: nothing to leave out for a floor)."""
        soup: object = None

        def cloud_distance(self, X):
            return self.soup(X)

        def spacing(self):
            return 0.0
    return SoupTarget


def make_target(opts: FitOptions, samples: S.Samples, inside, grid: Grid, name: str, shape: S.Shape | None = None):
    GO, T = _modules(opts.normals)
    P = torch.as_tensor(samples.fit, dtype=DT)
    if not opts.normals:
        if shape is not None and shape.kind == "soup":
            return _soup_target_class(T)(name, "points", P, samples.cloud, inside=inside, grid=grid,
                                         soup=SoupDistance(shape, samples.cloud, samples.cloud_tri))
        return T.GridTarget(name, "points", P, samples.cloud, inside=inside, grid=grid)
    target = T.GridTarget(name, "points", P, torch.as_tensor(samples.fit_normals, dtype=DT), samples.cloud,
                          samples.cloud_normals, normals_estimated=True, grid=grid)
    if opts.normal_labels == "inside":                       # labels from the inside test, not the tangent planes
        target.label = inside.label
    return target


# ============================================================================
# Stages
# ============================================================================
def _cfg(GO, opts: FitOptions, model: GridModel, iters: int):
    keys = {f.name for f in fields(GO.GridFitConfig)}
    vals = dict(model=model.kind, method="chamfer", depth=opts.fit_depth, smooth_weight=opts.smooth_weight,
                anchor_weights=opts.anchor_weights, sampson_iters=opts.sampson_iters, disp_penalty=opts.disp_penalty,
                shell_weight=opts.shell_weight, iters=iters, lr=opts.lr, lr_final=opts.lr_final,
                samples=opts.samples, check_every=opts.check_every, seed=opts.seed,
                off_weight=opts.off_weight, normal_weight=opts.normal_weight)
    return GO.GridFitConfig(**{k: v for k, v in vals.items() if k in keys})


LARGE = 1.0         # cells: a piece at least this far across is large, a smaller one a speck
COUNT_PIECES = ("none", "large", "all")        # FitOptions.count_pieces


def surface_pieces(model: GridModel, p: torch.Tensor, target, depth: int):
    """The surface's pieces: (piece of each triangle, triangle centroids, each piece's median
    distance to the input and its extent, both in cells)."""
    from grid.grid_marching import extract_topology
    with torch.no_grad():
        topo = extract_topology(model, p, depth)
        if not len(topo.F):
            return None
        V = topo.vertices(p)
    F = np.asarray(topo.F, np.int64)
    comp = face_components(F)
    ids, inv = np.unique(comp, return_inverse=True)
    cen = V[torch.as_tensor(F)].mean(1)
    d = target.distance(cen) / model.grid.h
    n = len(ids)
    counts = np.bincount(inv, minlength=n)
    ds = d[np.lexsort((d, inv))]                                   # by piece, then by distance
    first = np.cumsum(counts) - counts
    med = (ds[first + (counts - 1) // 2] + ds[first + counts // 2]) / 2
    T = V.numpy()[F]
    lo, hi = np.full((n, 3), np.inf), np.full((n, 3), -np.inf)
    np.minimum.at(lo, inv, T.min(1))
    np.maximum.at(hi, inv, T.max(1))
    return inv, cen, med, (hi - lo).max(1) / model.grid.h


def _check(GO, model, p, target, opts):
    """(RMS, pieces the keep rule counts, all pieces). count_pieces "none" (the default, Tiberiu,
    2026-12-22): no piece counts, the RMS of the whole surface alone decides. "large": only the
    pieces at least LARGE cells across, wherever they are, so a speck cannot reject a stage.
    "all" (the default until 2026-12-22): every piece, as in code/grid; one extra piece anywhere
    rejects a stage, which on the rover at 64^3 threw away much better fits. What "none" gives
    up: a small wrong piece hardly changes the RMS (two overlapping boxes: a pocket 0.8 cells
    across inside the solid stays)."""
    rms, total = GO.quick_check(model, p, target, opts.fit_depth)
    if opts.count_pieces == "all" or not total:
        return rms, total, total
    if opts.count_pieces == "none":
        return rms, 0, total
    return rms, int((surface_pieces(model, p, target, opts.fit_depth)[3] >= LARGE).sum()), total


def _pieces_text(s, opts) -> str:
    return f"{s[2]} pieces" + {"all": "", "none": " (not counted)", "large": f" ({s[1]} large)"}[opts.count_pieces]


def stage_closed_form(GO, opts, model, target, shell, pr: Progress):
    best = None
    for a in opts.anchor_weights:
        pr.at(f"1. closed form, pull {a:g}")
        if opts.normals:
            Ga = GO.fit_closed_form(model.grid, target, opts.normal_weight, opts.smooth_weight, a, opts.closed_iters)
        else:
            Ga = GO.fit_closed_form(model.grid, target, shell, opts.off_weight, opts.smooth_weight, a,
                                    opts.closed_iters)
        sa = _check(GO, model, model.join(Ga), target, opts)
        pr.log(f"   RMS {sa[0]:.4e}, {_pieces_text(sa, opts)}")
        if best is None or (np.isinf(sa[0]), sa[1], sa[0]) < (np.isinf(best[1][0]), best[1][1], best[1][0]):
            best = (Ga, sa)
    return model.join(best[0]), best[1]


def face_components(F: np.ndarray) -> np.ndarray:
    """The connected piece of each triangle (label propagation, as core.geometry.count_pieces)."""
    F = np.asarray(F, np.int64)
    lab = np.arange(F.max() + 1)
    while True:
        new = lab.copy()
        np.minimum.at(new, F.ravel(), np.repeat(lab[F].min(1), 3))
        new = new[new]
        if np.array_equal(new, lab):
            return lab[F[:, 0]]
        lab = new


def remove_pieces(model: GridModel, p: torch.Tensor, target, depth: int, far: float, speck: float, pr: Progress,
                  rounds=3):
    """Remove surface pieces that are not near the input, and specks:
      - a piece whose triangles are a median of more than `far` cells from the input is a
        bubble the optimizer made where it has no points (e.g. 8 triangles 1.8 cells off
        the bunny's ears, next to a good surface);
      - a piece less than `speck` cells across is below what the grid resolves (e.g. 8-32
        triangles where the rover's parts meet, tiny pockets of empty space in the solid).
    The corners of the cells it passes through take the inside test's side, with a value of
    their distance to the input (in the field's own scale), and the field is meshed again.
    Corners already on their side are left alone, so a piece the inside test agrees with
    (a real separate part) stays. The largest piece is never touched."""
    g = model.grid
    corners = np.array([[(n >> a) & 1 for a in range(3)] for n in range(8)])
    removed, tried = 0, set()
    for _ in range(rounds):
        pcs = surface_pieces(model, p, target, depth)
        if pcs is None or len(pcs[2]) < 2:
            break
        comp, cen, med, ext = pcs
        main = int(np.argmax(np.bincount(comp)))
        bad = [k for k in range(len(med)) if k != main and ((far and med[k] > far) or (speck and ext[k] < speck))]
        key = tuple(np.round(cen[np.isin(comp, bad)].mean(0).numpy(), 6)) if bad else None
        if not bad or key in tried:                                     # the inside test agrees with them
            break
        tried.add(key)
        G, D = model.split(p.detach().clone())
        with torch.no_grad():
            slope = float((model.gradient(p, target.points[:20000]).norm(dim=-1) * g.h).median())
            X = model.warp(p, cen[np.isin(comp, bad)])                    # where G is read (warp: displaced)
        cells = np.clip(np.floor((X.numpy() - g.lo_np) / g.h).astype(np.int64), 0, np.array(g.dims) - 1)
        vij = np.unique((cells[:, None, :] + corners[None]).reshape(-1, 3), axis=0)
        vid = torch.as_tensor(g.vertex_id(vij))
        Xv = torch.as_tensor(g.lo_np + g.h * vij, dtype=DT)
        lab = target.label(Xv)
        dist = torch.as_tensor(target.distance(Xv), dtype=DT) / g.h
        wrong = torch.sign(G[vid]) != lab
        G[vid[wrong]] = lab[wrong] * dist[wrong].clamp_min(0.25) * slope
        p = model.join(G, D)
        removed += len(bad)
    if removed:
        pr.log(f"   removed {removed} piece(s): away from the input or smaller than a speck")
    return p


def _without_bubbles(GO, opts, model, target, p, s, before, pr: Progress):
    """After a Sampson step that added pieces to the `before` ones: the field without the
    bubbles (and specks), and its check. When the fit alone decides (count_pieces "none"),
    only if that does not raise the RMS."""
    if s[2] <= before[2] or not (opts.bubble_cells or opts.speck_cells):
        return p, s
    q = remove_pieces(model, p, target, opts.fit_depth, opts.bubble_cells, opts.speck_cells, pr)
    sq = _check(GO, model, q, target, opts)
    if opts.count_pieces == "none" and sq[0] > s[0]:
        pr.log(f"   (put back: RMS {sq[0]:.4e} without them)")
        return p, s
    return q, sq


def stage_sampson(GO, opts, model, target, p, s, shell, pr: Progress):
    """Scalar Sampson, then (warp) values and displacements together; each kept only if it
    improves. As in the methods' own fit(): without normals the scalar step has the sign
    term and tight tolerances; with normals only the warp step has them."""
    if not opts.sampson_iters:
        return p, s
    n = len(target.points)
    scalar = GridModel(model.grid, "scalar")
    G, _ = model.split(p)
    pr.at(f"2. Sampson fit, values ({n} points)")
    if opts.normals:
        G2 = GO.fit_sampson(scalar, target, G, opts.sampson_iters, n_points=n)
    else:
        G2 = GO.fit_sampson(scalar, target, G, opts.sampson_iters, n_points=n, shell=shell,
                            shell_weight=opts.shell_weight, tight=True)
    _, D = model.split(p)
    p2 = model.join(G2, D)
    p2, s2 = _without_bubbles(GO, opts, model, target, p2, _check(GO, model, p2, target, opts), s, pr)
    pr.log(f"   RMS {s2[0]:.4e}, {_pieces_text(s2, opts)}" + ("" if GO.improves(s2, s) else "   (not kept)"))
    if GO.improves(s2, s):
        p, s = p2, s2
    if model.kind == "warp":
        pr.at("2. Sampson fit, values and displacements")
        p3 = GO.fit_sampson(model, target, p, opts.sampson_iters, opts.disp_penalty, n_points=n, shell=shell,
                            shell_weight=opts.shell_weight, tight=True)
        p3, s3 = _without_bubbles(GO, opts, model, target, p3, _check(GO, model, p3, target, opts), s, pr)
        pr.log(f"   RMS {s3[0]:.4e}, {_pieces_text(s3, opts)}" + ("" if GO.improves(s3, s) else "   (not kept)"))
        if GO.improves(s3, s):
            p, s = p3, s3
    return p, s


def stage_chamfer(GO, opts, model, target, p, iters, pr: Progress):
    if not iters:
        return p
    pr.at(f"3. chamfer refinement, {iters} Adam steps")
    check = None if opts.count_pieces == "all" else (lambda q: _check(GO, model, q, target, opts))
    p, hist = GO.chamfer_refine(model, target, p, _cfg(GO, opts, model, iters), log_every=50 if pr.echo else 0,
                                check=check)
    s = _check(GO, model, p, target, opts)
    if opts.count_pieces == "large" and s[2] > 1 and (opts.speck_cells or opts.bubble_cells):
        # the chamfer steps may keep specks (they do not count): remove them as after stage 2;
        # kept if no large piece is added and the RMS rises by under 1 %
        p2 = remove_pieces(model, p, target, opts.fit_depth, opts.bubble_cells, opts.speck_cells, pr)
        if p2 is not p:
            s2 = _check(GO, model, p2, target, opts)
            if s2[2] < s[2] and s2[1] <= s[1] and s2[0] <= 1.01 * s[0]:
                p, s = p2, s2
            else:
                pr.log(f"   (not kept: RMS {s2[0]:.4e}, {_pieces_text(s2, opts)})")
    pr.log(f"   kept: RMS {s[0]:.4e}, {_pieces_text(s, opts)}")
    return p


def _classify_config(opts: FitOptions, iters: int) -> C.ClassifyConfig:
    lr = opts.class_lr if opts.class_lr is not None else (0.01 if opts.method == "es" else 0.05)
    return C.ClassifyConfig(method=opts.method, iters=iters, lr=lr, batch=opts.batch, band=opts.band,
                            uniform=opts.uniform, weight_decay=opts.weight_decay, tau=opts.tau,
                            offset_penalty=opts.disp_penalty, pop=opts.pop + opts.pop % 2, sigma=opts.sigma,
                            group=opts.group, grpo_epochs=opts.grpo_epochs, clip=opts.clip, kl_coef=opts.kl_coef,
                            ref_every=opts.ref_every, grpo_sigma=opts.grpo_sigma, grpo_lr=opts.grpo_lr,
                            seed=opts.seed)


def in_cells(model: GridModel, p: torch.Tensor, P: torch.Tensor) -> torch.Tensor:
    """G scaled so that the field changes by about 1 per cell at the surface (median of
    h |grad f| at the points P), as after the closed-form start, where the chamfer step
    sizes (--lr) were tuned. A refined field arrives scaled to RMS 1 over all vertices,
    which on a fine grid makes the slope at the surface 10-50 times smaller and every
    Adam step as many times larger, in cells. The surface does not change."""
    with torch.no_grad():
        slope = float((model.gradient(p, P[:20000]).norm(dim=-1) * model.grid.h).median())
    if not np.isfinite(slope) or slope <= 0:
        return p
    q = p.detach().clone()
    q[model.field_slice] /= slope
    return q


def fit_level(opts: FitOptions, model: GridModel, target, p_start, first: bool, final: bool, pr: Progress):
    """One level: the method from scratch (first level) or from the coarser level's field."""
    GO, _ = _modules(opts.normals)
    grid = model.grid
    res = max(grid.dims)
    iters = opts.iters if final else opts.level_iters
    classify = opts.method != "chamfer" and (opts.method == "logistic" or res <= opts.class_max_res)
    shell = None
    if opts.method == "chamfer" or not classify:
        pr.at(f"labelled points off the input ({opts.shell_points})")
        shell = GO.shell_points(target, grid, n=opts.shell_points, seed=opts.seed)
    if first and opts.method == "chamfer":
        p, s = stage_closed_form(GO, opts, model, target, shell, pr)
        p, s = stage_sampson(GO, opts, model, target, p, s, shell, pr)
        return stage_chamfer(GO, opts, model, target, p, iters, pr)
    if classify:
        ccfg = _classify_config(opts, opts.class_iters if first else opts.class_level_iters)
        if first:
            pr.at(f"{opts.method}: inside/outside classification, {ccfg.iters} steps")
            p, _ = GO.fit_classify(model, target, ccfg, verbose=pr.echo)
        else:
            pr.at(f"{opts.method} from the coarser level, {ccfg.iters} steps")
            gen = torch.Generator().manual_seed(opts.seed)
            sampler = GO.GridSampler(target, grid, ccfg.band, ccfg.uniform)
            p, _, _ = C.train(model, sampler, sampler.validation(), p_start, ccfg.iters, ccfg, gen,
                              50 if pr.echo else 0)
        pr.log(f"   RMS {GO.quick_score(model, p, target, opts.fit_depth):.4e}")
        return stage_chamfer(GO, opts, model, target, p, opts.chamfer_after if final else opts.level_iters, pr)
    p_start = in_cells(model, p_start, target.points)
    s = _check(GO, model, p_start, target, opts)
    pr.log(f"   from the coarser level: RMS {s[0]:.4e}, {_pieces_text(s, opts)}")
    p, s = stage_sampson(GO, opts, model, target, p_start, s, shell, pr)
    return stage_chamfer(GO, opts, model, target, p, iters, pr)


# ============================================================================
# The whole fit
# ============================================================================
def surface_cells(area: float, h: float) -> float:
    """About how many cells of edge h a surface of this area crosses."""
    return 1.5 * area / h ** 2


def level_sizes(area: float, h: float, opts: FitOptions) -> tuple:
    """(fit points, labelled points, chamfer samples per step) for cells of edge h:
    16 fit points per surface cell (4000-300000), as many labelled points (at least
    6000), a quarter of the surface cells as samples per step (3000-4000); an option
    that is set wins."""
    cells = surface_cells(area, h)
    n = opts.fit_points or int(np.clip(16 * cells, 4000, 300000))
    return n, opts.shell_points or max(6000, n), opts.samples or int(np.clip(cells / 4, 3000, 4000))


def fit(paths, opts: FitOptions, out_dir=None, name: str | None = None, pr: Progress | None = None) -> Result:
    pr = pr or Progress()
    t0 = time.time()
    opts = opts.resolved()
    pr.at("reading the input")
    shape = S.load_shape(paths, opts.as_kind, name)
    pr.log(f"  {shape.describe()}")
    grid = make_grid(shape.lo, shape.hi, opts)
    levels = opts.levels()
    pr.log(f"  grid {'x'.join(map(str, grid.dims))} cells of {grid.h:.4g}" +
           (f", levels {' -> '.join(map(str, levels))}" if len(levels) > 1 else ""))

    # sizes for this resolution
    if shape.kind == "soup":
        area = shape.area()
    else:
        sp = S.spacing(shape.V)
        area = len(shape.V) * 2.0 * sp ** 2                       # rough; only sets default sizes
    cells = surface_cells(area, grid.h)
    n_cloud = opts.cloud_points or int(np.clip(32 * cells, 30000, 400000))
    if shape.kind == "points":
        n_cloud = min(n_cloud, len(shape.V))
    n_fit = min(opts.fit_points or level_sizes(area, grid.h, opts)[0], n_cloud)
    pr.log(f"  about {cells:.0f} surface cells at the finest level: {n_cloud} cloud points, up to {n_fit} fit points")

    pr.at("surface points")
    samples = S.surface_points(shape, n_cloud, n_fit, opts.seed)
    pr.at(f"inside / outside ({opts.inside})")
    inside = IN.build_inside(shape, samples.cloud, grid, opts.inside, opts.inside_radius, opts.close_gaps,
                             opts.inside_voxels, opts.winding_orientation, opts.winding_voxels, opts.seed, pr.log)
    opts.inside = inside.method                                   # the test used (auto chooses)
    step = min(getattr(inside, "v", grid.h / 4), grid.h / 2)     # how far off the surface the sides are compared
    by_flood = inside.method == "flood"                          # walls inside: no outside next to them, no normals
    drop = opts.drop_internal if opts.drop_internal is not None else \
        (by_flood and shape.kind == "soup") or len(shape.sources) > 1
    opts.drop_internal = drop
    if opts.normals or (drop and not by_flood):
        pr.at("normals (estimated, oriented by the inside test)")
        S.estimate_normals(shape, samples, inside, step, opts.normal_k)
        pr.log(f"  {samples.oriented_fraction:.1%} decided by the inside test, the rest by their neighbours")
    n_before = len(samples.cloud)
    if drop:
        samples = drop_internal(samples, inside, step, pr)
    target = make_target(opts, samples, inside, coarsen(grid, len(levels) - 1), shape.name, shape)
    pr.log(f"  method: {opts.method}{' with estimated normals' if opts.normals else ', positions only'}, "
           f"{opts.model} model")

    p, model = None, None
    level_times = []
    fit_all = target.points
    normals_all = getattr(target, "normals", None)
    for li, res in enumerate(levels):
        tl = time.time()
        g = coarsen(grid, len(levels) - 1 - li)
        n_l, shell_l, samples_l = level_sizes(area, g.h, opts)
        n_l = min(n_l, len(fit_all))
        target.points = fit_all[:n_l]                       # the fit points are in random order
        if normals_all is not None:
            target.normals = normals_all[:n_l]
        lopts = replace(opts, shell_points=shell_l, samples=samples_l)
        if li == 0:
            model = GridModel(g, opts.model)
        else:
            pr.at(f"level {li + 1}: {res} cells, refined from {levels[li - 1]}")
            model, p = FD.refine(model, p)
        target.grid = g
        pr.log(f"== level {li + 1} / {len(levels)}: {'x'.join(map(str, g.dims))} cells, {n_l} fit points, "
               f"{shell_l} labelled points, {samples_l} samples per chamfer step ==")
        p = fit_level(lopts, model, target, p, first=li == 0, final=li == len(levels) - 1, pr=pr)
        p = model.normalised(p)
        level_times.append(time.time() - tl)

    target.points = fit_all
    if normals_all is not None:
        target.normals = normals_all
    GO, _ = _modules(opts.normals)
    pr.at("error report")
    err = GO.evaluate(model, p, target, depth=opts.fit_depth, n=opts.eval_points)
    if shape.kind == "soup" and not opts.normals:
        err.pop("rms_floor", None)                     # distances are to the triangles: no floor
    if not err.get("empty"):
        # the two directions apart: input -> fit (does the surface pass through the input?) and
        # fit -> input (is there surface where the input has none, e.g. over a hole?)
        # (code/grid reports input -> fit; code/grid_normals only the symmetric RMS)
        h = model.grid.h
        split = ""
        if "rms_target_to_fit" in err:
            err["rms_fit_to_target"] = float(np.sqrt(max(2 * err["rms"] ** 2 - err["rms_target_to_fit"] ** 2, 0)))
            err["rms_target_to_fit_cells"] = err["rms_target_to_fit"] / h
            err["rms_fit_to_target_cells"] = err["rms_fit_to_target"] / h
            split = (f": input -> fit {err['rms_target_to_fit_cells']:.3f} cells, "
                     f"fit -> input {err['rms_fit_to_target_cells']:.3f} cells")
        floor = f", floor {err['rms_floor']:.2e}" if "rms_floor" in err else ""
        pr.log(f"  RMS {err['rms']:.4e} ({err['rms_in_cells']:.3f} cells){floor}{split} "
               f"(max fit -> input {err['fit_to_target_max'] / h:.2f} cells); "
               f"{err['surface_pieces']} pieces, watertight {err['watertight']}")
    pr.at(f"mesh at depth {opts.mesh_depth}")
    V, F, N = FD.extract_mesh(model, p, opts.mesh_depth, log=pr.log)
    trimmed = 0
    if opts.trim and len(F):
        V, F, N, trimmed = FD.trim(V, F, N, samples.cloud, model.grid, opts.trim)
        pr.log(f"  trimmed {trimmed} triangles farther than {opts.trim:g} cells from the input")
    pr.log(f"  {len(V)} vertices, {len(F)} triangles")
    report = {"error": err, "input": shape.describe(), "inside": inside.describe(),
              "points": {"cloud": len(samples.cloud), "fit": len(samples.fit), "cloud_before_drop": n_before},
              "oriented_fraction": samples.oriented_fraction, "levels": levels,
              "level_seconds": level_times, "seconds": time.time() - t0,
              "mesh": {"vertices": len(V), "triangles": len(F), "depth": opts.mesh_depth, "trimmed": trimmed}}
    meta = {"options": asdict(opts), "report": report, "sources": shape.sources, "name": shape.name,
            "input_kind": shape.kind}
    res = Result(FD.Field(model, p, meta), report, (V, F, N), shape, samples)
    if out_dir is not None:
        res.files = save_result(res, out_dir, name)
        for k, v in res.files.items():
            pr.log(f"  wrote {v}")
    pr.at(f"done in {time.time() - t0:.0f}s")
    return res


def drop_internal(samples: S.Samples, inside, step: float, pr: Progress) -> S.Samples:
    """Drop cloud points on walls inside the shape (e.g. where parts overlap): they are not
    on the surface of the solid. With a flood test: the points with no outside region
    within reach (inside.visible; no normals). Otherwise: the points with the inside on
    both sides, a step along the normal each way. The distances to a soup then go only to
    the triangles of the points kept (SoupDistance takes its candidates from them)."""
    if inside.method == "flood":
        hidden = ~IN.visible(inside, samples.cloud)
        how = "no outside within the shell"
    else:
        P = torch.as_tensor(samples.cloud, dtype=DT)
        N = torch.as_tensor(samples.cloud_normals, dtype=DT)
        hidden = np.zeros(len(P), bool)
        for i in range(0, len(P), 200000):
            a = inside.label(P[i:i + 200000] + step * N[i:i + 200000])
            b = inside.label(P[i:i + 200000] - step * N[i:i + 200000])
            hidden[i:i + 200000] = ((a < 0) & (b < 0)).numpy()
        how = "inside on both sides"
    keep = ~hidden
    nf = len(samples.fit)
    pr.log(f"  dropped {hidden.sum()} points on walls inside the shape ({hidden.mean():.1%}; {how})")
    sub = lambda a, k: None if a is None else a[k]                   # noqa: E731
    return S.Samples(fit=samples.fit[keep[:nf]], cloud=samples.cloud[keep], cloud_tri=sub(samples.cloud_tri, keep),
                     fit_normals=sub(samples.fit_normals, keep[:nf]), cloud_normals=sub(samples.cloud_normals, keep),
                     oriented_fraction=samples.oriented_fraction)


def result_name(res_or_meta, name: str | None = None) -> str:
    meta = res_or_meta.field.meta if isinstance(res_or_meta, Result) else res_or_meta
    o = meta["options"]
    method = o["method"] + ("_normals" if o["normals"] else "")
    h = "_hier" if o["hierarchical"] else ""
    return f"{name or meta['name']}__{o['model']}__{method}__{o['res']}{h}"


def save_result(res: Result, out_dir, name: str | None = None) -> dict:
    out_dir = Path(out_dir)
    base = result_name(res, name)
    files = {"field": FD.save_field(out_dir / f"{base}.field.npz", res.field)}
    V, F, N = res.mesh
    o = res.field.meta["options"]
    files["mesh"] = out_dir / f"{base}.obj"
    S.write_obj(files["mesh"], V, F, N, header=f"cubefit: {o['model']} {o['res']}^3, {o['method']}, "
                                                f"mesh depth {o['mesh_depth']}")
    import json
    files["report"] = out_dir / f"{base}.json"
    files["report"].write_text(json.dumps(res.field.meta, indent=1, default=FD._json_default))
    return {k: str(v) for k, v in files.items()}


def mesh_field(fld: FD.Field, depth: int, trim_cells: float = 0.0, near_points=None, log=None):
    """The mesh of a saved field at any depth (and trimmed, given the input points)."""
    V, F, N = FD.extract_mesh(fld.model, fld.p, depth, log=log)
    if trim_cells and near_points is not None and len(F):
        V, F, N, _ = FD.trim(V, F, N, near_points, fld.grid, trim_cells)
    return V, F, N
