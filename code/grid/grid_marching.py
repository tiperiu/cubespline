"""
grid_marching.py -- marching cubes over a whole Grid (scalar or warp model).

Each grid cell is split into 2^depth sub-cells per axis, so the lattice has
dims * 2^depth sub-cells per axis. Only the cells the surface can pass through are
looked at (candidate_cells: decided from the numbers at the vertices, without
evaluating the field); in them the field is evaluated once per lattice point (so
neighbouring cells always agree), the sub-cells whose corners change sign are
triangulated with the same case table, face decider and welding as the single cube
(core.marching._mesh_cells), and one vertex is placed on each crossed lattice edge.
The result is the same mesh, in the same order, as meshing every sub-cell of the
grid; the work grows with the surface (4x per doubling of the cells) instead of
the volume (8x). The mesh is watertight wherever the surface is inside the grid.

Vertex positions, differentiable in the parameters p:
  scalar  the field is linear along a lattice edge (it lies inside one cell), so
          the crossing is exact: t = f(a) / (f(a) - f(b)).
  warp    the crossing is found by bisection (no gradient), then written as
          t = t* - f(x*) / f_t  with f_t = df/dt detached: the value is t*, and the
          gradient is the implicit-function derivative dt/dp = -(df/dp) / f_t.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

from core.marching import CORNER_IJK, SNAP_REL, _mesh_cells
from grid.grid import DT, GridModel


@dataclass
class GridTopology:
    F: np.ndarray                 # (nf, 3) triangles
    pa: torch.Tensor              # (nv, 3) world endpoints of each vertex's lattice edge
    pb: torch.Tensor
    t_star: torch.Tensor          # (nv,) crossing parameter found at extraction (warp)
    model: GridModel
    depth: int
    level: float
    stats: dict = field(default_factory=dict)

    @property
    def num_vertices(self) -> int:
        return len(self.pa)

    def vertices(self, p: torch.Tensor) -> torch.Tensor:
        """Vertex positions (nv, 3) for parameters p with this connectivity."""
        if not len(self.pa):
            return self.pa
        lv = self.level
        d = self.pb - self.pa
        if self.model.kind == "scalar":
            ga = self.model.field(p, self.pa) - lv
            gb = self.model.field(p, self.pb) - lv
            den = ga - gb
            eps = torch.finfo(DT).eps
            den = torch.where(den.abs() < eps, torch.full_like(den, eps), den)
            t = (ga / den).clamp(0.0, 1.0)
            return self.pa + t[:, None] * d
        xs = (self.pa + self.t_star[:, None] * d).detach()
        f = self.model.field(p, xs) - lv
        with torch.no_grad():
            ft = (self.model.gradient(p.detach(), xs) * d).sum(-1)
            ft = torch.where(ft.abs() < 1e-12, torch.full_like(ft, 1e-12), ft)
        t = self.t_star - f / ft
        return self.pa + t[:, None] * d


def lattice_values(model: GridModel, p: torch.Tensor, depth: int, level: float = 0.0) -> np.ndarray:
    """f - level at every lattice point, shape (Lx+1, Ly+1, Lz+1), snapped near 0.
    (Not used by extract_topology, which evaluates only the candidate cells; kept as the
    reference the tests compare it with.)"""
    g = model.grid
    R = 2 ** depth
    L = np.array(g.dims) * R
    axes = [np.arange(n + 1) for n in L]
    ijk = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    X = torch.as_tensor(g.lo_np + ijk * (g.h / R), dtype=DT)
    with torch.no_grad():
        vals = []
        for i in range(0, len(X), 200000):
            vals.append(model.field(p.detach(), X[i:i + 200000]).numpy())
        G = np.concatenate(vals) - level
    tol = SNAP_REL * max(float(np.abs(G).max()), 1e-300)
    G[np.abs(G) < tol] = 0.0
    return G.reshape(*(L + 1))


def _grow(A: np.ndarray, op, r: int) -> np.ndarray:
    """op (np.minimum / np.maximum) of A over the cells within r of each cell, per axis."""
    for _ in range(r):
        for ax in range(3):
            B = A.copy()
            hi = tuple(slice(1, None) if a == ax else slice(None) for a in range(3))
            lo = tuple(slice(None, -1) if a == ax else slice(None) for a in range(3))
            B[hi] = op(B[hi], A[lo])
            B[lo] = op(B[lo], A[hi])
            A = B
    return A


def candidate_cells(model: GridModel, p: torch.Tensor, level: float = 0.0) -> np.ndarray:
    """(m, 3) the cells the surface f = level can pass through, in x-major order.

    scalar  f in a cell is a combination of the values at its 8 corners with weights
            >= 0 that sum to 1, so it lies between their minimum and maximum: a cell
            whose corners are all on one side of the level has no surface.
    warp    f(x) = G(x + h D(x)), and D(x) is a combination of the same kind of the
            displacements at the cell's corners, so along each axis x + h D(x) stays
            in the box [c + min D, c + 1 + max D] (in cells, c the cell; min and max
            over its 8 corners; clamped to the grid, as the warped point is). G is
            trilinear in each cell, so on the part of the box in one cell it lies
            between its values at that part's 8 corners: f lies between the minimum
            and maximum of G at the corners of the pieces the box is cut into by the
            cell faces. First a quick test with a window of r = ceil(max |D|) cells
            around each cell (the values of G at its vertices) drops the cells far
            from the surface; the box test then runs on the rest.
    As in the single-cube mesher, a cell is dropped only when all those values are
    beyond a margin of a few round-off tolerances, so a value at the level up to
    round-off is always kept; the sign test on the sub-cells is the same as before,
    so the mesh does not change."""
    g = model.grid
    G, D = model.split(p.detach())
    nx, ny, nz = (d + 1 for d in g.dims)
    Gv = G.numpy().reshape(nz, ny, nx).transpose(2, 1, 0) - level      # [a, b, c], vertex id a + nx (b + ny c)
    margin = 4 * SNAP_REL * max(float(np.abs(Gv).max()), 1e-300)
    lo, hi = Gv, Gv
    for ax in range(3):                                                 # over the 8 corners of each cell
        a = tuple(slice(1, None) if i == ax else slice(None) for i in range(3))
        b = tuple(slice(None, -1) if i == ax else slice(None) for i in range(3))
        lo, hi = np.minimum(lo[a], lo[b]), np.maximum(hi[a], hi[b])
    r = 0 if D is None else int(np.ceil(float(D.abs().max())))
    if r:
        lo, hi = _grow(lo, np.minimum, r), _grow(hi, np.maximum, r)
    cells = np.argwhere(~((lo > margin) | (hi < -margin)))
    if not r or not len(cells):
        return cells
    # the box test
    n = np.array(g.dims)
    Dc = D.numpy()[g.cell_corner_ids(cells)]                            # (m, 8, 3)
    blo = np.clip(cells + Dc.min(1), 0, n)                              # (m, 3) in cells
    bhi = np.clip(cells + 1 + Dc.max(1), 0, n)
    K = int(np.ceil(float((bhi - blo).max()))) + 1                      # cell faces a box can cross, per axis
    keep = np.zeros(len(cells), bool)
    step = max(1, 2_000_000 // (K + 2) ** 3)
    for i in range(0, len(cells), step):
        bl, bh = blo[i:i + step, :, None], bhi[i:i + step, :, None]
        t = np.concatenate([bl, np.floor(bl) + np.arange(1, K + 1), bh], -1).clip(bl, bh)   # (k, 3, K + 2)
        P = np.stack(np.broadcast_arrays(t[:, 0, :, None, None], t[:, 1, None, :, None], t[:, 2, None, None, :]), -1)
        X = torch.as_tensor(g.lo_np + g.h * P.reshape(len(t), -1, 3), dtype=DT)
        with torch.no_grad():
            v = g.interp(G, X).numpy() - level                          # (k, (K + 2)^3)
        keep[i:i + step] = ~((v.min(1) > margin) | (v.max(1) < -margin))
    return cells[keep]


def extract_topology(model: GridModel, p: torch.Tensor, depth: int = 2, level: float = 0.0,
                     bisect_iters: int = 60, cells: np.ndarray | None = None) -> GridTopology:
    """cells: mesh only these cells (a part of candidate_cells, for meshing a large grid in
    blocks). The lattice and the snapping scale are those of the whole grid, so the blocks'
    meshes agree on their shared faces, vertex for vertex."""
    p = torch.as_tensor(p, dtype=DT)
    g = model.grid
    R = 2 ** depth
    L = np.array(g.dims) * R
    S = L + 1                                                           # lattice points per axis
    if cells is None:
        cells = candidate_cells(model, p, level)
    stats = {"lattice": tuple(int(v) for v in L), "depth": depth, "cells": int(np.prod(g.dims)),
             "candidate_cells": len(cells), "active_subcells": 0}
    empty = GridTopology(np.zeros((0, 3), np.int64), torch.zeros(0, 3, dtype=DT), torch.zeros(0, 3, dtype=DT),
                         torch.zeros(0, dtype=DT), model, depth, level, stats)
    if not len(cells):
        return empty

    def lin(ijk):                                                       # lattice point -> x-major linear index
        return (ijk[..., 0] * S[1] + ijk[..., 1]) * S[2] + ijk[..., 2]

    def evaluate(ijk):                                                  # f - level at lattice points (as lattice_values)
        X = torch.as_tensor(g.lo_np + ijk * (g.h / R), dtype=DT)
        with torch.no_grad():
            return np.concatenate([model.field(p.detach(), X[i:i + 200000]).numpy()
                                   for i in range(0, len(X), 200000)]) - level

    off = np.stack(np.meshgrid(*[np.arange(R)] * 3, indexing="ij"), -1).reshape(-1, 3)
    sub = (cells[:, None, :] * R + off[None]).reshape(-1, 3)            # sub-cells of the candidate cells
    corner = lin(sub[:, None, :] + CORNER_IJK[None])                    # (n, 8) their lattice corners
    # each lattice point once (sorted); slot: position in u. Sparse, so the memory grows with
    # the surface, not with the lattice (513^3 points at 128^3 cells and depth 2).
    u, slot_of_corner = np.unique(corner.ravel(), return_inverse=True)
    slot_of_corner = slot_of_corner.reshape(corner.shape)

    def slot(index):                                                    # positions in u of lattice points in u
        return np.searchsorted(u, index)
    vals = evaluate(np.stack(np.unravel_index(u, tuple(S)), -1))
    # snap tolerance: relative to the largest |f| on the lattice; the grid vertices stand in
    # for the lattice points not evaluated (scalar: exactly, f is largest at a vertex)
    vijk = R * np.stack(np.meshgrid(*[np.arange(d + 1) for d in g.dims], indexing="ij"), -1).reshape(-1, 3)
    scale = max(float(np.abs(vals).max()), float(np.abs(evaluate(vijk)).max()), 1e-300)
    vals[np.abs(vals) < SNAP_REL * scale] = 0.0
    gc = vals[slot_of_corner]                                           # (n, 8)
    n_in = (gc < 0).sum(1)
    mixed = np.nonzero((n_in > 0) & (n_in < 8))[0]
    mixed = mixed[np.argsort(corner[mixed, 0], kind="stable")]          # the order of a scan of the whole lattice
    stats["active_subcells"] = len(mixed)
    if not len(mixed):
        return empty
    meshed = _mesh_cells(sub[mixed], gc[mixed], int(L.max()))
    if meshed is None:
        return empty
    F, a_ijk, b_ijk, n_cases, n_amb = meshed
    pa = torch.as_tensor(g.lo_np + a_ijk * (g.h / R), dtype=DT)
    pb = torch.as_tensor(g.lo_np + b_ijk * (g.h / R), dtype=DT)
    ga = vals[slot(lin(a_ijk))]
    gb = vals[slot(lin(b_ijk))]
    if model.kind == "scalar":
        t_star = torch.as_tensor(np.clip(ga / (ga - gb), 0, 1), dtype=DT)
    else:                                                               # bisection on the true field
        a_in = torch.as_tensor(ga < 0)
        lo_t = torch.zeros(len(pa), dtype=DT)
        hi_t = torch.ones(len(pa), dtype=DT)
        d = pb - pa
        with torch.no_grad():
            for _ in range(bisect_iters):
                mid = (lo_t + hi_t) / 2
                fm = model.field(p, pa + mid[:, None] * d) - level
                same = (fm < 0) == a_in
                lo_t = torch.where(same, mid, lo_t)
                hi_t = torch.where(same, hi_t, mid)
        t_star = (lo_t + hi_t) / 2
    stats.update({"vertices": len(pa), "faces": len(F), "cases": n_cases, "ambiguous_faces": n_amb})
    return GridTopology(F, pa, pb, t_star, model, depth, level, stats)


def marching_cubes(model: GridModel, p, depth: int = 2, level: float = 0.0):
    """(V (nv, 3) tensor, attached to p's graph; F (nf, 3) int64; topology)."""
    p = torch.as_tensor(p, dtype=DT)
    topo = extract_topology(model, p, depth, level)
    return topo.vertices(p), topo.F, topo


def mesh_check(V, F, grid, tol=1e-9) -> dict:
    """Every edge in at most two triangles, consistently oriented; edges used once
    (the mesh boundary) must lie on the faces of the grid domain."""
    V = V.detach().numpy() if torch.is_tensor(V) else np.asarray(V)
    F = np.asarray(F)
    if not len(F):
        return {"faces": 0, "ok": True, "boundary_edges": 0}
    he = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], 0)
    und = np.sort(he, 1)
    ue, ucnt = np.unique(und, axis=0, return_counts=True)
    _, dcnt = np.unique(he, axis=0, return_counts=True)
    bnd = ue[ucnt == 1]
    lo, hi = grid.lo_np, grid.hi_np
    on_face = np.zeros(len(bnd), bool)
    for ax in range(3):
        for val in (lo[ax], hi[ax]):
            on_face |= (np.abs(V[bnd[:, 0], ax] - val) < tol) & (np.abs(V[bnd[:, 1], ax] - val) < tol)
    return {"faces": len(F), "nonmanifold_edges": int((ucnt > 2).sum()),
            "duplicate_directed_edges": int((dcnt > 1).sum()), "boundary_edges": int(len(bnd)),
            "boundary_edges_off_domain_faces": int((~on_face).sum()),
            "ok": bool((ucnt <= 2).all() and (dcnt == 1).all() and on_face.all())}
