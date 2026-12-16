"""
field.py -- a fitted grid as a field: the native file, exact refinement to a finer grid,
the mesh at any depth (in blocks, so that 128^3 grids fit in memory), trimming.

The native file (`<name>.field.npz`, numpy's compressed archive):
    format   "cubefit-field-1"
    model    "scalar" | "warp"
    lo (3,), h, dims (3,)     the grid: cubic cells of edge h, dims cells per axis from lo
    G        (nx+1, ny+1, nz+1)     the value at each vertex, G[a, b, c] at lo + h (a, b, c)
    D        (nx+1, ny+1, nz+1, 3)  warp only: the displacement at each vertex, in cells
    meta     JSON text: the options, the error report, the input files, timings
The field is f(x) = G(x) (trilinear in each cell) for scalar and f(x) = G(x + h D(x)) for
warp, with x + h D(x) clamped to the grid; inside is f < 0. Only the surface f = 0 has a
meaning: the values themselves are whatever puts it in the right place (G is scaled to
RMS 1). Vertex order inside code/grid: id = a + (nx+1) (b + (ny+1) c).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from cubefit import CODE  # noqa: F401
from grid.grid import DT, Grid, GridModel
from grid.grid_marching import candidate_cells, extract_topology

FORMAT = "cubefit-field-1"


@dataclass
class Field:
    model: GridModel
    p: torch.Tensor
    meta: dict = field(default_factory=dict)

    @property
    def grid(self) -> Grid:
        return self.model.grid

    def values(self) -> np.ndarray:
        """G as an array [a, b, c]."""
        G, _ = self.model.split(self.p)
        nx, ny, nz = self.grid.vdims
        return G.detach().numpy().reshape(nz, ny, nx).transpose(2, 1, 0)

    def displacements(self) -> np.ndarray | None:
        """D (in cells) as an array [a, b, c, 3], or None."""
        _, D = self.model.split(self.p)
        if D is None:
            return None
        nx, ny, nz = self.grid.vdims
        return D.detach().numpy().reshape(nz, ny, nx, 3).transpose(2, 1, 0, 3)


def to_params(model: GridModel, G: np.ndarray, D: np.ndarray | None = None) -> torch.Tensor:
    """p from arrays G [a, b, c] and D [a, b, c, 3]."""
    Gv = torch.as_tensor(np.ascontiguousarray(np.asarray(G, float).transpose(2, 1, 0)).reshape(-1), dtype=DT)
    if model.kind == "scalar":
        return Gv
    Dv = np.ascontiguousarray(np.asarray(D, float).transpose(2, 1, 0, 3)).reshape(-1, 3)
    return model.join(Gv, Dv)


def save_field(path, fld: Field) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    g = fld.grid
    D = fld.displacements()
    np.savez_compressed(path, format=FORMAT, model=fld.model.kind, lo=np.array(g.lo), h=np.array(g.h),
                        dims=np.array(g.dims), G=fld.values(), D=np.zeros(0) if D is None else D,
                        meta=json.dumps(fld.meta, default=_json_default))
    return path


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    return str(o)


def load_field(path) -> Field:
    with np.load(path, allow_pickle=False) as z:
        if str(z["format"]) != FORMAT:
            raise ValueError(f"{path} is not a cubefit field ({FORMAT})")
        grid = Grid(tuple(z["lo"]), float(z["h"]), tuple(int(d) for d in z["dims"]))
        model = GridModel(grid, str(z["model"]))
        D = z["D"] if model.kind == "warp" else None
        p = to_params(model, z["G"], D)
        meta = json.loads(str(z["meta"]))
    return Field(model, p, meta)


# ============================================================================
# Refinement: the same field on a grid with cells half as large
# ============================================================================
def refine(model: GridModel, p: torch.Tensor) -> tuple[GridModel, torch.Tensor]:
    """The same domain with twice the cells per axis, and parameters giving the SAME field.
    A trilinear function restricted to a half-size cell is trilinear, so sampling G (and D)
    at the new vertices reproduces it exactly; D is in cells, so it doubles. For warp the
    warped point x + h D(x) is then unchanged, and so is f."""
    g = model.grid
    fine = Grid(g.lo, g.h / 2, tuple(2 * d for d in g.dims))
    m2 = GridModel(fine, model.kind)
    X = torch.as_tensor(fine.vertex_positions(), dtype=DT)
    G, D = model.split(p.detach())
    with torch.no_grad():
        G2 = g.interp(G, X)
        D2 = None if D is None else 2 * g.interp(D, X)
    return m2, m2.join(G2, D2)


# ============================================================================
# Meshing
# ============================================================================
def extract_mesh(model: GridModel, p: torch.Tensor, depth: int, max_subcells: int = 3_000_000, log=None):
    """(V (n, 3), F (m, 3), vertex normals (n, 3)) of the surface f = 0, each cell split
    into 2^depth sub-cells per axis. Large grids are meshed in blocks of cells; the blocks
    share the lattice, so their vertices on shared faces are the same lattice-edge
    crossings and are merged by edge, which keeps the mesh watertight."""
    p = torch.as_tensor(p, dtype=DT).detach()
    g = model.grid
    cells = candidate_cells(model, p)
    if not len(cells):
        return np.zeros((0, 3)), np.zeros((0, 3), np.int64), np.zeros((0, 3))
    R = 2 ** depth
    step = max(1, max_subcells // R ** 3)
    S = np.array(g.dims) * R + 1
    keys, Vs, Fs, nv = [], [], [], 0
    blocks = range(0, len(cells), step)
    for bi, i in enumerate(blocks):
        topo = extract_topology(model, p, depth, cells=cells[i:i + step])
        if not len(topo.F):
            continue
        with torch.no_grad():
            V = topo.vertices(p).numpy()
        a = np.rint((topo.pa.numpy() - g.lo_np) / (g.h / R)).astype(np.int64)
        b = np.rint((topo.pb.numpy() - g.lo_np) / (g.h / R)).astype(np.int64)
        la = (a[:, 0] * S[1] + a[:, 1]) * S[2] + a[:, 2]
        lb = (b[:, 0] * S[1] + b[:, 1]) * S[2] + b[:, 2]
        keys.append(np.stack([np.minimum(la, lb), np.maximum(la, lb)], 1))
        Vs.append(V)
        Fs.append(np.asarray(topo.F, np.int64) + nv)
        nv += len(V)
        if log and len(blocks) > 1 and (bi + 1) % 10 == 0:
            log(f"    meshed {min(i + step, len(cells))} / {len(cells)} cells")
    if not Vs:
        return np.zeros((0, 3)), np.zeros((0, 3), np.int64), np.zeros((0, 3))
    K, V, F = np.concatenate(keys), np.concatenate(Vs), np.concatenate(Fs)
    if len(Vs) > 1:
        _, first, inv = np.unique(K, axis=0, return_index=True, return_inverse=True)
        V, F = V[first], inv.reshape(-1)[F]
    with torch.no_grad():
        Gr = model.gradient(p, torch.as_tensor(V, dtype=DT)).numpy()
    N = Gr / np.maximum(np.linalg.norm(Gr, axis=1, keepdims=True), 1e-300)
    return V, F, N


def trim(V, F, N, near_points: np.ndarray, grid: Grid, max_cells: float):
    """Drop the triangles farther than about max_cells cells from the input points (the
    surface the fit had to invent over gaps), and the vertices no triangle uses. Distance
    on a voxel grid of half-cells (Chebyshev steps), so it is good to about half a cell."""
    vox = grid.h / 2
    lo = grid.lo_np - 2 * vox
    n = np.ceil((grid.hi_np - grid.lo_np) / vox).astype(int) + 5
    occ = np.zeros(n, bool)
    c = np.floor((near_points - lo) / vox).astype(np.int64)
    c = c[((c >= 0) & (c < n)).all(1)]
    occ[c[:, 0], c[:, 1], c[:, 2]] = True
    for _ in range(int(np.ceil(max_cells * 2))):                    # grow by one voxel per step (Chebyshev)
        for ax in range(3):
            a = [slice(None)] * 3
            b = [slice(None)] * 3
            a[ax], b[ax] = slice(1, None), slice(None, -1)
            grown = occ.copy()
            grown[tuple(a)] |= occ[tuple(b)]
            grown[tuple(b)] |= occ[tuple(a)]
            occ = grown
    cen = V[F].mean(1)
    k = np.clip(np.floor((cen - lo) / vox).astype(np.int64), 0, n - 1)
    keep = occ[k[:, 0], k[:, 1], k[:, 2]]
    F = F[keep]
    used = np.unique(F)
    remap = np.full(len(V), -1, np.int64)
    remap[used] = np.arange(len(used))
    return V[used], remap[F], N[used], int((~keep).sum())
