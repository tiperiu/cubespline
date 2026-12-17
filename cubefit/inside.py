"""
inside.py -- which side of the input a point is on. Every fit method needs it: the
isosurface of a grid is closed inside the grid, so the fit must know what is inside.

Methods (--inside):
  rays     (default) the project's 26-ray parity vote on a voxel grid around the input
           (code/grid/inside_outside.py): voxels near the input form a shell, a voxel off
           the shell is inside when most rays from it cross the shell an odd number of
           times. A gap misleads only the rays through it. Overlapping closed parts
           (several files, one shape) read as outside where they overlap.
  flood    the same shell, then a flood fill from the border: whatever the fill does not
           reach is inside. Exact for a closed shell, also where closed parts overlap (the
           walls inside an overlap are behind the outer walls), with no normals and no
           orientation; but a gap wider than the shell lets the outside in.
           For a soup the shell is made thin: millions of points sampled on the triangles
           (about 4 per voxel face), 512 voxels per axis, shell radius 1.5 voxels (the
           voxel is the limit, not the points). Thin gaps between parts stay open and thin
           parts keep an inside.
           visible(io, X): points with the outside region within reach (the shell radius
           and a voxel) are on the surface of the solid; points on walls inside the shape
           (where parts overlap) have none, and --drop-internal drops them, with no normals.
  winding  the generalised winding number (Jacobson et al. 2013): the solid angle of the
           triangles seen from the point, over 4 pi; inside where it is above 1/2. It
           copes with large gaps and with overlapping parts (inside counts as > 1/2), but
           needs every triangle facing out. A soup's triangles are first turned to face
           out by the ray test (orient_normals at their centres), unless
           --winding-orientation file. For a point cloud the triangles are replaced by
           oriented points with an area each (a dipole sum, as in Barill et al. 2018).
           Computed on a voxel grid (up to --winding-voxels per axis, on the GPU if there
           is one) and exactly at query points within a voxel of the input.

auto: a soup gets the thin-shell flood; if the fill leaks (more than a tenth of the surface
has no inside next to it: the soup has holes), the winding number for several files, else
rays. A point cloud gets rays.

All three give field(X) (phi, > 0 outside) and label(X) (+1 outside, -1 inside), and
.method (the test used).
"""

from __future__ import annotations

import math

import numpy as np
import torch

from cubefit import CODE  # noqa: F401
from cubefit import shapes as S
from grid.inside_outside import InsideOutside

INSIDE_METHODS = ("rays", "flood", "winding")
DEFAULT_RADIUS = {"rays": 3.0, "flood": 5.0}          # shell radius in point spacings (as code/grid)
SOUP_FLOOD_VOXELS = 512                               # soups: the thin-shell flood
SOUP_FLOOD_RADIUS = 3.0                               # point spacings; the shell is at least 1.5 voxels
SOUP_FLOOD_POINTS = 10_000_000                        # at most this many points for its shell
CLOSED_ENOUGH = 0.9                                   # auto: the fill leaked if less of the surface has an inside


def _device():
    return torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")


class Winding:
    """Generalised winding number of oriented triangles (m, 3, 3), or of oriented points
    (P, N, area) when tris is None."""

    def __init__(self, lo, hi, near_points, voxels: int, tris=None, P=None, N=None, area=None, calibrate_at=None,
                 log=print):
        self.dev = _device()
        f32 = dict(dtype=torch.float32, device=self.dev)
        if tris is not None:
            self.kind = "triangles"
            self.tris = torch.as_tensor(tris, **f32)
            self.m = len(tris)
        else:
            self.kind = "points"
            self.P = torch.as_tensor(P, **f32)
            self.NA = torch.as_tensor(N * area[:, None], **f32)                 # n_i a_i
            self.r3 = torch.as_tensor(np.sqrt(area / np.pi) ** 3, **f32)        # a point's radius, cubed
            self.m = len(P)
            if calibrate_at is not None and len(calibrate_at):
                # the points' areas are a guess: scale them so that w is 1 deep inside
                wc = float(self.winding(torch.as_tensor(calibrate_at)).median())
                if wc > 0.05:
                    self.NA /= wc
                    log(f"  point areas scaled by {1 / wc:.3g} (winding number 1 deep inside)")
        lo, hi = np.asarray(lo, float), np.asarray(hi, float)
        extent = float((hi - lo).max())
        self.v = extent / max(voxels - 3, 1)
        self.lo = lo - self.v
        self.n = tuple(int(k) for k in np.ceil((hi - lo) / self.v).astype(int) + 3)
        ijk = np.stack(np.meshgrid(*[np.arange(k) for k in self.n], indexing="ij"), -1).reshape(-1, 3)
        log(f"  winding number on {'x'.join(map(str, self.n))} voxels, {self.m} {self.kind} "
            f"({'GPU' if self.dev.type != 'cpu' else 'CPU'})")
        w = self.winding(torch.as_tensor(self.lo + ijk * self.v))
        self.phi = (0.5 - w).to(torch.float32).reshape(self.n)
        # cells (of the voxel lattice) with input points in them or next to them: queried exactly
        near = np.zeros(tuple(k - 1 for k in self.n), bool)
        c = np.floor((np.asarray(near_points) - self.lo) / self.v).astype(np.int64)
        c = c[((c >= 0) & (c < np.array(near.shape))).all(1)]
        near[c[:, 0], c[:, 1], c[:, 2]] = True
        from grid.inside_outside import DIRS26, shift
        grown = near.copy()
        for d in DIRS26:
            grown |= shift(near, d)
        self.near = torch.as_tensor(grown)
        self.inside_voxels = int((self.phi < 0).sum())

    def winding(self, X: torch.Tensor) -> torch.Tensor:
        """Exact winding number at X (float64 out, float32 sums)."""
        X = torch.as_tensor(X).to(torch.float32)
        rows = max(1, 20_000_000 // max(self.m, 1))
        out = []
        for i in range(0, len(X), rows):
            q = X[i:i + rows].to(self.dev)
            if self.kind == "triangles":
                acc = torch.zeros(len(q), dtype=torch.float32, device=self.dev)
                for j in range(0, self.m, 200000):
                    T = self.tris[j:j + 200000]
                    a = T[None, :, 0] - q[:, None]
                    b = T[None, :, 1] - q[:, None]
                    c = T[None, :, 2] - q[:, None]
                    la, lb, lc = a.norm(dim=-1), b.norm(dim=-1), c.norm(dim=-1)
                    num = (a * torch.linalg.cross(b, c, dim=-1)).sum(-1)
                    den = la * lb * lc + (a * b).sum(-1) * lc + (b * c).sum(-1) * la + (c * a).sum(-1) * lb
                    acc += 2 * torch.atan2(num, den).sum(1)
                out.append((acc / (4 * math.pi)).cpu())
            else:
                d = self.P[None] - q[:, None]                                   # (k, m, 3)
                r = d.norm(dim=-1)
                r3 = torch.maximum(r ** 3, self.r3[None])
                out.append(((d * self.NA[None]).sum(-1) / r3).sum(1).cpu() / (4 * math.pi))
        return torch.cat(out).to(torch.float64) if out else torch.zeros(0, dtype=torch.float64)

    def field(self, X: torch.Tensor) -> torch.Tensor:
        """0.5 - w: trilinear in the voxel lattice, exact in the cells near the input."""
        Xf = torch.as_tensor(X).detach().to(torch.float64)
        u = (Xf - torch.as_tensor(self.lo)) / self.v
        n = torch.as_tensor(self.n)
        i0 = u.floor().long().clamp(torch.zeros(3, dtype=torch.long), n - 2)
        t = (u - i0).clamp(0, 1).to(torch.float32)
        out = torch.zeros(len(Xf), dtype=torch.float32)
        for c in range(8):
            o = torch.tensor([c & 1, (c >> 1) & 1, (c >> 2) & 1])
            w = torch.where(o.bool(), t, 1 - t).prod(-1)
            j = i0 + o
            out += w * self.phi[j[:, 0], j[:, 1], j[:, 2]]
        inside_lattice = ((u >= 0) & (u <= n - 1)).all(-1)
        near = inside_lattice & self.near[i0[:, 0], i0[:, 1], i0[:, 2]]
        if near.any():
            out[near] = (0.5 - self.winding(Xf[near])).to(torch.float32)
        return out

    def label(self, X: torch.Tensor) -> torch.Tensor:
        return torch.where(self.field(X) >= 0, 1.0, -1.0).to(torch.float64)

    def describe(self) -> str:
        return (f"inside/outside: generalised winding number of {self.m} oriented {self.kind}, "
                f"voxels {self.v:.4g} ({'x'.join(map(str, self.n))}), exact within a voxel of the input")


def shell_cloud(shape: S.Shape, cloud: np.ndarray, voxel: float, seed: int, limit: int = 2_000_000) -> np.ndarray:
    """Points for the ray / flood shell: a point cloud's own points; for a soup, samples
    about half a voxel apart (several per voxel face), so that the shell has no holes the
    soup does not have."""
    if shape.kind == "points":
        return shape.V
    n = int(min(limit, max(len(cloud), 1.3 * shape.area() / (voxel / 2) ** 2)))
    return S.sample_soup(shape, n, seed + 11)[0]


class ThinFlood(InsideOutside):
    """The flood test with a shell made from voxels, for a soup's millions of points: the
    voxels holding a point, grown by the shell radius (all voxels whose centre is within r
    of such a voxel's centre). The same shell as InsideOutside's (voxel centres within r of
    a point) to within half a voxel, in seconds instead of minutes."""

    def _shell(self, P) -> np.ndarray:
        from grid.inside_outside import shift
        occ = np.zeros(self.n, bool)
        for i in range(0, len(P), 1_000_000):
            idx = np.clip(np.round((P[i:i + 1_000_000] - self.lo) / self.v).astype(np.int64), 0, np.array(self.n) - 1)
            occ[idx[:, 0], idx[:, 1], idx[:, 2]] = True
        k = int(np.floor(self.r / self.v))
        shell = occ.copy()
        for o in np.ndindex(2 * k + 1, 2 * k + 1, 2 * k + 1):
            d = tuple(c - k for c in o)
            if any(d) and np.linalg.norm(d) * self.v <= self.r:
                shell |= shift(occ, d)
        return shell

    def describe(self) -> str:
        return (f"inside/outside: flood fill from the border, thin shell: voxels {self.v:.4g} "
                f"({'x'.join(map(str, self.n))}), shell radius {self.r:.4g} ({self.r / self.v:.1f} voxels)")


def _reach(mask: np.ndarray, steps: int) -> np.ndarray:
    from grid.inside_outside import dilate6
    for _ in range(steps):
        mask = dilate6(mask)
    return mask


def _voxel_of(io, X) -> np.ndarray:
    idx = np.round((np.asarray(X, float) - io.lo) / io.v).astype(np.int64)
    return np.clip(idx, 0, np.array(io.n) - 1)


def visible(io, X) -> np.ndarray:
    """For a flood test: True where the outside region (phi > 0: the voxels the fill reached
    and the outer half of the shell) is within reach, the shell radius and a voxel. A point
    on the surface of the solid has it; a point on a wall inside the solid (where parts
    overlap) has inside all around."""
    if getattr(io, "_reach_out", None) is None:
        io._reach_out = _reach(io.phi.numpy() > 0, int(np.ceil(io.r / io.v)) + 1)
    i = _voxel_of(io, X)
    return io._reach_out[i[:, 0], i[:, 1], i[:, 2]]


def closed_fraction(io, X) -> float:
    """For a flood test: the share of the points X with the inside region within reach. A
    closed surface has inside next to every point; where the fill leaked through a hole the
    inside is gone, and so is the share."""
    if io.inside_voxels == 0:
        return 0.0
    near_in = _reach(io.phi.numpy() < 0, int(np.ceil(io.r / io.v)) + 1)
    i = _voxel_of(io, X)
    return float(near_in[i[:, 0], i[:, 1], i[:, 2]].mean())


def build_inside(shape: S.Shape, cloud: np.ndarray, grid, method: str = "rays", radius: float | None = None,
                 close_gaps: float = 0.0, max_voxels: int | None = None, winding_orientation: str = "estimated",
                 winding_voxels: int = 96, seed: int = 0, log=print):
    """The inside/outside test of the shape over the grid's domain (see the module
    docstring). radius: shell radius in point spacings (None: 3 rays, 5 flood, 3 for a
    soup's thin-shell flood, and at least 1.5 voxels; for the winding number the ray test
    it orients the triangles with); close_gaps: at least this many cells of the grid are
    bridged by the shell."""
    if method == "auto":
        if shape.kind == "soup":
            io = build_inside(shape, cloud, grid, "flood", radius, close_gaps, max_voxels, winding_orientation,
                              winding_voxels, seed, lambda m: None if m.startswith("  warning") else log(m))
            if io.closed >= CLOSED_ENOUGH:
                return io
            other = "winding" if len(shape.sources) > 1 else "rays"
            log(f"  the fill leaked (holes in the soup?): using {other}")
            method = other
        else:
            method = "rays"
    if method not in INSIDE_METHODS:
        raise ValueError(f"inside/outside method '{method}': use one of {', '.join(INSIDE_METHODS + ('auto',))}")
    base = "rays" if method == "winding" else method
    thin = method == "flood" and shape.kind == "soup"            # the thin-shell flood of a soup
    lo = np.minimum(shape.lo, grid.lo_np)
    hi = np.maximum(shape.hi, grid.hi_np)
    max_voxels = max_voxels or (max(SOUP_FLOOD_VOXELS, 2 * max(grid.dims)) if thin else max(192, 2 * max(grid.dims)))
    voxel = float((hi - lo).max()) / max_voxels
    P = shell_cloud(shape, cloud, voxel, seed, SOUP_FLOOD_POINTS if thin else 2_000_000)
    # random points on a surface: the median distance to the nearest is sqrt(ln 2 area / (pi n))
    sp = math.sqrt(math.log(2) * shape.area() / (math.pi * len(P))) if thin else S.spacing(P)
    r = (SOUP_FLOOD_RADIUS if thin else DEFAULT_RADIUS[base]) if radius is None else float(radius)
    if close_gaps:
        r = max(r, close_gaps * grid.h / 2 / sp)
    io = (ThinFlood if thin else InsideOutside)(P, sp, base, r, grid.lo_np, grid.hi_np, max_voxels=max_voxels)
    log(f"  {io.describe()}" + (f", {len(P)} points" if shape.kind == "soup" else ""))
    if thin:
        io.closed = closed_fraction(io, cloud[:20000])
        log(f"  {io.closed:.1%} of the surface has an inside next to it")
        if io.closed < CLOSED_ENOUGH and io.inside_voxels:
            log(f"  warning: the fill leaked in places (holes in the soup?): --close-gaps N bridges N cells, "
                f"or try --inside winding")
    if io.inside_voxels == 0 and method != "winding":
        log(f"  warning: the {base} test found no inside: the input may have gaps wider than the shell "
            f"(--close-gaps N bridges N cells) or be open; or try --inside winding")
    if method != "winding":
        return io
    if shape.kind == "soup":
        N = S.triangle_normals(shape)
        T = shape.V[shape.F].copy()
        if winding_orientation == "estimated":
            # each file (part) is turned out by a ray test of that part alone: where parts
            # overlap, the ray test of the whole reads outside and would turn the walls inside
            # the overlap the wrong way; per part, the windings then add up (inside > 1/2)
            parts = np.unique(shape.part)
            flip = np.zeros(len(T), bool)
            decided = 0.0
            for k in parts:
                sel = shape.part == k
                if len(parts) == 1:
                    io_k = io
                else:
                    sub = S.Shape(f"{shape.name}[{k}]", "soup", shape.V, shape.F[sel], shape.sources, shape.part[sel])
                    Pk = shell_cloud(sub, cloud[:1], voxel, seed + k)
                    io_k = InsideOutside(Pk, S.spacing(Pk), "rays", r * sp / S.spacing(Pk), grid.lo_np, grid.hi_np,
                                         max_voxels=max_voxels)
                N2, frac = S.orient_normals(T[sel].mean(1), N[sel], io_k, step=io_k.v)
                flip[sel] = (N2 * N[sel]).sum(1) < 0
                decided += frac * sel.mean()
            T[flip] = T[flip][:, [0, 2, 1]]
            log(f"  triangles turned to face out by the ray test{' of each file' if len(parts) > 1 else ''}: "
                f"{flip.mean():.1%} flipped, {decided:.1%} decided directly")
        w = Winding(lo, hi, P, winding_voxels, tris=T, log=log)
        w.method = "winding"
        return w
    Pc = cloud
    N, frac = S.orient_normals(Pc, S.pca_normals(Pc), io, step=io.v)
    sp_c = S.spacing(Pc)
    area = np.full(len(Pc), 4.0 * sp_c ** 2)              # about right for random points; calibrated below
    log(f"  point normals oriented by the ray test ({frac:.1%} decided directly)")
    deep = np.argwhere(io.phi.numpy() < -2 * io.v)
    deep = io.lo + deep[np.random.default_rng(seed).permutation(len(deep))[:2000]] * io.v
    w = Winding(lo, hi, Pc, winding_voxels, P=Pc, N=N, area=area, calibrate_at=deep, log=log)
    w.method = "winding"
    return w
