"""
shapes.py -- the input: one or more OBJ files read as ONE shape, either a triangle soup or
a point cloud, and the points and normals the fit uses.

A triangle soup is a list of triangles and nothing else: vertices need not be shared,
triangles may be duplicated, flipped, overlapping or leave gaps. Nothing here uses
connectivity or the order of a triangle's corners:
  * points are sampled uniformly by area, each with the triangle it lies on;
  * a sample's normal LINE is its triangle's plane (a point cloud: PCA of its k nearest
    points); which way it points is decided by the inside/outside test (orient_normals),
    not by the file (OBJ `vn` lines and the corner order are ignored).

OBJ: `v x y z [w] [r g b]` and `f` (any polygon, fan-triangulated; `a`, `a/b`, `a//c`,
`a/b/c`; negative indices count back from the last vertex). A file without faces is a
point cloud. Lines of other kinds are ignored.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from cubefit import CODE  # noqa: F401  (puts ../code on sys.path)
from optimization import optimize as O


# ============================================================================
# OBJ files
# ============================================================================
def read_obj(path) -> tuple[np.ndarray, np.ndarray]:
    """(V (n, 3) float64, F (m, 3) int64) of one OBJ file; F is empty for a point cloud."""
    V, F = [], []
    with open(path, "r", errors="replace") as fh:
        for line in fh:
            if line.startswith("v "):
                parts = line.split()
                V.append([float(parts[1]), float(parts[2]), float(parts[3])])
            elif line.startswith("f "):
                idx = []
                for tok in line.split()[1:]:
                    k = int(tok.split("/")[0])
                    idx.append(k - 1 if k > 0 else len(V) + k)
                for j in range(1, len(idx) - 1):                     # fan
                    F.append([idx[0], idx[j], idx[j + 1]])
    V = np.asarray(V, float).reshape(-1, 3)
    F = np.asarray(F, np.int64).reshape(-1, 3)
    if len(F) and (F.min() < 0 or F.max() >= len(V)):
        raise ValueError(f"{path}: a face refers to a vertex that does not exist")
    return V, F


def write_obj(path, V, F=None, N=None, header: str | None = None):
    """An OBJ file: vertices, optional vertex normals and triangles (1-based)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        if header:
            for line in header.splitlines():
                fh.write(f"# {line}\n")
        np.savetxt(fh, np.asarray(V, float), fmt="v %.9g %.9g %.9g")
        if N is not None:
            np.savetxt(fh, np.asarray(N, float), fmt="vn %.6g %.6g %.6g")
        if F is not None and len(F):
            F1 = np.asarray(F, np.int64) + 1
            if N is not None:
                np.savetxt(fh, np.repeat(F1, 2, axis=1), fmt="f %d//%d %d//%d %d//%d")
            else:
                np.savetxt(fh, F1, fmt="f %d %d %d")


# ============================================================================
# The shape
# ============================================================================
@dataclass
class Shape:
    name: str
    kind: str                       # "soup" | "points"
    V: np.ndarray                   # (n, 3) soup vertices, or the points
    F: np.ndarray                   # (m, 3) soup triangles (empty for points)
    sources: list = field(default_factory=list)
    part: np.ndarray | None = None  # (m,) file index of each triangle (soup) / point (points)

    @property
    def lo(self) -> np.ndarray:
        return self.V.min(0)

    @property
    def hi(self) -> np.ndarray:
        return self.V.max(0)

    def triangle_areas(self) -> np.ndarray:
        T = self.V[self.F]
        return 0.5 * np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1)

    def area(self) -> float | None:
        return float(self.triangle_areas().sum()) if self.kind == "soup" else None

    def describe(self) -> str:
        files = ", ".join(Path(s).name for s in self.sources)
        if self.kind == "soup":
            return f"triangle soup '{self.name}': {len(self.F)} triangles, area {self.area():.4g} ({files})"
        return f"point cloud '{self.name}': {len(self.V)} points ({files})"


def load_shape(paths, kind: str = "auto", name: str | None = None) -> Shape:
    """One shape from one or more OBJ files. kind: "auto" (a soup if any file has faces,
    else a point cloud), "soup" or "points" (the vertices only, faces ignored)."""
    paths = [Path(p) for p in ([paths] if isinstance(paths, (str, Path)) else paths)]
    if not paths:
        raise ValueError("no input files")
    parts = [read_obj(p) for p in paths]
    has_faces = any(len(F) for _, F in parts)
    if kind == "auto":
        kind = "soup" if has_faces else "points"
    if kind == "soup" and not has_faces:
        raise ValueError("--as soup: the files have no faces")
    if kind not in ("soup", "points"):
        raise ValueError(f"unknown input kind '{kind}' (auto, soup, points)")
    Vs, Fs, part, off = [], [], [], 0
    for i, (V, F) in enumerate(parts):
        Vs.append(V)
        if kind == "soup":
            Fs.append(F + off)
            part.append(np.full(len(F), i))
        else:
            part.append(np.full(len(V), i))
        off += len(V)
    V = np.concatenate(Vs)
    F = np.concatenate(Fs) if kind == "soup" else np.zeros((0, 3), np.int64)
    part = np.concatenate(part)
    shape = Shape(name or "+".join(p.stem for p in paths), kind, V, F, [str(p) for p in paths], part)
    if kind == "soup":                                        # drop degenerate triangles
        ok = shape.triangle_areas() > 1e-14 * max(float(np.ptp(V, 0).max()) ** 2, 1e-300)
        shape.F, shape.part = shape.F[ok], shape.part[ok]
        if not len(shape.F):
            raise ValueError("the soup has no triangle with an area")
    if len(shape.V) < 10:
        raise ValueError("the input has fewer than 10 points")
    return shape


# ============================================================================
# Points and normals
# ============================================================================
def sample_soup(shape: Shape, n: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """(P (n, 3), triangle index (n,)): uniform by area."""
    rng = np.random.default_rng(seed)
    a = shape.triangle_areas()
    tri = rng.choice(len(a), n, p=a / a.sum())
    r1, r2 = rng.random(n), rng.random(n)
    s = np.sqrt(r1)
    T = shape.V[shape.F[tri]]
    P = (1 - s)[:, None] * T[:, 0] + (s * (1 - r2))[:, None] * T[:, 1] + (s * r2)[:, None] * T[:, 2]
    return P, tri


def triangle_normals(shape: Shape) -> np.ndarray:
    """Unit normals of the soup's triangles, in the file's (meaningless) orientation."""
    T = shape.V[shape.F]
    n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-300)


def knn(P: np.ndarray, k: int, Q: np.ndarray | None = None) -> np.ndarray:
    """Indices (m, k) of the k nearest points of P to each Q (Q = P: other points only)."""
    same = Q is None
    Pt = torch.as_tensor(P, dtype=torch.float32)
    Qt = Pt if same else torch.as_tensor(Q, dtype=torch.float32)
    from core.geometry import block_rows
    rows = block_rows(4096, len(Pt))
    out = []
    for i in range(0, len(Qt), rows):
        idx = torch.cdist(Qt[i:i + rows], Pt).topk(k + same, largest=False).indices
        out.append(idx[:, 1:] if same else idx)
    return torch.cat(out).numpy()


def pca_normals(P: np.ndarray, k: int = 16) -> np.ndarray:
    """Unit normal lines of a point cloud: the direction of least spread of each point's k
    nearest neighbours (orientation arbitrary)."""
    nb = knn(P, min(k, len(P) - 1))
    Q = P[nb] - P[nb].mean(1, keepdims=True)
    _, vec = np.linalg.eigh(np.einsum("nki,nkj->nij", Q, Q))
    return vec[:, :, 0].copy()


def orient_normals(P: np.ndarray, N: np.ndarray, inside, step: float, k: int = 12) -> tuple[np.ndarray, float]:
    """Normals pointing out of the shape: n is flipped where the inside/outside test's
    field phi (> 0 outside) decreases along it, phi(p + s n) < phi(p - s n). Where the two
    sides do not differ (both inside or both outside, e.g. a part thinner than 2 s), the
    orientation is taken from the k nearest decided points (majority of sign(n . n_j)),
    repeated until it stops changing. Returns (N, fraction decided by the test)."""
    Pt = torch.as_tensor(P, dtype=torch.float64)
    Nt = torch.as_tensor(N, dtype=torch.float64)
    s = []
    for i in range(0, len(P), 200000):
        a = inside.field(Pt[i:i + 200000] + step * Nt[i:i + 200000])
        b = inside.field(Pt[i:i + 200000] - step * Nt[i:i + 200000])
        la, lb = torch.sign(a), torch.sign(b)
        s.append(torch.where(la != lb, la - lb, torch.zeros_like(a)).numpy())  # +2: n outward, -2 inward
    s = np.concatenate(s)
    N = N * np.where(s < 0, -1.0, 1.0)[:, None]
    decided = s != 0
    frac = float(decided.mean())
    if decided.all() or not decided.any():
        return N, frac
    todo = np.flatnonzero(~decided)
    nb = knn(P, min(k, len(P) - 1), P[todo])                     # includes the point itself (distance 0)
    for _ in range(20):
        known = decided[nb]
        vote = (np.sign(np.einsum("nj,nkj->nk", N[todo], N[nb])) * known).sum(1)
        flip = vote < 0
        N[todo[flip]] *= -1
        newly = vote != 0
        if not (flip.any() or (newly & ~decided[todo]).any()):
            break
        decided[todo[newly]] = True
    return N, frac


@dataclass
class Samples:
    """What the fit uses: the points it is fitted to (`fit`), the points distances are
    measured to (`cloud`, a superset), their normals where estimated, and for a soup each
    cloud point's triangle."""
    fit: np.ndarray
    cloud: np.ndarray
    cloud_tri: np.ndarray | None = None
    fit_normals: np.ndarray | None = None
    cloud_normals: np.ndarray | None = None
    oriented_fraction: float | None = None


def surface_points(shape: Shape, n_cloud: int, n_fit: int, seed: int = 0) -> Samples:
    """The cloud (n_cloud points; a point cloud's own points, subsampled if there are more)
    and the fit points (the first n_fit of the cloud, which is in random order)."""
    rng = np.random.default_rng([seed, 7])
    if shape.kind == "soup":
        P, tri = sample_soup(shape, n_cloud, seed)
    else:
        sel = rng.permutation(len(shape.V))[:n_cloud]
        P, tri = shape.V[sel], None
    return Samples(fit=P[:n_fit], cloud=P, cloud_tri=tri)


def estimate_normals(shape: Shape, samples: Samples, inside, step: float, k: int = 16) -> Samples:
    """Outward unit normals of the cloud points (and so of the fit points): the soup's
    triangle planes or a point cloud's PCA lines, oriented by the inside/outside test."""
    if shape.kind == "soup":
        N = triangle_normals(shape)[samples.cloud_tri]
    else:
        N = pca_normals(samples.cloud, k)
    N, frac = orient_normals(samples.cloud, N, inside, step)
    samples.cloud_normals = N
    samples.fit_normals = N[:len(samples.fit)]
    samples.oriented_fraction = frac
    return samples


def spacing(P: np.ndarray, n: int = 2000) -> float:
    """Median distance between neighbouring points (of up to n of them)."""
    P = np.asarray(P, float)
    sub = P[np.random.default_rng(0).choice(len(P), min(n, len(P)), False)]
    return float(np.median(np.linalg.norm(sub - P[knn(P, 2, sub)[:, 1]], axis=1)))     # [:, 0] is the point itself


def nearest_index(X: np.ndarray, P: np.ndarray) -> np.ndarray:
    return O.nearest(torch.as_tensor(X), torch.as_tensor(P)).numpy()
