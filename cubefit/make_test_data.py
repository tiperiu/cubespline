#!/usr/bin/env python3
"""
make_test_data.py -- the test inputs in cubefit/data (README.md, "Test data").

Every soup is made a real soup: no shared vertices (each triangle has its own three),
triangles in random order, a third of them flipped (corner order reversed), a few
duplicated. So nothing can rely on connectivity or on the file's orientation.

    sphere_soup.obj        a sphere, radius 1
    torus_soup.obj         a torus, radii 1 and 0.4
    open_sphere_soup.obj   the sphere with a cap cut away (a gap 1.2 wide): use --inside winding, --trim
    two_parts/             box.obj and torus.obj, apart: one shape of two pieces
    dumbbell/              two spheres and a bar that overlap: --inside winding (or flood)
    torus_cloud.obj        3000 points on the torus (v lines only), noise 0.005
    bunny_soup.obj         the Stanford bunny (Stanford 3D Scanning Repository), 8000 triangles;
                           made from data/work/stanford/bunny_mesh.npz when it is there

    python cubefit/make_test_data.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from cubefit import DATA, PROJECT  # noqa: E402
from cubefit.shapes import write_obj  # noqa: E402


def grid_surface(fn, nu, nv, wrap_u=True, wrap_v=True):
    """Triangles of a parametric surface fn(u, v) over [0,1]^2."""
    u = np.linspace(0, 1, nu + 1)
    v = np.linspace(0, 1, nv + 1)
    U, Vv = np.meshgrid(u, v, indexing="ij")
    P = fn(U, Vv)                                                  # (nu+1, nv+1, 3)
    tris = []
    for i in range(nu):
        for j in range(nv):
            a, b, c, d = P[i, j], P[i + 1, j], P[i + 1, j + 1], P[i, j + 1]
            tris.append([a, b, c])
            tris.append([a, c, d])
    T = np.array(tris)
    area = np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1)
    return T[area > 1e-12]


def sphere(c=(0, 0, 0), r=1.0, n=40, cap=None):
    def fn(U, V):
        th, ph = np.pi * U, 2 * np.pi * V
        return np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)], -1) * r + np.asarray(c)
    T = grid_surface(fn, n, 2 * n)
    if cap is not None:                                            # cut away the triangles above z = cap
        T = T[(T[:, :, 2] - c[2]).mean(1) < cap * r]
    return T


def torus(c=(0, 0, 0), R=1.0, r=0.4, n=24):
    def fn(U, V):
        a, b = 2 * np.pi * U, 2 * np.pi * V
        return np.stack([(R + r * np.cos(b)) * np.cos(a), (R + r * np.cos(b)) * np.sin(a), r * np.sin(b)], -1) \
            + np.asarray(c)
    return grid_surface(fn, 3 * n, n)


def box(lo, hi, n=4):
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    T = []
    for ax in range(3):
        for side in (0, 1):
            a1, a2 = [k for k in range(3) if k != ax]

            def fn(U, V, ax=ax, side=side, a1=a1, a2=a2):
                P = np.zeros(U.shape + (3,))
                P[..., ax] = hi[ax] if side else lo[ax]
                P[..., a1] = lo[a1] + U * (hi[a1] - lo[a1])
                P[..., a2] = lo[a2] + V * (hi[a2] - lo[a2])
                return P
            T.append(grid_surface(fn, n, n))
    return np.concatenate(T)


def capsule_bar(a, b, r, n=24):
    """A cylinder from a to b (along x) with flat caps."""
    a, b = np.asarray(a, float), np.asarray(b, float)

    def side(U, V):
        x = a[0] + U * (b[0] - a[0])
        t = 2 * np.pi * V
        return np.stack([x, a[1] + r * np.cos(t), a[2] + r * np.sin(t)], -1)

    def cap(x):
        def fn(U, V):
            t = 2 * np.pi * V
            return np.stack([np.full_like(U, x), a[1] + r * U * np.cos(t), a[2] + r * U * np.sin(t)], -1)
        return fn
    return np.concatenate([grid_surface(side, n, n), grid_surface(cap(a[0]), 4, n), grid_surface(cap(b[0]), 4, n)])


def soupify(T, rng, flip=1 / 3, dup=0.02):
    """Random order, a third flipped, a few duplicated; every triangle its own vertices."""
    T = T.copy()
    f = rng.random(len(T)) < flip
    T[f] = T[f][:, [0, 2, 1]]
    T = np.concatenate([T, T[rng.random(len(T)) < dup]])
    T = T[rng.permutation(len(T))]
    return T.reshape(-1, 3), np.arange(3 * len(T)).reshape(-1, 3)


def write_soup(path, T, rng, note):
    V, F = soupify(T, rng)
    write_obj(path, V, F, header=f"{note}\ntriangle soup: no shared vertices, random order, 1/3 flipped, 2% duplicated")
    print(f"  {path.relative_to(PROJECT)}: {len(F)} triangles")


def bunny(rng, faces=8000):
    src = PROJECT / "data" / "work" / "stanford" / "bunny_mesh.npz"
    if not src.exists():
        print(f"  (no {src.relative_to(PROJECT)}: bunny_soup.obj not made)")
        return None
    import torch  # noqa: F401  (import torch before pymeshlab, see CLAUDE.md)
    import pymeshlab
    d = np.load(src)
    ms = pymeshlab.MeshSet()
    ms.add_mesh(pymeshlab.Mesh(d["V"], d["F"]))
    ms.meshing_decimation_quadric_edge_collapse(targetfacenum=faces, preservenormal=True)
    m = ms.current_mesh()
    V, F = m.vertex_matrix(), m.face_matrix()
    V = (V - V.mean(0)) / np.ptp(V, 0).max() * 2                    # about [-1, 1]
    return V[F]


def main():
    rng = np.random.default_rng(0)
    DATA.mkdir(parents=True, exist_ok=True)
    write_soup(DATA / "sphere_soup.obj", sphere(), rng, "sphere, radius 1")
    write_soup(DATA / "torus_soup.obj", torus(), rng, "torus, radii 1 and 0.4")
    write_soup(DATA / "open_sphere_soup.obj", sphere(cap=0.8), rng,
               "sphere, radius 1, with the cap above z = 0.8 cut away (a hole 1.2 wide)")
    (DATA / "two_parts").mkdir(exist_ok=True)
    write_soup(DATA / "two_parts" / "box.obj", box((-1.6, -0.5, -0.5), (-0.6, 0.5, 0.5)), rng, "box, apart from the torus")
    write_soup(DATA / "two_parts" / "torus.obj", torus(c=(0.9, 0, 0), R=0.6, r=0.25), rng, "torus, apart from the box")
    (DATA / "dumbbell").mkdir(exist_ok=True)
    write_soup(DATA / "dumbbell" / "sphere_a.obj", sphere((-1, 0, 0), 0.6, 30), rng, "dumbbell: left sphere")
    write_soup(DATA / "dumbbell" / "sphere_b.obj", sphere((1, 0, 0), 0.6, 30), rng, "dumbbell: right sphere")
    write_soup(DATA / "dumbbell" / "bar.obj", capsule_bar((-1, 0, 0), (1, 0, 0), 0.25), rng,
               "dumbbell: the bar, overlapping both spheres")
    T = torus(n=60)
    a = np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1)
    i = rng.choice(len(T), 3000, p=a / a.sum())
    s = np.sqrt(rng.random(3000))[:, None]
    r2 = rng.random(3000)[:, None]
    P = (1 - s) * T[i, 0] + s * (1 - r2) * T[i, 1] + s * r2 * T[i, 2] + 0.005 * rng.standard_normal((3000, 3))
    write_obj(DATA / "torus_cloud.obj", P, header="3000 points on a torus (radii 1, 0.4), noise 0.005; no faces")
    print(f"  {(DATA / 'torus_cloud.obj').relative_to(PROJECT)}: 3000 points")
    B = bunny(rng)
    if B is not None:
        write_soup(DATA / "bunny_soup.obj", B, rng, "Stanford bunny (Stanford 3D Scanning Repository), decimated")


if __name__ == "__main__":
    main()
