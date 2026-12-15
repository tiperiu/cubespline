"""
shapes.py -- random shapes for GeomScrabble3D, rotated and moved, sampled on a grid.

A shape is 1-3 primitives (sphere, ellipsoid, box with rounded edges, torus, capsule,
cylinder), each with random sizes, turned and placed near the first one, combined by
union, smooth union, difference or intersection. Its value at a point is the signed
distance (exact for the primitives, a bound for the combinations and the ellipsoid;
negative inside), so G at the grid vertices needs no fit.

Then the whole shape is
  * turned by a uniform random rotation (any angle: the grid has fixed axes, so each
    rotation gives other values at the vertices),
  * scaled so its largest half-extent is `size` (default between 0.3 and 0.8 of the
    box's half-width) and centred,
  * moved by a random shift of up to `shift` cells along each axis (any fraction of a
    cell: whole cells only change how close the border is, since the model sees offsets
    between cubes, not places; parts of a cell change every value),
and sampled at the vertices of n^3 cells over [-1, 1]^3. A shape is kept only if it stays
inside the box (the border rule holds), is one piece (one game piece and one mesh
piece at depth 2) and has at least `min_cubes` cubes with surface; otherwise the next attempt is drawn.

    random_grid(np.random.default_rng([seed, i]), 8)  ->  (G [a, b, c], recipe)
"""

from __future__ import annotations

import numpy as np

from core.geometry import count_pieces
from geomscrabble3d import board as B

KINDS = ("sphere", "ellipsoid", "box", "torus", "capsule", "cylinder")
OPS = ("union", "smooth", "difference", "intersection")


# ---------------------------------------------------------------- signed distances
def sd_sphere(p, r):
    return np.linalg.norm(p, axis=-1) - r


def sd_ellipsoid(p, radii):
    k0 = np.linalg.norm(p / radii, axis=-1)
    k1 = np.linalg.norm(p / radii ** 2, axis=-1)
    return np.where(k1 > 1e-12, k0 * (k0 - 1) / np.maximum(k1, 1e-12), -radii.min())


def sd_box(p, half, rounding):
    q = np.abs(p) - (half - rounding)
    return np.linalg.norm(np.maximum(q, 0), axis=-1) + np.minimum(q.max(-1), 0) - rounding


def sd_torus(p, R, r):
    return np.hypot(np.hypot(p[..., 0], p[..., 1]) - R, p[..., 2]) - r


def sd_capsule(p, length, r):
    q = p.copy()
    q[..., 2] -= np.clip(q[..., 2], -length / 2, length / 2)
    return np.linalg.norm(q, axis=-1) - r


def sd_cylinder(p, r, half_h):
    d = np.stack([np.hypot(p[..., 0], p[..., 1]) - r, np.abs(p[..., 2]) - half_h], -1)
    return np.minimum(d.max(-1), 0) + np.linalg.norm(np.maximum(d, 0), axis=-1)


def rotation(rng) -> np.ndarray:
    """A uniform random rotation matrix (from a random unit quaternion)."""
    w, x, y, z = (q := rng.normal(size=4)) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def random_part(rng) -> dict:
    kind = KINDS[rng.integers(len(KINDS))]
    s = rng.uniform(0.35, 0.9)
    if kind == "sphere":
        args = {"r": s}
    elif kind == "ellipsoid":
        args = {"radii": s * rng.uniform(0.35, 1.0, 3)}
    elif kind == "box":
        half = s * rng.uniform(0.35, 1.0, 3)
        args = {"half": half, "rounding": rng.uniform(0, 0.4) * half.min()}
    elif kind == "torus":
        args = {"R": s, "r": s * rng.uniform(0.25, 0.55)}
    elif kind == "capsule":
        args = {"length": s * rng.uniform(0.5, 2.0), "r": s * rng.uniform(0.25, 0.6)}
    else:
        args = {"r": s * rng.uniform(0.4, 1.0), "half_h": s * rng.uniform(0.3, 1.0)}
    return {"kind": kind, "args": args, "R": rotation(rng), "at": np.zeros(3)}


def part_distance(part, x):
    p = (x - part["at"]) @ part["R"]                     # into the part's frame: R^T (x - at)
    return {"sphere": sd_sphere, "ellipsoid": sd_ellipsoid, "box": sd_box, "torus": sd_torus,
            "capsule": sd_capsule, "cylinder": sd_cylinder}[part["kind"]](p, **part["args"])


def combine(op, a, b, k=0.15):
    if op == "union":
        return np.minimum(a, b)
    if op == "smooth":
        h = np.clip(0.5 + 0.5 * (b - a) / k, 0, 1)
        return b * (1 - h) + a * h - k * h * (1 - h)
    if op == "difference":
        return np.maximum(a, -b)
    return np.maximum(a, b)


def random_recipe(rng) -> dict:
    parts = [random_part(rng)]
    ops = []
    for _ in range(rng.choice([0, 1, 2], p=[0.4, 0.4, 0.2])):
        part = random_part(rng)
        part["at"] = rng.normal(size=3) * 0.35
        parts.append(part)
        ops.append(OPS[rng.choice(4, p=[0.45, 0.2, 0.25, 0.1])])
    return {"parts": parts, "ops": ops}


def recipe_distance(recipe, x):
    d = part_distance(recipe["parts"][0], x)
    for part, op in zip(recipe["parts"][1:], recipe["ops"]):
        d = combine(op, d, part_distance(part, x))
    return d


# ---------------------------------------------------------------- on a grid
_PROBE = np.stack(np.meshgrid(*[np.linspace(-2.2, 2.2, 45)] * 3, indexing="ij"), -1)


def place(recipe, rng, n, size=(0.3, 0.8), shift=1.0) -> dict | None:
    """Turn, scale and move a recipe (adds 'R', 'k', 't' to it); None if it has no inside."""
    R = rotation(rng)
    inside = recipe_distance(recipe, _PROBE @ R) < 0                # the turned shape: x -> R^T x
    if not inside.any():
        return None
    pts = _PROBE[inside]
    lo, hi = pts.min(0), pts.max(0)
    half = (hi - lo) / 2 + 0.05                                    # + the probe's spacing / 2
    k = rng.uniform(*size) / half.max()
    h = 2.0 / n
    room = (1 - h / 2) - k * half
    t = -k * (lo + hi) / 2 + rng.uniform(-1, 1, 3) * np.minimum(shift * h, np.maximum(room, 0))
    return dict(recipe, R=R, k=k, t=t)


def sample(placed, n) -> np.ndarray:
    """G [a, b, c] at the vertices of n^3 cells over [-1, 1]^3."""
    v = -1 + 2 * np.arange(n + 1) / n
    X = np.stack(np.meshgrid(v, v, v, indexing="ij"), -1)
    return placed["k"] * recipe_distance(placed, ((X - placed["t"]) / placed["k"]) @ placed["R"])


def random_grid(rng, n=8, size=(0.3, 0.8), shift=1.0, min_cubes=None, attempts=100):
    """(G [a, b, c], placed recipe): a valid random shape (see the module docstring)."""
    min_cubes = 2 * n if min_cubes is None else min_cubes
    for _ in range(attempts):
        placed = place(random_recipe(rng), rng, n, size, shift)
        if placed is None:
            continue
        G = sample(placed, n)
        try:
            game = B.walk(G, border=True)
        except ValueError:
            continue
        s = game.summary()
        if s["starts"] == 1 and s["cubes"] >= min_cubes and count_pieces(B.mesh(G, 2)[1]) == 1:
            return G, placed
    raise RuntimeError(f"no valid shape in {attempts} attempts")
