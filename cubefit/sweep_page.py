#!/usr/bin/env python3
"""
sweep_page.py -- measure the runs of a sweep (sweep.py) against the input and build one HTML
page: choose a combination of options, look at its surface next to the input, compare the
errors of all runs. Python measures; the page only shows. It is one file with the data
inside and opens from disk (three.js and the Draco decoder load from cdn.jsdelivr.net, as
the project's other pages).

The reference. When every part of the input is closed and consistently oriented (the OBJ's
objects, `o` / `g` lines, or its files), the true shape is the union of the parts:
    inside      a point is inside when it is inside any part (winding number > 1/2; each
                part's orientation is fixed by the sign of its volume, so the file's
                orientation is not trusted)
    surface     the visible surface: the input's triangles where they are not inside
                another part (the walls inside overlaps are not surface)
Otherwise the reference is all the triangles and there is no volume measure. A fit is a
best fit of that surface, so it is measured against it, not against the points it used:
    true -> fit       RMS distance from 20000 points of the visible surface to the fit's mesh
    fit -> true       RMS distance from 20000 area-uniform points of the fit's mesh to the
                      visible surface (exact, to the triangles of the nearest samples)
    RMS               sqrt((mean d1^2 + mean d2^2) / 2), in world units and in cells
    missed, extra     the share of the true surface farther than tau from the fit, and of the
                      fit farther than tau from the true surface; tau = 1 % of the diagonal
    wrong volume      the share of 200000 points in the bounding box on the wrong side
                      (f < 0 against the exact inside); IoU of the two insides
    parts             true -> fit per family of parts (names without _L, _R, _1, and _Front, _Rear, ...
                      while two words are left)
The fit's mesh is the one fit.py saved; the page shows the field meshed at depth 1, each
vertex coloured by its distance to the visible surface.

    python cubefit/sweep_page.py data/cubefit_sweep/rover            # measure what is new, write the page
    python cubefit/sweep_page.py data/cubefit_sweep/rover --workers 4
Writes <sweep>/measured/<run>.json and <sweep>/<input>_sweep.html.
"""
from __future__ import annotations

import argparse
import base64
import json
import math
import re
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from cubefit import CODE  # noqa: E402,F401
from cubefit import field as FD  # noqa: E402
from cubefit import shapes as S  # noqa: E402
from core.geometry import closest_point_triangle  # noqa: E402

TEMPLATE = HERE / "sweep_page.html"
N_EVAL = 20000
N_VOLUME = 200000
N_VISIBLE = 600000          # samples of the input, before the hidden ones are dropped
DRACO_BITS = 12
TAU = 0.01                  # missed / extra: farther than this share of the diagonal
COLOR_MAX = 2.0             # vertex colours: 0 .. COLOR_MAX tau in 0 .. 255
SIDE = re.compile(r"(L|R|C|Left|Right|-?\d+(\.\d+)?)")          # always dropped from a part's name
PLACE = re.compile(r"(Front|Mid|Middle|Rear|Back|Top|Bottom)")      # dropped while two words are left
torch.set_num_threads(4)


# ============================================================================
# the input: parts, the exact union, the visible surface
# ============================================================================
def read_parts(paths):
    """(V, F, part of each face, part names): an OBJ's objects / groups, or its files."""
    Vs, Fs, part, names = [], [], [], []
    off = 0
    for path in map(Path, paths):
        cur, ids, V = None, {}, []
        for line in open(path, errors="replace"):
            if line.startswith("v "):
                V.append([float(x) for x in line.split()[1:4]])
            elif line.startswith(("o ", "g ")):
                cur = line[2:].strip() or None
            elif line.startswith("f "):
                idx = [int(t.split("/")[0]) for t in line.split()[1:]]
                idx = [k - 1 if k > 0 else len(V) + k for k in idx]
                name = cur or path.stem
                if len(paths) > 1:
                    name = f"{path.stem}/{name}"
                if name not in ids:
                    ids[name] = len(names)
                    names.append(name)
                for j in range(1, len(idx) - 1):
                    Fs.append([idx[0] + off, idx[j] + off, idx[j + 1] + off])
                    part.append(ids[name])
        Vs.append(np.asarray(V, float).reshape(-1, 3))
        off += len(V)
    return np.concatenate(Vs), np.asarray(Fs, np.int64), np.asarray(part), names


def family(name: str) -> str:
    """Wheel_Tire_Front_L -> Wheel Tire, Chassis_Cross_-0.7 -> Chassis Cross, Body_Rear -> Body Rear."""
    toks = name.split("/")[-1].split("_")
    while len(toks) > 1 and (SIDE.fullmatch(toks[-1]) or (len(toks) > 2 and PLACE.fullmatch(toks[-1]))):
        toks.pop()
    return " ".join(toks)


def closed_and_oriented(V, F) -> int:
    """+1 / -1: closed, consistently oriented, outward / inward (by the volume); 0 otherwise."""
    key = np.round(V / max(np.ptp(V, 0).max(), 1e-300), 9)
    _, vid = np.unique(key, axis=0, return_inverse=True)
    T = vid.ravel()[F]
    D = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]])
    D = D[D[:, 0] != D[:, 1]]
    u, c = np.unique(D, axis=0, return_counts=True)
    if (c != 1).any():
        return 0
    have = set(map(tuple, u))
    if any((b, a) not in have for a, b in u):
        return 0
    P = V[F]
    vol = np.einsum("ij,ij->i", P[:, 0], np.cross(P[:, 1], P[:, 2])).sum() / 6
    return 1 if vol > 0 else -1


def winding(T: torch.Tensor, X: torch.Tensor) -> torch.Tensor:
    w = torch.zeros(len(X), dtype=torch.float64)
    for q in range(0, len(X), 20000):
        x = X[q:q + 20000]
        for s in range(0, len(T), 128):
            a, b, c = (T[None, s:s + 128, i] - x[:, None] for i in range(3))
            la, lb, lc = a.norm(dim=-1), b.norm(dim=-1), c.norm(dim=-1)
            num = (a * torch.linalg.cross(b, c, dim=-1)).sum(-1)
            den = la * lb * lc + (a * b).sum(-1) * lc + (b * c).sum(-1) * la + (c * a).sum(-1) * lb
            w[q:q + 20000] += 2 * torch.atan2(num, den).sum(1)
    return w / (4 * math.pi)


def area_samples(V, F, n, seed):
    rng = np.random.default_rng(seed)
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    tri = rng.choice(len(F), n, p=area / area.sum())
    r1, r2 = rng.random(n), rng.random(n)
    s = np.sqrt(r1)
    P = (1 - s)[:, None] * a[tri] + (s * (1 - r2))[:, None] * b[tri] + (s * r2)[:, None] * c[tri]
    return P, tri


class NearSurface:
    """Distance to a triangle mesh: exact, to the triangles of the k nearest of its samples."""

    def __init__(self, V, F, P, tri, k=8):
        self.T = torch.as_tensor(V[F], dtype=torch.float64)
        self.P = torch.as_tensor(P, dtype=torch.float32)
        self.tri = torch.as_tensor(tri, dtype=torch.long)
        self.k = min(k, len(P))

    def __call__(self, X) -> np.ndarray:
        X = torch.as_tensor(np.asarray(X), dtype=torch.float64)
        out = []
        for i in range(0, len(X), 1000):
            x = X[i:i + 1000]
            idx = torch.cdist(x.float(), self.P).topk(self.k, largest=False).indices
            t = self.T[self.tri[idx]]
            cp = closest_point_triangle(x[:, None, :].expand(-1, self.k, -1), t[..., 0, :], t[..., 1, :], t[..., 2, :])
            out.append((cp - x[:, None, :]).norm(dim=-1).min(1).values)
        return torch.cat(out).numpy() if out else np.zeros(0)


class Reference:
    def __init__(self, paths, cache: Path):
        self.V, self.F, self.part, self.names = read_parts(paths)
        self.lo, self.hi = self.V.min(0), self.V.max(0)
        self.diag = float(np.linalg.norm(self.hi - self.lo))
        self.families = [family(n) for n in self.names]
        if cache.exists() and json.loads(str(np.load(cache)["meta"])).get("n_tris") == len(self.F):
            z = np.load(cache)
            self.orient, self.vis, self.vis_tri, self.X, self.inside = (z[k] for k in ("orient", "vis", "vis_tri", "X",
                                                                                     "inside"))
            self.meta = json.loads(str(z["meta"]))
            self.exact = bool(self.meta["exact"])
        else:
            self._build(cache)
        self.vis_part = self.part[self.vis_tri]
        self.near = NearSurface(self.V, self.F, self.vis, self.vis_tri)

    def _part_tris(self, k):
        T = self.V[self.F[self.part == k]]
        if self.orient[k] < 0:
            T = T[:, [0, 2, 1]]
        return T

    def contains(self, X, skip=None, done=None) -> tuple:
        """(inside any part, the part found) for points X; skip: a part per point to leave out."""
        inside = np.zeros(len(X), bool) if done is None else done.copy()
        which = np.full(len(X), -1)
        for k in range(len(self.names)):
            T = self._part_tris(k)
            lo, hi = T.reshape(-1, 3).min(0) - 1e-9, T.reshape(-1, 3).max(0) + 1e-9
            m = np.all((X >= lo) & (X <= hi), 1) & ~inside
            if skip is not None:
                m &= skip != k
            if m.any():
                ii = np.flatnonzero(m)
                hit = winding(torch.as_tensor(T), torch.as_tensor(X[ii])).numpy() > 0.5
                inside[ii[hit]] = True
                which[ii[hit]] = k
        return inside, which

    def _build(self, cache: Path):
        t0 = time.time()
        self.orient = np.array([closed_and_oriented(self.V, self.F[self.part == k]) for k in range(len(self.names))])
        self.exact = bool((self.orient != 0).all())
        P, tri = area_samples(self.V, self.F, N_VISIBLE, 1)
        rng = np.random.default_rng(2)
        self.X = rng.uniform(self.lo, self.hi, (N_VOLUME, 3))
        if self.exact:
            hidden, hider = self.contains(P, skip=self.part[tri])
            self.inside, _ = self.contains(self.X)
            # pieces of the union: parts joined where one hides a point of another
            parent = list(range(len(self.names)))

            def root(a):
                while parent[a] != a:
                    parent[a] = parent[parent[a]]
                    a = parent[a]
                return a
            for a, b in set(zip(self.part[tri][hidden].tolist(), hider[hidden].tolist())):
                parent[root(a)] = root(b)
            pieces = len({root(k) for k in range(len(self.names))})
        else:
            hidden = np.zeros(len(P), bool)
            self.inside = np.zeros(0, bool)
            pieces = None
        self.vis, self.vis_tri = P[~hidden], tri[~hidden]
        area = float(0.5 * np.linalg.norm(np.cross(self.V[self.F[:, 1]] - self.V[self.F[:, 0]],
                                                     self.V[self.F[:, 2]] - self.V[self.F[:, 0]]), axis=1).sum())
        self.meta = {"n_tris": len(self.F), "exact": self.exact, "hidden_share": float(hidden.mean()),
                     "pieces": pieces, "inside_share": float(self.inside.mean()) if self.exact else None,
                     "area": area, "seconds": time.time() - t0,
                     "not_closed": [self.names[k] for k in np.flatnonzero(self.orient == 0)][:20]}
        np.savez_compressed(cache, orient=self.orient, vis=self.vis, vis_tri=self.vis_tri, X=self.X,
                            inside=self.inside, meta=json.dumps(self.meta))


# ============================================================================
# one run
# ============================================================================
REF: Reference | None = None


def _init(paths, cache):
    global REF
    torch.set_num_threads(2)
    REF = Reference(paths, cache)


def draco_b64(V, F, C=None):
    import DracoPy
    if not len(F):
        return None
    kw = {} if C is None else {"colors": np.repeat(np.asarray(C, np.uint8)[:, None], 3, 1)}
    buf = DracoPy.encode(np.asarray(V, np.float32), np.asarray(F, np.uint32), quantization_bits=DRACO_BITS,
                         compression_level=10, **kw)
    return base64.b64encode(buf).decode("ascii")


def rms(d):
    return float(np.sqrt(np.mean(np.square(d)))) if len(d) else None


def measure(task):
    run_path, fit_dir, out_path = map(Path, task)
    t0 = time.time()
    run = json.loads(run_path.read_text())
    rec = {k: run.get(k) for k in ("id", "config", "status", "seconds", "limit", "stage", "stages", "tail", "returncode")}
    if run["status"] != "done":
        out_path.write_text(json.dumps(rec))
        return rec["id"], time.time() - t0
    rep_path = next(fit_dir.glob(f"{run['id']}__*.json"))
    meta = json.loads(rep_path.read_text())
    fld = FD.load_field(rep_path.with_name(rep_path.name[:-5] + ".field.npz"))
    V, F = S.read_obj(rep_path.with_name(rep_path.name[:-5] + ".obj"))
    h = fld.grid.h
    err = meta["report"]["error"]
    rec["report"] = {"rms": err.get("rms"), "rms_cells": err.get("rms_in_cells"), "pieces": err.get("surface_pieces"),
                     "watertight": err.get("watertight"), "inside": meta["report"].get("inside"),
                     "points": meta["report"].get("points"), "levels": meta["report"].get("levels"),
                     "level_seconds": meta["report"].get("level_seconds"), "h": h,
                     "options": {k: meta["options"].get(k) for k in ("inside", "drop_internal", "normals", "model",
                                                                     "res", "method", "hierarchical", "mesh_depth")}}
    tau = TAU * REF.diag
    m = {"h": h, "tau": tau}
    if len(F):
        P, tri = area_samples(V, F, 200000, 3)
        fit_near = NearSurface(V, F, P, tri)
        d_fit = REF.near(P[:N_EVAL])                                   # fit -> true
        ev = np.random.default_rng(4).permutation(len(REF.vis))[:N_EVAL]
        d_true = fit_near(REF.vis[ev])                                 # true -> fit
        m.update(rms=math.sqrt((rms(d_fit) ** 2 + rms(d_true) ** 2) / 2), true_to_fit=rms(d_true),
                 fit_to_true=rms(d_fit), max_true_to_fit=float(d_true.max()), max_fit_to_true=float(d_fit.max()),
                 p95_true_to_fit=float(np.quantile(d_true, 0.95)), p95_fit_to_true=float(np.quantile(d_fit, 0.95)),
                 missed=float((d_true > tau).mean()), extra=float((d_fit > tau).mean()), triangles=int(len(F)))
        fam = np.array(REF.families)[REF.vis_part[ev]]
        rec["parts"] = {f: [rms(d_true[fam == f]), float((d_true[fam == f] > tau).mean()), int((fam == f).sum())]
                        for f in sorted(set(fam))}
    if REF.exact:
        with torch.no_grad():
            f = np.concatenate([fld.model.field(fld.p, torch.as_tensor(REF.X[i:i + 50000])).numpy()
                                for i in range(0, len(REF.X), 50000)])
        ins = f < 0
        m.update(wrong_volume=float((ins != REF.inside).mean()),
                 iou=float((ins & REF.inside).sum() / max((ins | REF.inside).sum(), 1)),
                 missing_volume=float((REF.inside & ~ins).mean()), extra_volume=float((ins & ~REF.inside).mean()))
    rec["metrics"] = m
    # the display mesh: depth 1, coloured by the distance to the true surface
    Vd, Fd, _ = FD.extract_mesh(fld.model, fld.p, 1)
    if len(Fd):
        dv = REF.near(Vd)
        C = np.clip(np.round(dv / (COLOR_MAX * tau) * 255), 0, 255)
        rec["mesh"] = draco_b64(Vd, Fd, C)
        rec["mesh_triangles"] = int(len(Fd))
    rec["measured_seconds"] = time.time() - t0
    out_path.write_text(json.dumps(rec))
    return rec["id"], time.time() - t0


# ============================================================================
# the page
# ============================================================================
def _renamed(d: dict) -> dict:
    """Runs made before 2026-12-22 have the axis "keep" (--keep-pieces), now "count"
    (--count-pieces). Their files stay as they are; their value off-input is the earlier rule
    (only pieces a median of half a cell or more off the input)."""
    out = {k: v for k, v in d.items() if k != "keep"}
    if "keep" in d:
        old, new = d["keep"], d.get("count")
        out["count"] = list(dict.fromkeys((new or []) + old)) if isinstance(old, list) else old
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sweep", help="the sweep folder (sweep.py --out)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--redo", action="store_true", help="measure every run again")
    ap.add_argument("--out", help="the page (default <sweep>/<input>_sweep.html)")
    a = ap.parse_args()
    sw = Path(a.sweep).resolve()
    meta = json.loads((sw / "sweep.json").read_text())
    (sw / "measured").mkdir(exist_ok=True)
    cache = sw / "reference.npz"
    print("the reference ...", flush=True)
    ref = Reference(meta["inputs"], cache)
    print(f"  {len(ref.F)} triangles, {len(ref.names)} parts, exact union: {ref.exact}, "
          f"hidden {ref.meta['hidden_share']:.1%}, pieces {ref.meta['pieces']}", flush=True)

    tasks = []
    for rp in sorted((sw / "runs").glob("*.json")):
        mp = sw / "measured" / rp.name
        if a.redo or not mp.exists() or mp.stat().st_mtime < rp.stat().st_mtime:
            tasks.append((str(rp), str(sw / "fits"), str(mp)))
    print(f"{len(tasks)} runs to measure", flush=True)
    if tasks:
        with Pool(a.workers, initializer=_init, initargs=(meta["inputs"], cache)) as pool:
            for i, (rid, sec) in enumerate(pool.imap_unordered(measure, tasks)):
                print(f"  [{i + 1}/{len(tasks)}] {sec:5.1f}s  {rid}", flush=True)

    runs, blobs = [], {}
    for mp in sorted((sw / "measured").glob("*.json")):
        r = json.loads(mp.read_text())
        r["config"] = _renamed(r["config"])
        if "mesh" in r:
            blobs[f"m{len(blobs)}"] = r.pop("mesh")
            r["mesh"] = f"m{len(blobs) - 1}"
        runs.append(r)
    blobs["input"] = draco_b64(ref.V, ref.F)
    name = "+".join(Path(p).stem for p in meta["inputs"])
    fams = sorted(set(ref.families))
    data = {"input": {"name": name, "files": [Path(p).name for p in meta["inputs"]], "triangles": len(ref.F),
                      "parts": len(ref.names), "families": fams, "exact": ref.exact, "diag": ref.diag,
                      "tau": TAU * ref.diag, "tau_share": TAU, "color_max": COLOR_MAX, **ref.meta,
                      "lo": ref.lo.tolist(), "hi": ref.hi.tolist()},
            "axes": _renamed(meta["axes"]), "commands": meta.get("commands", []), "runs": runs,
            "built": time.strftime("%Y-%m-%d %H:%M")}
    html = TEMPLATE.read_text()
    html = html.replace("/*DATA*/null", json.dumps(data, separators=(",", ":")))
    html = html.replace("<!--BLOBS-->", "\n".join(f'<script type="application/octet-stream" id="{k}">{v}</script>'
                                                   for k, v in blobs.items() if v))
    out = Path(a.out) if a.out else sw / f"{name}_sweep.html"
    out.write_text(html)
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB, {len(runs)} runs)", flush=True)


if __name__ == "__main__":
    main()
