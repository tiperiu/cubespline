"""
generation.py -- how good are a GeomScrabble3D model's own shapes? The generation report.

A sample has no right answer, so a set of samples is compared with a set of real shapes
(validation shapes the model never saw), on four questions:

  valid      each sample alone: the game ended (closed), the grid could be rebuilt
             (consistent), the mesh is watertight, one piece, and at least 2n cubes (the
             smallest training shape).
  realistic  distributions of shape measures against the real shapes': cubes, volume,
             area (in cells), genus (holes, from V - E + F), the principal lengths and
             their ratios, sphericity. Each with the Kolmogorov-Smirnov distance D (0: the
             same distribution, 1: no overlap).
  set        1-NNA, coverage and MMD on the Chamfer distance in cells (256 surface points
             per shape, centred and turned to their principal axes, sign by the third
             moment, so a rotated or shifted copy is the same shape; sizes are kept).
             1-NNA: samples and real shapes pooled, each labelled by its nearest
             neighbour's set; 50 % means the sets cannot be told apart. Coverage: the
             share of real shapes that are some sample's nearest. MMD: a real shape's
             nearest sample, on average.
  new        each sample's Chamfer distance to its nearest training shape (a subset),
             against the same for real shapes that were not trained on.

The reference row is a second set of real validation shapes, scored the same way: what
the numbers are for real shapes against real shapes, at this number of shapes.

Also: open faces after each move (a model that closes the surface too early shows here),
and for a size condition the requested against the generated number of cubes.

Usage (from the project folder):
  python code/geomscrabble3d/generation.py --val data/geomscrabble3d/datasets/val8.npz \\
      --train data/geomscrabble3d/datasets/train8.npz --out data/geomscrabble3d/generation/step0 \\
      --setting shapes8 data/geomscrabble3d/runs/shapes8/model.pt given-start \\
      --setting "size8, no size" data/geomscrabble3d/runs/size8/model.pt none \\
      --setting "size8, size" data/geomscrabble3d/runs/size8/model.pt size
A setting is LABEL MODEL MODE; MODE given-start (start cubes of real shapes, no
condition), none (the model's start head, no condition) or size (start head, the sizes
of real shapes). Real shapes: validation games [0, N) are the real set, [N, 2N) give the
start cubes and sizes asked for, [2N, 3N) are the reference set.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.geometry import count_pieces                      # noqa: E402
from geomscrabble3d import board as B                        # noqa: E402
from geomscrabble3d import data as D                         # noqa: E402
from geomscrabble3d.model import load                        # noqa: E402
from geomscrabble3d.play import play_batch, save_png         # noqa: E402

POINTS = 256
STATS = ("cubes", "volume", "area", "genus", "length", "flatness", "elongation", "sphericity")
COLORS = ["#2a6fdb", "#e0732b", "#1a9e77", "#c2397a", "#7b5cd6", "#8a8a8a"]   # fixed order; the last: real


# ------------------------------------------------------------ one shape
def surface_points(V: np.ndarray, F: np.ndarray, count: int, rng: np.random.Generator) -> np.ndarray:
    """`count` points uniformly on the mesh (area-weighted triangles, uniform inside)."""
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    w = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    t = rng.choice(len(F), count, p=w / w.sum())
    r1, r2 = rng.random((2, count, 1))
    s = np.sqrt(r1)
    return (1 - s) * a[t] + s * (1 - r2) * b[t] + s * r2 * c[t]


def canonical(P: np.ndarray) -> np.ndarray:
    """Points centred and turned to their principal axes (largest first); each axis's sign
    so that the third moment along it is >= 0."""
    P = P - P.mean(0)
    w, U = np.linalg.eigh(P.T @ P / len(P))
    Q = P @ U[:, ::-1]
    s = np.sign(np.sum(Q ** 3, 0))
    return Q * np.where(s == 0, 1, s)


def shape_stats(G: np.ndarray, rng: np.random.Generator) -> dict:
    """Measures of the surface of a grid in cells (B.mesh at depth 2, in cell units)."""
    from grid.grid import Grid
    from grid.grid_marching import mesh_check
    n = G.shape[0] - 1
    V, F = B.mesh(G, 2)
    if not len(F):
        return {"mesh": False}
    chk = mesh_check(V, F, Grid.cube(n))
    watertight = bool(chk["ok"] and chk["boundary_edges"] == 0)
    V = (V + 1) * n / 2                                                      # cells
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    cr = np.cross(b - a, c - a)
    area = 0.5 * np.linalg.norm(cr, axis=1)
    volume = abs(float(np.sum(np.einsum("ij,ij->i", a, np.cross(b, c))) / 6))
    E = np.unique(np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1), axis=0)
    pieces = count_pieces(F)
    chi = len(np.unique(F)) - len(E) + len(F)
    cent = (a + b + c) / 3
    m = np.average(cent, 0, area)
    cov = np.einsum("i,ij,ik->jk", area, cent - m, cent - m) / area.sum()
    l = np.sqrt(np.maximum(np.linalg.eigvalsh(cov)[::-1], 0))               # largest first
    A = float(area.sum())
    return {"mesh": True, "watertight": watertight, "pieces": int(pieces), "genus": float((2 * pieces - chi) / 2),
            "volume": volume, "area": A, "length": float(l[0]), "flatness": float(l[2] / l[0]),
            "elongation": float(l[1] / l[0]), "sphericity": float(np.pi ** (1 / 3) * (6 * volume) ** (2 / 3) / A),
            "points": canonical(surface_points(V, F, POINTS, rng)).astype(np.float32)}


def open_faces(arrays: dict) -> np.ndarray:
    """Open faces (cubes waiting to be placed) after each move of a game (its arrays)."""
    g = B.Game(int(arrays["dims"]), bool(arrays["border"]))
    out = []
    for i in range(len(arrays["cell"])):
        move = g.next() if i else None
        if move is None:
            move = g.start(tuple(int(x) for x in arrays["cell"][i]))
        g.place(move, arrays["values"][i])
        out.append(sum(g.owner[c] < 0 for c, _, _ in g.frontier))
    return np.array(out)


def game_stats(game: B.Game, seed) -> dict:
    """Validity and shape measures of a played (or replayed) game."""
    out = {"cubes": len(game.moves), "closed": bool(game.closed)}
    try:
        G = game.grid_values()
    except ValueError:
        return dict(out, consistent=False, valid=False)
    s = shape_stats(G, np.random.default_rng(seed))
    out.update(s, consistent=True)
    out["valid"] = bool(out["closed"] and s["mesh"] and out["watertight"] and s["pieces"] == 1
                        and out["cubes"] >= 2 * game.dims)
    return out


def _real_job(job):
    path, i, faces = job
    data = _real_job.cache.get(path)
    if data is None:
        data = _real_job.cache[path] = D.load(path)
    arrays = D.game(data, i)
    s = game_stats(B.Game.replay(arrays), [7, i])
    if faces:
        s["open_faces"] = open_faces(arrays)
    return s


_real_job.cache = {}


def real_stats(path: str, idx, faces: bool = True, workers: int = 8) -> list[dict]:
    with Pool(workers) as pool:
        return pool.map(_real_job, [(path, int(i), faces) for i in idx], chunksize=16)


# ------------------------------------------------------------ sets
def chamfer_matrix(X: torch.Tensor, Y: torch.Tensor, block: int = 32) -> np.ndarray:
    """(len X, len Y) Chamfer distances (mean nearest distance, both ways, averaged) between
    point clouds X (N, P, 3) and Y (M, P, 3)."""
    out = np.zeros((len(X), len(Y)))
    for i in range(0, len(X), block):
        x = X[i:i + block]
        for j in range(0, len(Y), block):
            y = Y[j:j + block]
            d = torch.cdist(x[:, None].expand(-1, len(y), -1, -1).reshape(-1, x.shape[1], 3),
                            y[None].expand(len(x), -1, -1, -1).reshape(-1, y.shape[1], 3))
            c = 0.5 * (d.min(2).values.mean(1) + d.min(1).values.mean(1))
            out[i:i + len(x), j:j + len(y)] = c.view(len(x), len(y)).cpu().numpy()
    return out


def set_scores(S: torch.Tensor, R: torch.Tensor) -> dict:
    """1-NNA, coverage and MMD of samples S against real shapes R (point clouds)."""
    dSR, dSS, dRR = chamfer_matrix(S, R), chamfer_matrix(S, S), chamfer_matrix(R, R)
    np.fill_diagonal(dSS, np.inf)
    np.fill_diagonal(dRR, np.inf)
    s_right = dSS.min(1) < dSR.min(1)                 # a sample's nearest is a sample
    r_right = dRR.min(1) < dSR.min(0)                 # a real shape's nearest is real
    return {"one_nna": float(np.concatenate([s_right, r_right]).mean()),
            "coverage": float(len(np.unique(dSR.argmin(1))) / len(R)),
            "mmd": float(dSR.min(0).mean())}


def nearest(S: torch.Tensor, T: torch.Tensor, keep: int = 8) -> np.ndarray:
    """Each shape of S: Chamfer distance to its nearest in T (candidates by 64 points,
    then the full clouds)."""
    coarse = chamfer_matrix(S[:, ::4], T[:, ::4], block=128)
    cand = np.argsort(coarse, 1)[:, :keep]
    return np.array([chamfer_matrix(S[i:i + 1], T[cand[i]]).min() for i in range(len(S))])


def ks(a, b) -> float:
    """Kolmogorov-Smirnov distance between two samples."""
    a, b = np.sort(np.asarray(a, float)), np.sort(np.asarray(b, float))
    if not len(a) or not len(b):
        return float("nan")
    x = np.concatenate([a, b])
    return float(np.max(np.abs(np.searchsorted(a, x, "right") / len(a) - np.searchsorted(b, x, "right") / len(b))))


# ------------------------------------------------------------ report
def summarize(label: str, items: list[dict], real: list[dict], R: torch.Tensor, T: torch.Tensor, dev) -> dict:
    ok = [s for s in items if s.get("mesh")]
    out = {"label": label, "shapes": len(items),
           **{k: float(np.mean([bool(s.get(k)) for s in items])) for k in ("closed", "consistent", "watertight", "valid")},
           "one_piece": float(np.mean([s.get("pieces") == 1 for s in items])),
           "with_surface": len(ok) / len(items),
           "holes": float(np.mean([s["genus"] >= 1 for s in ok])) if ok else float("nan")}
    real_ok = [s for s in real if s.get("mesh")]
    out["median"] = {k: float(np.median([s[k] for s in ok])) if ok else float("nan") for k in STATS}
    out["ks"] = {k: ks([s[k] for s in ok], [s[k] for s in real_ok]) for k in STATS}
    if len(ok) >= 2:
        S = torch.as_tensor(np.stack([s["points"] for s in ok]), device=dev)
        out.update(set_scores(S, R))
        nn = nearest(S, T)
        out["to_training"] = {"median": float(np.median(nn)), "p10": float(np.percentile(nn, 10))}
        out["_nearest"] = nn
    return out


def hist_png(path, groups: dict, real_label: str):
    """Overlaid step histograms of each measure, one panel per measure."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    keys = list(STATS) + ["to_training"]
    fig, axes = plt.subplots(3, 3, figsize=(13, 10.5))
    color = {lab: COLORS[-1] if lab == real_label else COLORS[i] for i, lab in enumerate(groups)}
    for ax, k in zip(axes.flat, keys):
        vals = {lab: np.asarray(v[k], float) for lab, v in groups.items() if len(v.get(k, []))}
        allv = np.concatenate(list(vals.values()))
        lo, hi = np.percentile(allv, [0.5, 99.5]) if k != "genus" else (-0.5, max(3.5, allv.max() + 0.5))
        bins = np.arange(-0.5, hi + 1) if k == "genus" else np.linspace(lo, hi, 31)
        for lab, v in vals.items():
            ax.hist(np.clip(v, bins[0], bins[-1]), bins=bins, histtype="step", density=True, linewidth=2,
                    color=color[lab], label=lab)
        ax.set_title({"to_training": "Chamfer distance to the nearest training shape (cells)",
                      "cubes": "cubes", "volume": "volume (cells³)", "area": "area (cells²)",
                      "genus": "genus (holes)", "length": "largest principal length (cells)",
                      "flatness": "smallest / largest principal length", "elongation": "middle / largest principal length",
                      "sphericity": "sphericity"}[k], fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=8)
        ax.set_yticks([])
    axes.flat[0].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def curves_png(path, traces: dict, real_label: str):
    """Open faces after each move: median and quartiles over the games still open; and the
    share of games still open."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.2))
    for (lab, tr), col in zip(traces.items(), COLORS):
        col = COLORS[-1] if lab == real_label else col
        L = max(len(t) for t in tr)
        M = np.full((len(tr), L), np.nan)
        for i, t in enumerate(tr):
            M[i, :len(t)] = t
        x = np.arange(1, L + 1)
        alive = np.sum(~np.isnan(M), 0)
        keep = alive >= max(10, len(tr) // 20)
        with np.errstate(all="ignore"):
            q = np.nanpercentile(M[:, keep], [25, 50, 75], 0)
        a1.plot(x[keep], q[1], color=col, linewidth=2, label=lab)
        a1.fill_between(x[keep], q[0], q[2], color=col, alpha=0.12, linewidth=0)
        a2.plot(x, alive / len(tr), color=col, linewidth=2, label=lab)
    a1.set(xlabel="move", ylabel="open faces", title="open faces after each move (median, quartiles)")
    a2.set(xlabel="move", ylabel="share of games", title="games not yet closed")
    for a in (a1, a2):
        a.spines[["top", "right"]].set_visible(False)
    a1.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def size_png(path, pairs: dict):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5.2, 5))
    hi = 0
    for (lab, (req, got)), col in zip(pairs.items(), COLORS):
        ax.scatter(req, got, s=10, color=col, alpha=0.5, linewidths=0, label=lab)
        hi = max(hi, max(req), max(got))
    ax.plot([0, hi], [0, hi], color="#555", linewidth=1)
    ax.set(xlabel="cubes asked for", ylabel="cubes generated", title="size: asked for against generated")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--val", required=True)
    ap.add_argument("--train", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--setting", nargs=3, action="append", default=[], metavar=("LABEL", "MODEL", "MODE"))
    ap.add_argument("--shapes", type=int, default=500, help="samples per setting, and real shapes per set")
    ap.add_argument("--train-shapes", type=int, default=10000, help="training shapes searched for the nearest")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--batch", type=int, default=125)
    ap.add_argument("--max-moves", type=int, default=300)
    ap.add_argument("--gallery", type=int, default=24)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    dev = args.device if args.device != "auto" else ("mps" if torch.backends.mps.is_available() else "cpu")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    N = args.shapes
    val = D.load(args.val)
    dims = int(val["dims"])
    if D.count(val) < 3 * N:
        raise SystemExit(f"need {3 * N} validation shapes, have {D.count(val)}")
    t0 = time.time()

    real = real_stats(args.val, range(N))
    ref = real_stats(args.val, range(2 * N, 3 * N))
    asks = [D.game(val, i) for i in range(N, 2 * N)]
    train_items = real_stats(args.train, range(args.train_shapes), faces=False)
    print(f"real shapes measured ({len(real)} + {len(ref)}, {len(train_items)} training)  ({time.time() - t0:.0f} s)", flush=True)
    pts = lambda items: torch.as_tensor(np.stack([s["points"] for s in items if s.get("mesh")]), device=dev)   # noqa: E731
    R, T = pts(real), pts(train_items)

    real_label = "real (reference)"
    report = {"args": vars(args), "settings": []}
    groups, traces, sizes, nearest_all = {}, {}, {}, {}
    gen = torch.Generator().manual_seed(args.seed)
    for label, path, mode in args.setting:
        model = load(path, dev)
        t1 = time.time()
        games = []
        for s in range(0, N, args.batch):
            ask = asks[s:s + args.batch]
            kw = {}
            if mode == "given-start":
                kw["starts"] = np.array([a["cell"][0] for a in ask])
            elif mode == "size":
                kw["cond"] = {"size": torch.tensor([float(len(a["cell"])) for a in ask])}
            elif mode != "none":
                raise SystemExit(f"unknown mode {mode}")
            games += play_batch(model, len(ask), dims, temperature=args.temperature, generator=gen,
                                max_moves=args.max_moves, **kw)
        play_s = time.time() - t1
        items = []
        for j, g in enumerate(games):
            s = game_stats(g, [8, j])
            s["open_faces"] = open_faces(g.to_arrays())
            items.append(s)
        summ = summarize(label, items, real, R, T, dev)
        summ.update(mode=mode, model=path, play_seconds=play_s, temperature=args.temperature)
        if mode == "size":
            req = np.array([len(a["cell"]) for a in asks])
            got = np.array([s["cubes"] for s in items])
            rel = np.abs(got - req) / req
            big = req >= np.median(req)
            summ["size"] = {"median_relative_error": float(np.median(rel)), "within_10pct": float(np.mean(rel <= 0.1)),
                            "correlation": float(np.corrcoef(req, got)[0, 1]),
                            "median_ratio": float(np.median(got / req)),
                            "median_ratio_small_half": float(np.median(got[~big] / req[~big])),
                            "median_ratio_large_half": float(np.median(got[big] / req[big])),
                            "asked": req.tolist(), "generated": got.tolist()}
            sizes[label] = (req, got)
        nearest_all[label] = summ.pop("_nearest", np.array([]))
        report["settings"].append(summ)
        ok = [s for s in items if s.get("mesh")]
        groups[label] = {k: [s[k] for s in ok] for k in STATS}
        groups[label]["to_training"] = nearest_all[label]
        traces[label] = [s["open_faces"] for s in items]
        panels = {}
        for j, g in enumerate(games):
            if len(panels) >= args.gallery:
                break
            if items[j].get("mesh"):
                panels[f"{j}: {items[j]['cubes']} cubes"] = g.grid_values()
        save_png(out / f"gallery_{label.replace(' ', '_').replace(',', '')}.png", panels, cols=6)
        print(f"{label}: valid {summ['valid']:.0%} (closed {summ['closed']:.0%}, watertight {summ['watertight']:.0%}, "
              f"one piece {summ['one_piece']:.0%}), median {summ['median']['cubes']:.0f} cubes, holes {summ['holes']:.0%}, "
              f"1-NNA {summ.get('one_nna', float('nan')):.1%}, coverage {summ.get('coverage', float('nan')):.1%}, "
              f"MMD {summ.get('mmd', float('nan')):.3f}  (play {play_s:.0f} s, {time.time() - t0:.0f} s)", flush=True)

    summ = summarize(real_label, ref, real, R, T, dev)
    summ.update(mode="real shapes, validation [2N, 3N)")
    nearest_all[real_label] = summ.pop("_nearest", np.array([]))
    report["settings"].append(summ)
    ok = [s for s in ref if s.get("mesh")]
    groups[real_label] = {k: [s[k] for s in ok] for k in STATS}
    groups[real_label]["to_training"] = nearest_all[real_label]
    traces[real_label] = [s["open_faces"] for s in ref]
    real_ok = [s for s in real if s.get("mesh")]
    report["real_median"] = {k: float(np.median([s[k] for s in real_ok])) for k in STATS}
    report["real_holes"] = float(np.mean([s["genus"] >= 1 for s in real_ok]))
    save_png(out / "gallery_real.png",
             {f"{j}: {s['cubes']} cubes": B.Game.replay(D.game(val, j)).grid_values() for j, s in enumerate(real[:args.gallery])},
             cols=6)
    print(f"{real_label}: 1-NNA {summ['one_nna']:.1%}, coverage {summ['coverage']:.1%}, MMD {summ['mmd']:.3f}, "
          f"median {summ['median']['cubes']:.0f} cubes, holes {summ['holes']:.0%}", flush=True)

    hist_png(out / "measures.png", groups, real_label)
    curves_png(out / "open_faces.png", traces, real_label)
    if sizes:
        size_png(out / "size.png", sizes)
    report["seconds"] = time.time() - t0
    (out / "generation.json").write_text(json.dumps(report, indent=1, default=float))
    (out / "report.md").write_text(markdown(report))
    print(f"wrote {out}  ({time.time() - t0:.0f} s)")


def markdown(rep: dict) -> str:
    S = rep["settings"]
    pct = lambda x: f"{100 * x:.0f} %"                       # noqa: E731
    lines = ["| | " + " | ".join(s["label"] for s in S) + " |", "|---" * (len(S) + 1) + "|"]
    rows = [("valid (all below, and ≥ 2n cubes)", lambda s: pct(s["valid"])),
            ("closed", lambda s: pct(s["closed"])), ("watertight", lambda s: pct(s["watertight"])),
            ("one piece", lambda s: pct(s["one_piece"])),
            ("median cubes (real: %.0f)" % rep["real_median"]["cubes"], lambda s: f"{s['median']['cubes']:.0f}"),
            ("with a hole (real: %s)" % pct(rep["real_holes"]), lambda s: pct(s["holes"])),
            ("KS distance, cubes", lambda s: f"{s['ks']['cubes']:.2f}"),
            ("KS distance, volume", lambda s: f"{s['ks']['volume']:.2f}"),
            ("KS distance, sphericity", lambda s: f"{s['ks']['sphericity']:.2f}"),
            ("KS distance, flatness", lambda s: f"{s['ks']['flatness']:.2f}"),
            ("1-NNA (50 % best)", lambda s: f"{100 * s.get('one_nna', float('nan')):.1f} %"),
            ("coverage", lambda s: f"{100 * s.get('coverage', float('nan')):.1f} %"),
            ("MMD (cells)", lambda s: f"{s.get('mmd', float('nan')):.3f}"),
            ("to the nearest training shape, median (cells)", lambda s: f"{s['to_training']['median']:.3f}" if "to_training" in s else "")]
    for name, f in rows:
        lines.append(f"| {name} | " + " | ".join(f(s) for s in S) + " |")
    for s in S:
        if "size" in s:
            z = s["size"]
            lines.append(f"\n{s['label']}: cubes against those asked for: median relative error "
                         f"{100 * z['median_relative_error']:.0f} %, within 10 % {pct(z['within_10pct'])}, "
                         f"correlation {z['correlation']:.2f}; generated / asked for, median {z['median_ratio']:.2f} "
                         f"(the smaller half of the sizes {z['median_ratio_small_half']:.2f}, the larger "
                         f"{z['median_ratio_large_half']:.2f})")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
