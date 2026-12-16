"""
evaluate.py -- measure a GeomScrabble3D model on a validation set of random shapes.

    python code/geomscrabble3d/evaluate.py data/geomscrabble3d/runs/shapes8 --val data/geomscrabble3d/datasets/val8.npz

  bits         teacher forcing on every validation game: bits per free value (cross-entropy
               / ln 2), bits per shape, level and sign accuracy; against the levels'
               frequencies in the training set (no context) and 8 bits (the raw levels)
  completion   the first --given of a game is placed as recorded, the model plays the rest
               (the most likely level): closed, the same as the target, distance between
               the surfaces in cells
  samples      the model plays from the start cube of a validation game alone, sampling
               with --temperature: closed, cubes, mesh pieces, watertight
Writes eval.json, completions.png and samples.png in the run folder.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.geometry import count_pieces                      # noqa: E402
from geomscrabble3d import board as B                        # noqa: E402
from geomscrabble3d import data as D                         # noqa: E402
from geomscrabble3d import tokens as K                       # noqa: E402
from geomscrabble3d.model import load                        # noqa: E402
from geomscrabble3d.play import compare, play, save_png      # noqa: E402
from grid.grid import Grid                                   # noqa: E402
from grid.grid_marching import mesh_check                    # noqa: E402


@torch.no_grad()
def bits(model, val: dict, dev, batch: int = 64, cond: bool = True) -> dict:
    """Teacher-forced bits per free value and per shape over all validation games (for a
    model with conditions: with each game's condition, or with none)."""
    order = np.argsort(np.diff(val["offset"]), kind="stable")
    per_game = np.zeros(D.count(val))
    n_free = np.zeros(D.count(val), np.int64)
    right = signs = 0
    for s in range(0, len(order), batch):
        idx = order[s:s + batch]
        b = {k: v.to(dev) for k, v in K.collate([K.game_tokens(D.game(val, int(i))) for i in idx]).items()}
        b["cond_use"] = torch.full((len(idx),), cond, device=dev)
        logits = model(b)
        free = b["state"] != B.KNOWN
        ce = F.cross_entropy(logits[free], b["target"][free], reduction="none") / math.log(2)
        g = torch.arange(len(idx), device=dev)[:, None, None].expand(free.shape)[free]
        per_game[idx] = torch.bincount(g, ce, minlength=len(idx)).cpu().numpy()
        n_free[idx] = torch.bincount(g, minlength=len(idx)).cpu().numpy()
        pred, tgt = logits[free].argmax(-1), b["target"][free]
        right += int((pred == tgt).sum())
        signs += int(((pred >= K.LEVELS // 2) == (tgt >= K.LEVELS // 2)).sum())
    total = int(n_free.sum())
    return {"bits_per_value": float(per_game.sum() / total), "bits_per_shape": float(per_game.mean()),
            "level_acc": right / total, "sign_acc": signs / total, "free_values": total,
            "free_per_shape": float(n_free.mean())}


def marginal_bits(train: dict, val: dict) -> float:
    """Bits per free value of the validation levels under the training levels' frequencies."""
    c = np.bincount(train["level"][train["state"] != B.KNOWN].ravel(), minlength=K.LEVELS) + 1.0
    p = c / c.sum()
    v = val["level"][val["state"] != B.KNOWN].ravel()
    return float(-np.log2(p[v]).mean())


def surface_stats(game: B.Game) -> dict:
    out = {"moves": len(game.moves), "closed": game.closed}
    try:
        G = game.grid_values()
    except ValueError:
        return dict(out, consistent=False)
    V, Fc = B.mesh(G, 2)
    chk = mesh_check(V, Fc, Grid.cube(game.dims))
    return dict(out, consistent=True, pieces=count_pieces(Fc) if len(Fc) else 0,
                watertight=bool(chk["ok"] and chk["boundary_edges"] == 0))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("run", help="run folder (model.pt)")
    ap.add_argument("--val", required=True)
    ap.add_argument("--games", type=int, default=32, help="completions")
    ap.add_argument("--given", type=float, default=0.5, help="part of each game given before the model plays")
    ap.add_argument("--samples", type=int, default=32)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--max-moves", type=int, default=300)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    dev = args.device if args.device != "auto" else ("mps" if torch.backends.mps.is_available() else "cpu")
    run = Path(args.run)
    model = load(run / "model.pt", dev)
    val = D.load(args.val)
    dims = int(val["dims"])
    rng = np.random.default_rng(args.seed)
    res = {"val": args.val, "model": str(run / "model.pt")}
    t0 = time.time()

    res["bits"] = bits(model, val, dev)
    try:
        train_path = json.loads((run / "result.json").read_text()).get("data")
        res["bits"]["marginal_bits_per_value"] = marginal_bits(D.load(train_path), val) if train_path else None
    except FileNotFoundError:
        res["bits"]["marginal_bits_per_value"] = None
    b = res["bits"]
    print(f"bits: {b['bits_per_value']:.3f} per free value (levels' frequencies alone {b['marginal_bits_per_value'] or float('nan'):.3f}, "
          f"raw 8), {b['bits_per_shape']:.0f} per shape ({b['free_per_shape']:.0f} free values); level acc {b['level_acc']:.3f}, "
          f"sign acc {b['sign_acc']:.4f}  ({time.time() - t0:.0f} s)", flush=True)
    if model.cfg.cond == "size":
        res["bits_without_condition"] = bits(model, val, dev, cond=False)
        print(f"bits without the condition: {res['bits_without_condition']['bits_per_value']:.3f} per free value, "
              f"{res['bits_without_condition']['bits_per_shape']:.0f} per shape", flush=True)

    picks = rng.choice(D.count(val), size=min(args.games, D.count(val)), replace=False)
    comp, panels = [], {}
    for j, i in enumerate(picks):
        target = D.game(val, int(i))
        given = int(args.given * len(target["cell"]))
        cond = {"size": [len(target["cell"])]} if model.cfg.cond == "size" else None
        game = play(model, dims, target["cell"][0], prefix=target, given=given, max_moves=args.max_moves, cond=cond)
        c = compare(game, target)
        c["given"] = given
        comp.append(c)
        if j < 6:
            panels[f"target {j}"] = B.Game.replay(target).grid_values()
            if "grid" not in c:
                panels[f"completed {j}"] = game.grid_values()
    res["completion"] = {
        "games": len(comp), "given": args.given,
        "closed": float(np.mean([c["closed"] for c in comp])),
        "identical": float(np.mean([c["identical"] for c in comp])),
        "same_moves": float(np.mean([c["moves"] == c["target_moves"] for c in comp])),
        "surface_rms_cells_median": float(np.median([c["to_target"]["rms"] for c in comp if "to_target" in c] or [np.nan])),
        "surface_rms_cells_mean": float(np.mean([c["to_target"]["rms"] for c in comp if "to_target" in c] or [np.nan])),
        "per_game": comp}
    r = res["completion"]
    print(f"completion ({args.given:.0%} given, {len(comp)} games): closed {r['closed']:.0%}, identical {r['identical']:.0%}, "
          f"same number of moves {r['same_moves']:.0%}, surface to the target median {r['surface_rms_cells_median']:.3f} cells "
          f"(mean {r['surface_rms_cells_mean']:.3f})  ({time.time() - t0:.0f} s)", flush=True)
    save_png(run / "completions.png", panels, cols=4)

    gen = torch.Generator().manual_seed(args.seed)
    samples, panels = [], {}
    for j, i in enumerate(rng.choice(D.count(val), size=args.samples, replace=False)):
        start = D.game(val, int(i))["cell"][0]
        game = play(model, dims, start, temperature=args.temperature, generator=gen, max_moves=args.max_moves)
        s = surface_stats(game)
        samples.append(s)
        if j < 12 and s.get("consistent"):
            panels[f"sample {j}: {s['moves']} cubes"] = game.grid_values()
    ok = [s for s in samples if s.get("consistent")]
    res["samples"] = {
        "samples": len(samples), "temperature": args.temperature,
        "closed": float(np.mean([s["closed"] for s in samples])),
        "consistent": len(ok) / len(samples),
        "one_piece": float(np.mean([s["pieces"] == 1 for s in ok])) if ok else 0.0,
        "watertight": float(np.mean([s["watertight"] for s in ok])) if ok else 0.0,
        "cubes_median": float(np.median([s["moves"] for s in samples])),
        "per_sample": samples}
    r = res["samples"]
    print(f"samples (temperature {args.temperature}, {len(samples)}): closed {r['closed']:.0%}, consistent {r['consistent']:.0%}, "
          f"one piece {r['one_piece']:.0%}, watertight {r['watertight']:.0%}, median {r['cubes_median']:.0f} cubes  "
          f"({time.time() - t0:.0f} s)", flush=True)
    save_png(run / "samples.png", panels, cols=6)
    (run / "eval.json").write_text(json.dumps(res, indent=1, default=float))
    print(f"wrote {run / 'eval.json'}, completions.png, samples.png")


if __name__ == "__main__":
    main()
