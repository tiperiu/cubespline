"""
train.py -- train the GeomScrabble3D model, then let it play.

Many shapes (step 3): the games of a dataset (data.py: random shapes, rotated and moved):

    python code/geomscrabble3d/train.py --data data/geomscrabble3d/datasets/train8.npz \\
        --val data/geomscrabble3d/datasets/val8.npz --out data/geomscrabble3d/runs/shapes8 --hours 2

  Batches of --batch games of similar length; every --eval-every steps the loss on the
  first --val-games validation games (bits per free value), the best kept as model.pt.
  At the end evaluate.py runs on the validation set.

One shape (step 2): the games of some fits, trained until the model rebuilds them:

    python code/geomscrabble3d/train.py --fit data/explorer/fits/positions/torus_medium:function:8:scalar:chamfer.json \\
        --out data/geomscrabble3d/runs/one_torus

  Stops when every free value is the most likely level at --stop-after evaluations in a
  row; then plays from the same start cube and compares (one picture per fit).
  --symmetries (the 48 rotations / reflections), --random-starts.

Outputs in --out: model.pt, log.txt (one line per evaluation), result.json, pictures.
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from geomscrabble3d import board as B                                   # noqa: E402
from geomscrabble3d import clouds as C                                  # noqa: E402
from geomscrabble3d import data as D                                    # noqa: E402
from geomscrabble3d import tokens as K                                  # noqa: E402
from geomscrabble3d.model import Config, GeomScrabble, init_from, loss_and_stats, save   # noqa: E402
from geomscrabble3d.play import compare, play, save_png                 # noqa: E402


def pick_device(name: str) -> str:
    if name != "auto":
        return name
    return "mps" if torch.backends.mps.is_available() else "cpu"


def to_device(batch: dict, dev) -> dict:
    return {k: v.to(dev) for k, v in batch.items()}


def border_rule(G) -> bool:
    try:
        B.walk(B.snap(G), border=True)
        return True
    except ValueError:
        return False


class FitGames:
    """The games of a few fits (one-shape mode), with the augmentations asked for."""

    def __init__(self, grids: list, symmetries: bool, random_starts: bool, seed: int):
        self.grids = grids                       # [(name, G, border)]
        self.sym, self.starts = symmetries, random_starts
        self.rng = np.random.default_rng(seed)
        self.targets = [K.encode(G, border) for _, G, border in grids]
        self.fixed = [K.game_tokens(a) for a in self.targets]
        self.S = B.symmetries()

    def sample(self, batch: int) -> dict:
        if not (self.sym or self.starts):
            return K.collate([self.fixed[self.rng.integers(len(self.fixed))] for _ in range(batch)])
        out = []
        for _ in range(batch):
            _, G, border = self.grids[self.rng.integers(len(self.grids))]
            if self.sym:
                G = B.transform(G, *self.S[self.rng.integers(len(self.S))])
            out.append(K.game_tokens(K.encode(G, border, self.rng if self.starts else None)))
        return K.collate(out)

    def eval_batches(self, batch=64):
        yield K.collate(self.fixed)


class DataGames:
    """The games of a dataset; validation on the first `val_games` of another. With
    `cloud`, each game also gets a view of its shape's point cloud (clouds.random_view: a
    new one per training batch, fixed ones for validation)."""

    def __init__(self, train: dict, val: dict, batch: int, val_games: int, seed: int, cloud: bool = False):
        self.train, self.cloud, self.n = train, cloud, int(train["dims"])
        self.batches = D.Batches(train, batch, np.random.default_rng(seed))
        self.rng = np.random.default_rng([seed, 1])
        n = min(val_games, D.count(val))
        order = np.argsort(np.diff(val["offset"][:n + 1]), kind="stable")
        self.val = [K.game_tokens(D.game(val, int(i))) for i in order]
        if cloud:
            vr = np.random.default_rng([seed, 2])
            self.val_clouds = [C.random_view(val["points"][i].astype(float), vr) for i in order]

    def sample(self, batch: int) -> dict:
        idx = self.batches.indices()
        b = K.collate([K.game_tokens(D.game(self.train, int(i))) for i in idx])
        if self.cloud:
            b.update(C.cloud_batch([C.random_view(self.train["points"][i].astype(float), self.rng) for i in idx], self.n))
        return b

    def drop_condition(self, b: dict, p: float) -> dict:
        """Each game keeps its condition with probability 1 - p (otherwise the no-condition token)."""
        b["cond_use"] = torch.as_tensor(self.batches.rng.random(len(b["length"])) >= p)
        return b

    def eval_batches(self, batch=64):
        for i in range(0, len(self.val), batch):
            b = K.collate(self.val[i:i + batch])
            if self.cloud:
                b.update(C.cloud_batch(self.val_clouds[i:i + batch], self.n))
            yield b


@torch.no_grad()
def evaluate_loss(model, games, dev) -> dict:
    """Loss and accuracies over all evaluation games, weighted by their free values."""
    model.eval()
    tot = {"loss": 0.0, "level_acc": 0.0, "sign_acc": 0.0, "level_err": 0.0}
    start = {"start_loss": 0.0, "start_acc": 0.0}
    n = g = 0
    for b in games.eval_batches():
        _, st = loss_and_stats(model, to_device(b, dev))
        for k in tot:
            tot[k] += st[k] * st["free"]
        n += st["free"]
        if "start_loss" in st:
            for k in start:
                start[k] += st[k] * len(b["length"])
            g += len(b["length"])
    model.train()
    out = {k: v / n for k, v in tot.items()}
    out["bits"] = out["loss"] / math.log(2)
    if g:
        out.update({k: v / g for k, v in start.items()})
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--fit", nargs="+", help="one-shape mode: scalar grid fit files (.json)")
    src.add_argument("--data", help="many-shapes mode: a dataset of data.py (.npz)")
    ap.add_argument("--val", help="validation dataset (with --data)")
    ap.add_argument("--val-games", type=int, default=512)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--hours", type=float, default=None, help="stop after this long (with --data)")
    ap.add_argument("--batch", type=int, default=None, help="games per batch (default 1 with --fit, 32 with --data)")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--d", type=int, default=512)
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--cond", default="", choices=["", "none", "size", "cloud"],
                    help="condition tokens (with --data): none or size (with a start head), or a point cloud "
                         "(a dataset of clouds.py)")
    ap.add_argument("--cond-drop", type=float, default=0.15, help="share of games trained without their condition")
    ap.add_argument("--start-weight", type=float, default=1.0, help="weight of the start cube's loss")
    ap.add_argument("--init", help="start from this model.pt (weights whose names and shapes agree)")
    ap.add_argument("--symmetries", action="store_true")
    ap.add_argument("--random-starts", action="store_true")
    ap.add_argument("--eval-every", type=int, default=None, help="default 100 with --fit, 500 with --data")
    ap.add_argument("--stop-after", type=int, default=3)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    many = args.data is not None
    if many and not args.val:
        ap.error("--data needs --val")
    if args.cond and not many:
        ap.error("--cond needs --data")
    batch = args.batch or (32 if many else 1)
    eval_every = args.eval_every or (500 if many else 100)

    torch.manual_seed(args.seed)
    dev = pick_device(args.device)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if many:
        train, val = D.load(args.data), D.load(args.val)
        if args.cond == "cloud" and "points" not in train:
            ap.error("--cond cloud needs a dataset of clouds.py")
        games = DataGames(train, val, batch, args.val_games, args.seed, cloud=args.cond == "cloud")
        L = np.diff(train["offset"])
        what = (f"{D.count(train)} training shapes ({L.sum()} moves, {int((train['state'] != B.KNOWN).sum())} free values), "
                f"{len(games.val)} validation games")
    else:
        grids = []
        for f in args.fit:
            G = B.fit_values(f)
            grids.append((Path(f).stem, G, border_rule(G)))
        games = FitGames(grids, args.symmetries, args.random_starts, args.seed)
        what = f"{len(grids)} grid(s): " + ", ".join(
            f"{n} ({len(a['cell'])} cubes, {int((a['state'] != B.KNOWN).sum())} free values, border {'yes' if b else 'no'})"
            for (n, _, b), a in zip(grids, games.targets))
    cfg = Config(d=args.d, layers=args.layers, heads=args.heads, dropout=args.dropout, cond=args.cond,
                 dims=int(train["dims"]) if many else 8)
    model = GeomScrabble(cfg)
    if args.init:
        left = init_from(model, args.init)
        print(f"started from {args.init}; new: {', '.join(left) or 'nothing'}")
    model = model.to(dev)
    n_par = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / args.warmup) * (
        0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(s, args.steps) / args.steps))))
    head = (f"{what}\nmodel: {n_par / 1e6:.1f} M parameters, {cfg.to_dict()}, device {dev}\n"
            f"training: {dict(vars(args), batch=batch, eval_every=eval_every)}")
    print(head, flush=True)
    log = open(out / "log.txt", "w")
    log.write(head + "\n")
    t0, best, in_a_row, step, history = time.time(), float("inf"), 0, 0, []
    extra = {"args": vars(args), "fits": args.fit, "data": args.data, "val": args.val}
    model.train()
    for step in range(1, args.steps + 1):
        b = games.sample(batch)
        if args.cond in ("none", "size"):
            b = games.drop_condition(b, args.cond_drop)
        loss, st = loss_and_stats(model, to_device(b, dev), args.start_weight)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        over = args.hours is not None and time.time() - t0 > 3600 * args.hours
        if step % eval_every == 0 or step == args.steps or over:
            ev = evaluate_loss(model, games, dev)
            history.append(dict(ev, step=step, seconds=time.time() - t0, train_loss=st["loss"]))
            line = (f"step {step:6d}  train loss {st['loss']:.4f}  eval loss {ev['loss']:.4f} ({ev['bits']:.3f} bits/value)  "
                    f"level acc {ev['level_acc']:.4f}  sign acc {ev['sign_acc']:.4f}  level err {ev['level_err']:.3f}  "
                    f"lr {sched.get_last_lr()[0]:.2e}  {time.time() - t0:.0f} s")
            if "start_loss" in ev:
                line += f"  start loss {ev['start_loss']:.3f} (acc {ev['start_acc']:.3f})"
            print(line, flush=True)
            log.write(line + "\n")
            log.flush()
            if many:
                if ev["loss"] < best:
                    best = ev["loss"]
                    save(model, out / "model.pt", dict(extra, step=step, eval=ev))
            else:
                in_a_row = in_a_row + 1 if ev["level_acc"] == 1.0 else 0
                if in_a_row >= args.stop_after:
                    break
            if over:
                break
    train_time = time.time() - t0
    if not many:
        save(model, out / "model.pt", dict(extra, step=step))
    result = {"parameters": n_par, "steps": step, "train_seconds": train_time, "history": history,
              "fits": args.fit, "data": args.data, "val": args.val}

    if many:
        (out / "result.json").write_text(json.dumps(result, indent=1))
        log.close()
        if args.cond == "cloud":
            print(f"wrote {out}; measure it with cloud_eval.py")
            return
        from geomscrabble3d.evaluate import main as evaluate_main
        evaluate_main([str(out), "--val", args.val, "--device", dev])
        return

    result["games"] = {}
    for (name, G, border), target in zip(games.grids, games.targets):
        t1 = time.time()
        game = play(model, G.shape[0] - 1, target["cell"][0], border)
        c = compare(game, target, G)
        c["play_seconds"] = time.time() - t1
        result["games"][name] = c
        line = (f"{name}: played {c['moves']} moves (target {c['target_moves']}), {c['same_moves']} the same, "
                f"{c['same_levels']} of {c['free_values']} free values the same level, identical {c['identical']}, "
                f"closed {c['closed']}")
        if "to_original" in c:
            line += (f"; surface to the original: RMS {c['to_original']['rms']:.4f} cells (max {c['to_original']['max']:.3f}), "
                     f"the quantized target alone {c['target_to_original']['rms']:.4f}")
        print(line)
        log.write(line + "\n")
        grids_png = {"original": B.snap(G) / target["scale"], "target (256 levels)": B.Game.replay(target).grid_values()}
        try:
            grids_png["played by the model"] = game.grid_values()
        except ValueError:
            pass
        save_png(out / f"{name.replace(':', '_')}.png", grids_png)
    (out / "result.json").write_text(json.dumps(result, indent=1))
    log.close()
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
