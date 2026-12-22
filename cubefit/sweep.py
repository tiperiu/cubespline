#!/usr/bin/env python3
"""
sweep.py -- run fit.py over a grid of options on one input, each run in its own process
with a time limit, and keep what each run did: its status (done / timeout / error), its
time and the stages it reached. The page (sweep_page.py) measures the runs and shows them.

Axes are name=value,value,... ; every combination is one run. Known names:
    inside   rays | flood | winding | winding-file   (winding-file: --winding-orientation file)
    drop     on | off                               (--drop-internal)
    normals  on | off
    hier     on | off                               (--hierarchical)
    count    none | large | all                     (--count-pieces; not given: fit.py's default, written
                                                     down. Runs made before 2026-12-22 without it used all)
    offset   0 | 0.5 ...                            (--grid-offset, in cells; runs without it used 0)
    model, res, method                              (as fit.py)
    any other fit.py option, e.g. iters=300,600     (--iters 300)

Runs go smallest resolution first; a run that has a status file is skipped (--redo runs it
again), so a stopped sweep continues where it was. Several sweep.py can work on one folder at
once: a run in progress has a lock file (runs/<run>.running, with its process id) and the
others skip it. Output in --out:
    fits/<run>.field.npz, .obj, .json     fit.py's files
    logs/<run>.log                        fit.py's output
    runs/<run>.json                       {config, args, status, seconds, stage, ...}
    sweep.json                            the inputs and every axis seen so far

    python cubefit/sweep.py cubefit/data/rover.obj --out data/cubefit_sweep/rover \\
        --axis inside=rays,flood,winding,winding-file --axis drop=off,on --axis normals=off,on \\
        --axis model=scalar,warp --axis res=16,32,64 --workers 5
    python cubefit/sweep_page.py data/cubefit_sweep/rover
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
FIT = HERE / "fit.py"
STAGE = re.compile(r"^\[\s*([\d.]+)s\] (.*)$")
ORDER = ["inside", "drop", "normals", "model", "res", "offset", "hier", "method", "count"]


def fit_args(config: dict) -> list:
    """fit.py arguments for one combination."""
    a = []
    for k, v in config.items():
        if k == "inside":
            a += ["--inside", "winding", "--winding-orientation", "file"] if v == "winding-file" else ["--inside", v]
        elif k == "count":
            a += ["--count-pieces", v]
        elif k == "offset":
            a += ["--grid-offset", v]
        elif k in ("drop", "normals", "hier"):
            flag = {"drop": "drop-internal", "normals": "normals", "hier": "hierarchical"}[k]
            a += [f"--{flag}" if v == "on" else f"--no-{flag}"]
        else:
            a += [f"--{k.replace('_', '-')}", str(v)]
    return a


def run_id(config: dict) -> str:
    return "__".join(f"{k}-{v}" for k, v in config.items())


def stages(log_text: str) -> list:
    """[(seconds, stage)] from fit.py's '[   12.3s] stage' lines."""
    out = []
    for line in log_text.splitlines():
        m = STAGE.match(line)
        if m:
            out.append((float(m.group(1)), m.group(2)))
    return out


def limit_for(config: dict, limits: dict) -> float:
    return float(limits.get(str(config.get("res", "")), limits["default"]))


def _running_elsewhere(out: Path, rid: str) -> bool:
    """A run another sweep.py is doing right now (its lock file names a live process)."""
    lk = out / "runs" / f"{rid}.running"
    if not lk.exists():
        return False
    try:
        os.kill(int(lk.read_text().split()[0]), 0)
        return True
    except (ValueError, IndexError, ProcessLookupError, PermissionError):
        return False


def run_one(inputs, config, out: Path, limit: float, threads: int, lock, done_count, total, t_start):
    rid = run_id(config)
    lk = out / "runs" / f"{rid}.running"
    with lock:
        if _running_elsewhere(out, rid) or (out / "runs" / f"{rid}.json").exists():
            done_count[0] += 1
            print(f"[{done_count[0]}/{total}] skipped (run elsewhere)  {rid}", flush=True)
            return None
        lk.write_text(f"{os.getpid()}\n")
    try:
        return _run(inputs, config, rid, out, limit, threads, lock, done_count, total, t_start)
    finally:
        lk.unlink(missing_ok=True)


def _run(inputs, config, rid, out: Path, limit: float, threads: int, lock, done_count, total, t_start):
    log_path = out / "logs" / f"{rid}.log"
    args = [sys.executable, str(FIT), *map(str, inputs), *fit_args(config), "--out", str(out / "fits"), "--name", rid]
    env = dict(os.environ, OMP_NUM_THREADS=str(threads), PYTHONUNBUFFERED="1")
    t0 = time.time()
    with open(log_path, "w") as log:
        proc = subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT, cwd=REPO, env=env, start_new_session=True)
        try:
            code = proc.wait(timeout=limit)
            status = "done" if code == 0 else "error"
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
            code, status = None, "timeout"
    seconds = time.time() - t0
    text = log_path.read_text(errors="replace")
    st = stages(text)
    rec = {"id": rid, "config": config, "args": args[2:], "status": status, "returncode": code, "seconds": seconds,
           "limit": limit, "stages": st, "stage": st[-1][1] if st else None,
           "tail": text.splitlines()[-25:] if status != "done" else None,
           "finished": time.strftime("%Y-%m-%d %H:%M:%S")}
    (out / "runs" / f"{rid}.json").write_text(json.dumps(rec, indent=1))
    with lock:
        done_count[0] += 1
        el = time.time() - t_start
        print(f"[{done_count[0]}/{total}] {status:7s} {seconds:6.0f}s  {rid}   ({el / 60:.0f} min so far)", flush=True)
    return rec


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", help="OBJ files (one shape)")
    ap.add_argument("--out", required=True, help="sweep folder")
    ap.add_argument("--axis", action="append", default=[], help="name=value,value,... (repeat)")
    ap.add_argument("--workers", type=int, default=4, help="runs at the same time [4]")
    ap.add_argument("--threads", type=int, default=2, help="CPU threads per run [2]")
    ap.add_argument("--limit", default="16=20,32=45,64=90,128=180,default=60",
                    help="time limit in minutes per resolution [16=20,32=45,64=90,128=180,default=60]")
    ap.add_argument("--redo", action="store_true", help="run again what has a status file")
    ap.add_argument("--dry-run", action="store_true", help="list the runs only")
    a = ap.parse_args()

    axes = {}
    for spec in a.axis:
        k, _, vals = spec.partition("=")
        axes[k.strip()] = [v.strip() for v in vals.split(",") if v.strip()]
    if "count" not in axes:                                   # its default changed once: always name it
        sys.path.insert(0, str(REPO))
        from cubefit.pipeline import FitOptions
        axes["count"] = [FitOptions().count_pieces]
    keys = sorted(axes, key=lambda k: (ORDER.index(k) if k in ORDER else len(ORDER), k))
    configs = [dict(zip(keys, vals)) for vals in itertools.product(*(axes[k] for k in keys))]
    res_of = lambda c: int(c.get("res", 32))                                   # noqa: E731
    configs.sort(key=res_of)
    limits = {k: float(v) * 60 for k, v in (p.split("=") for p in a.limit.split(","))}

    out = Path(a.out).resolve()
    for d in ("fits", "logs", "runs"):
        (out / d).mkdir(parents=True, exist_ok=True)
    meta_path = out / "sweep.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {"inputs": [], "axes": {}, "commands": []}
    meta["inputs"] = [str(Path(p).resolve()) for p in a.inputs]
    for k in keys:
        meta["axes"][k] = list(dict.fromkeys(meta["axes"].get(k, []) + axes[k]))
    meta["commands"].append(" ".join(sys.argv))
    meta_path.write_text(json.dumps(meta, indent=1))

    todo = [c for c in configs if (a.redo or not (out / "runs" / f"{run_id(c)}.json").exists())
            and not _running_elsewhere(out, run_id(c))]
    print(f"{len(configs)} combinations, {len(configs) - len(todo)} already run, {len(todo)} to run "
          f"({a.workers} at a time, {a.threads} threads each)", flush=True)
    if a.dry_run:
        for c in todo:
            print(" ", run_id(c), " ".join(fit_args(c)))
        return
    lock, count, t_start = threading.Lock(), [0], time.time()
    with ThreadPoolExecutor(a.workers) as ex:
        futs = [ex.submit(run_one, a.inputs, c, out, limit_for(c, limits), a.threads, lock, count, len(todo), t_start)
                for c in todo]
        recs = [r for r in (f.result() for f in futs) if r]
    by = {s: sum(r["status"] == s for r in recs) for s in ("done", "timeout", "error")}
    print(f"finished in {(time.time() - t_start) / 60:.0f} min: {by}", flush=True)


if __name__ == "__main__":
    main()
