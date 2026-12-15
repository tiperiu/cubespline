#!/usr/bin/env python3
"""
run_fits.py -- run every fit of the fit explorer: both methods, side by side.

    normals     code/grid_normals/grid_optimize.py  (with normals, commit 02487f7's method)
    positions   code/grid/grid_optimize.py          (positions only, the current method)

Targets: the 9 example functions and 11 example point clouds, and the Stanford bunny and
armadillo as clouds of 40000, 10000, 2500 and 625 points; 8^3 and 16^3 cells. Each: scalar and warp model, methods chamfer, logistic, es, grpo, all with
their default settings and seed 0. The scans' clouds are data/work/stanford/<shape>_<n>.xyz
(positions) and data/work/stanford/normals/<shape>_<n>.xyz (the same points with the scan
mesh's normals); the example clouds carry their normals in the file (the positions method
ignores them; sphere_medium_noisy and torus_medium_no_normals have none, so the normals
method estimates them).

Fits go to data/explorer/fits/<normals|positions>/<target>:<kind>:<dims>:<model>:<method>.json
(+ .log). Existing fits are skipped, so a stopped run can be started again. The jobs run
in parallel (--workers, one thread each), longest first.

    python code/explorer/run_fits.py                 # everything
    python code/explorer/run_fits.py --list          # the jobs still to run
    python code/explorer/run_fits.py --only bunny --only :16:
"""
import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "data" / "explorer" / "fits"
SCANS = REPO / "data" / "work" / "stanford"
PY = str(REPO / ".venv" / "bin" / "python") if (REPO / ".venv" / "bin" / "python").exists() else sys.executable
SCRIPT = {"normals": REPO / "code" / "grid_normals" / "grid_optimize.py",
          "positions": REPO / "code" / "grid" / "grid_optimize.py"}

FUNCTIONS = ("ellipsoid_flat ellipsoid_long ellipsoid_small sphere_large sphere_medium sphere_small "
             "torus_large_thin torus_medium torus_small").split()
CLOUDS = ("ellipsoid_flat ellipsoid_long ellipsoid_small sphere_large sphere_medium sphere_medium_noisy sphere_small "
          "torus_large_thin torus_medium torus_medium_no_normals torus_small").split()
SCAN_SHAPES, SCAN_SIZES = ("bunny", "armadillo"), (40000, 10000, 2500, 625)
MODELS = ("scalar", "warp")
METHODS = ("chamfer", "logistic", "es", "grpo")
VARIANTS = ("normals", "positions")


def targets():
    """(name, kind, dims) of every target."""
    for name in FUNCTIONS:
        yield name, "function", (8, 16)
    for name in CLOUDS:
        yield name, "points", (8, 16)
    for shape in SCAN_SHAPES:
        for n in SCAN_SIZES:
            yield f"{shape}_{n}", "scan", (8, 16)


def source_args(name, kind, variant):
    if kind == "function":
        return ["--function", name]
    if kind == "points":
        return ["--points", name]
    folder = SCANS / "normals" if variant == "normals" else SCANS
    return ["--points", str(folder / f"{name}.xyz")]


def jobs():
    for name, kind, dims_list in targets():
        for dims in dims_list:
            for model in MODELS:
                for method in METHODS:
                    for variant in VARIANTS:
                        key = f"{name}:{kind}:{dims}:{model}:{method}"
                        yield {"key": key, "variant": variant, "out": OUT / variant / f"{key}.json",
                               "args": source_args(name, kind, variant) + ["--dims", str(dims), "--model", model,
                                                                           "--method", method]}


def cost(job):
    """A rough estimate of the run time, to start the longest first."""
    _, kind, dims, model, method = job["key"].split(":")
    c = int(dims) ** 3 * (2.5 if model == "warp" else 1.0)
    c *= {"chamfer": 1.0, "grpo": 0.25, "es": 0.1, "logistic": 0.05}[method]
    return c * (1.5 if kind == "scan" else 1.0)


def run(job):
    job["out"].parent.mkdir(parents=True, exist_ok=True)
    log = job["out"].with_suffix(".log")
    tmp = job["out"].with_suffix(".part.json")
    cmd = [PY, str(SCRIPT[job["variant"]])] + job["args"] + ["--out", str(tmp)]
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1", PYTHONUNBUFFERED="1")
    t0 = time.time()
    with open(log, "w") as fh:
        fh.write(" ".join(cmd) + "\n")
        fh.flush()
        rc = subprocess.call(cmd, stdout=fh, stderr=subprocess.STDOUT, cwd=REPO, env=env)
    if rc == 0 and tmp.exists():
        tmp.replace(job["out"])                     # only complete fits get the final name
    return job, rc, time.time() - t0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--only", action="append", default=[], help="run only jobs whose variant/key contains this "
                    "(repeat: all must match)")
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()
    todo = [j for j in jobs() if not j["out"].exists()
            and all(s in f"{j['variant']}/{j['key']}" for s in args.only)]
    todo.sort(key=cost, reverse=True)
    if args.list:
        for j in todo:
            print(f"{j['variant']:9s} {j['key']}")
        print(f"{len(todo)} jobs")
        return
    print(f"{len(todo)} jobs, {args.workers} at a time", flush=True)
    t0, failed = time.time(), 0
    with ThreadPoolExecutor(args.workers) as pool:
        futures = [pool.submit(run, j) for j in todo]
        for i, fut in enumerate(as_completed(futures), 1):
            job, rc, dt = fut.result()
            failed += rc != 0
            print(f"[{i}/{len(todo)}] {job['variant']:9s} {job['key']:44s} {dt:7.0f} s"
                  f"{'' if rc == 0 else f'   FAILED ({rc}), see the log'}   ({(time.time() - t0) / 60:.0f} min)",
                  flush=True)
    print(f"done: {len(todo) - failed} fits, {failed} failed, {(time.time() - t0) / 60:.0f} min")


if __name__ == "__main__":
    main()
