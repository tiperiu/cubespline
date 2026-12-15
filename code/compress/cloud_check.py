"""
cloud_check.py -- does coding change the error against the target?

    python code/compress/cloud_check.py [--limit 0.02] [--out data/compression]

For each fit in the results of grid_video.py: the smallest coded file (plain, no stored
signs) whose surface stays within --limit cells RMS of the original surface and is
watertight is coded again, decoded, and evaluated against the target with
grid_optimize.evaluate (depth 3), next to the original fit. Writes cloud_check.json.
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_CODE = str(_Path(__file__).resolve().parents[1])
if _CODE not in _sys.path:
    _sys.path.insert(0, _CODE)

import argparse
import functools
import json
import tempfile
from pathlib import Path

import numpy as np
import torch

import grid.grid_optimize as GO
from compress.grid_video import (FORMAT, Reference, band, dequantize, encode_decode, from_frames, from_volumes,
                                 quantize, to_frames, volumes)
from core.geometry import point_mesh_dist2
from core.paths import DATA, REPO

KEYS = ("rms", "rms_in_cells", "rms_floor", "surface_pieces", "watertight")


def decode_like(model, p, row, depth=2):
    """The parameters after coding as in `row` (band, ranges and codec of grid_video.run_fit)."""
    ref = Reference(model, p, depth)
    b = band(model, p, ref)
    vols = volumes(model, b["q"])
    rng = {"G": b["T"], **({"D": max(float(np.abs(vols["D"]).max()), 1e-12)} if "D" in vols else {})}
    dec = {}
    with tempfile.TemporaryDirectory() as d:
        for k, v in vols.items():
            fr = to_frames(quantize(v, rng[k], row["bits"]), row["axis"], row["layout"])
            dq, _, _ = encode_decode(fr, row["codec"], row["bits"], row["q"], Path(d) / f"{k}.{FORMAT[row['codec']]}")
            dec[k] = dequantize(from_frames(dq, v.shape, row["axis"], row["layout"]), rng[k], row["bits"])
    return from_volumes(model, dec)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--limit", type=float, default=0.02, help="largest RMS surface change, in cells")
    ap.add_argument("--out", default=str(DATA / "compression"), help="the folder grid_video.py wrote")
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    GO.point_mesh_dist2 = functools.partial(point_mesh_dist2, chunk=512)   # bounded memory at depth 3
    out = []
    for f in sorted(Path(args.out).glob("*/results.json")):
        res = json.load(open(f))
        info, rows = res["info"], res["rows"]
        cand = [r for r in rows if "codec" in r and not r.get("signs") and r.get("rms_cells", 9) <= args.limit
                and r.get("watertight")]
        if not cand:
            continue
        best = min(cand, key=lambda r: r["bytes"])
        path = Path(info["fit"]) if Path(info["fit"]).is_absolute() else REPO / info["fit"]
        fit = GO.load_fit(path)
        if fit["target"] is None:
            print(f"{info['name']}: target not found, skipped")
            continue
        model, p = fit["model"], fit["params"]
        q = decode_like(model, p, best)
        e0 = GO.evaluate(model, p, fit["target"], depth=3)
        e1 = GO.evaluate(model, q, fit["target"], depth=3)
        row = {"name": info["name"], "method": f"{best['codec']} {best['bits']}b q{best['q']}", "bytes": best["bytes"],
               "change_rms_cells": best["rms_cells"], "orig": {k: e0[k] for k in KEYS},
               "decoded": {k: e1[k] for k in KEYS}}
        print(f"{info['name']}: {row['method']} {row['bytes']} B, change {best['rms_cells']:.4f} cells; "
              f"RMS to target {e0['rms_in_cells']:.4f} -> {e1['rms_in_cells']:.4f} cells, "
              f"pieces {e0['surface_pieces']} -> {e1['surface_pieces']}", flush=True)
        out.append(row)
    with open(Path(args.out) / "cloud_check.json", "w") as fh:
        json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main()
