"""
report.py -- tables from the results of grid_video.py.

    python code/compress/report.py [data/compression] > data/compression/summary.md

For each way of storing a fit (codec, bit depth, layout, band or not, signs or not):
the smallest file whose surface stays within a given RMS distance of the original
surface (and is watertight). The number of surface pieces is shown next to it rather
than required: the pieces a codec adds are tiny (one vertex's neighbourhood, where a
face with alternating corner signs connects the other way) and are not fixed by
storing the signs.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

LIMITS = (0.01, 0.02, 0.05)          # RMS surface change, in cells


def method(r) -> str:
    return _method(r) + (" + signs" if r.get("signs") else "")


def _method(r) -> str:
    if "codec" in r:
        extra = "" if r["band"] else " no band"
        extra += "" if r["layout"] == "video" else f" {r['layout']}"
        extra += "" if r["axis"] == "z" else f" axis {r['axis']}"
        return f"{r['codec']} {r['bits']}b{extra}"
    if r["kind"] == "quantized+xz":
        return f"quantized {r['bits']}b + xz/zstd{'' if r['band'] else ' no band'}"
    return r["kind"]


def best_under(rows, limit):
    good = [r for r in rows if "rms_cells" in r and r["rms_cells"] <= limit and r.get("watertight")]
    return min(good, key=lambda r: r["bytes"]) if good else None


def table(results, limit):
    """{method: {fit name: best row or None}}"""
    out = defaultdict(dict)
    for res in results:
        groups = defaultdict(list)
        for r in res["rows"]:
            if "rms_cells" in r:
                groups[method(r)].append(r)
        for m, rs in groups.items():
            out[m][res["info"]["name"]] = best_under(rs, limit)
    return out


def short(name):
    return name.replace(":chamfer", "").replace(":32", "")


def main():
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "data/compression")
    results = [json.load(open(f)) for f in sorted(root.glob("*/results.json"))]
    print("# Grid fits as video\n")
    print("| fit | values | faces (depth 2) | pieces | band G | band D | T / max abs G | exact | fit RMS (cells) "
          "| float32 | float32 + xz/zstd | band, float32 + xz/zstd | signs |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for res in results:
        i, rows = res["info"], res["rows"]
        by = {r.get("kind"): r for r in rows if "kind" in r and "bits" not in r}
        fe = (i.get("fit_error") or {}).get("rms_in_cells")
        bd = "" if i["band_D"] is None else f"{100 * i['band_D']:.0f} %"
        print(f"| {short(i['name'])} | {i['values']} | {i['faces']} | {by['band float32+xz']['pieces']} | "
              f"{100 * i['band_G']:.0f} % | {bd} | {i['T']:.3f} / {i['max_abs_G']:.2f} | {i['band_exact']} | {fe:.3f} | "
              f"{by['float32']['bytes']} | {by['float32+xz']['bytes']} | {by['band float32+xz']['bytes']} | "
              f"{i.get('sign_bytes', '')} |")

    for kind in ("scalar", "warp"):
        sub = [r for r in results if r["info"]["model"] == kind]
        names = [r["info"]["name"] for r in sub]
        print(f"\n## {kind}: geometric mean of the smallest file over the {len(names)} fits, bytes "
              f"(how many fits reach the limit)\n")
        print("| method | " + " | ".join(f"RMS <= {x} cells" for x in LIMITS) + " |")
        print("|---|" + "---|" * len(LIMITS))
        tabs = [table(sub, x) for x in LIMITS]
        methods = sorted(tabs[1], key=lambda m: _gm(tabs[1][m], names)[0])
        for m in methods:
            cells = []
            for t in tabs:
                g, n = _gm(t.get(m, {}), names)
                cells.append("-" if n == 0 else f"{g:.0f} ({n})" if n == len(names) else f"({n})")
            print(f"| {m} | " + " | ".join(cells) + " |")

    limit = 0.02
    print(f"\n## Each fit: smallest file with RMS <= {limit} cells: bytes, q, pieces (original pieces in the first table)\n")
    tab = table(results, limit)
    names = [r["info"]["name"] for r in results]
    keep = [m for m in tab if "signs" not in m and "axis" not in m]
    keep.sort(key=lambda m: _gm(tab[m], names)[0])
    print("| method | " + " | ".join(short(n) for n in names) + " |")
    print("|---|" + "---|" * len(names))
    for m in keep:
        cells = []
        for n in names:
            b = tab[m].get(n)
            cells.append("-" if b is None else f"{b['bytes']}" + (f" q{b['q']}" if "q" in b else "") + f" ({b['pieces']})")
        print(f"| {m} | " + " | ".join(cells) + " |")

    print("\n## Every run\n")
    print("| fit | method | q | bytes | RMS (cells) | max (cells) | pieces | watertight | flipped signs |")
    print("|---|---|---|---|---|---|---|---|---|")
    for res in results:
        for r in res["rows"]:
            if "rms_cells" in r or r.get("empty"):
                print(f"| {short(res['info']['name'])} | {method(r)} | {r.get('q', '')} | {r['bytes']} | "
                      f"{r.get('rms_cells', float('nan')):.5f} | {r.get('max_cells', float('nan')):.4f} | "
                      f"{r.get('pieces')} | {r.get('watertight')} | {r.get('flipped', '')} |")


def _gm(row_by_fit, names):
    """(geometric mean of the bytes, number of fits) over the fits that reach the limit;
    sorts methods that miss fits last."""
    v = [row_by_fit[n]["bytes"] for n in names if row_by_fit.get(n)]
    if not v:
        return float("inf"), 0
    g = float(np.exp(np.mean(np.log(v))))
    return (g if len(v) == len(names) else 1e12 + g), len(v)


if __name__ == "__main__":
    main()
