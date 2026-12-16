"""
cubefit -- fit a cubespline grid (scalar or warp) to OBJ triangle soups or point clouds,
save the field and its mesh, and look at them (README.md in this folder).

It uses the project's code in ../code (grid, grid_normals, core, optimization) and does
not copy it. Importing this package puts ../code on sys.path.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent            # .../cubespline/cubefit
PROJECT = ROOT.parent                              # .../cubespline
CODE = PROJECT / "code"
DATA = ROOT / "data"                               # test inputs
RESULTS = ROOT / "results"                         # default output folder

for _p in (str(CODE), str(PROJECT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
