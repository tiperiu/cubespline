# cubespline: notes for Claude Code

Research code: trilinear cubes ("cube spline"), iso-surface extraction with subdivided
marching cubes, and optimizing the stored values so the surface matches a target.
`README.md` is the full documentation (models, optimizers, options, results tables);
read the relevant section before changing a part of the code.

## Layout and running

- `code/core` (single cube: `cube.py`, `marching.py`, `box.py`, `geometry.py`, `paths.py`),
  `code/optimization` (single-cube optimizers), `code/grid` (grids of cubes, positions only),
  `code/grid_normals` (the grid fit with normals, kept apart: see Decisions), `code/explorer`
  (runs both grid methods on every target, `run_fits.py`, and builds the fit explorer page,
  `build_page.py` + `page.html`), `code/geomscrabble3d` (GeomScrabble3D, a grid surface built
  one cube at a time by a small transformer: `board.py` the game, `tokens.py` levels and tokens,
  `model.py` the transformer, `play.py` the model playing, `shapes.py` random shapes (rotated,
  shifted), `data.py` datasets, `train.py`, `evaluate.py`, `generation.py` the generation report, `clouds.py` +
  `cloud_eval.py` from point clouds; `fitted.py` training grids fitted, not sampled (pilot);
  README "GeomScrabble3D"),
  `cubefit/` (the application, own README: OBJ soups / clouds -> field `.field.npz` + mesh, `fit.py` command line,
  `viewer.py` Polyscope viewer of the whole grid, test inputs in `cubefit/data`, results in `cubefit/results`
  (git-ignored); `sweep.py` runs fit.py over combinations of options (own processes, time limits) and
  `sweep_page.py` measures them against the true shape and builds one HTML page (sweeps in
  `data/cubefit_sweep/<input>/`, page `<input>_sweep.html`); it imports `code/grid` and `code/grid_normals`,
  never copies them),
  `code/visualization` (Polyscope viewers, `grid_overview.py` renders images without a
  window), `code/compress` (grid fits as short videos through ffmpeg, README "Grids as
  video"), `code/tests`. Not `code/compression`: Python 3.14 has a standard-library
  package of that name (`compression.zstd`).
- `examples/functions/*.py` (each defines `g(X)`, negative inside, optional `NAME`) and
  `examples/point_clouds/*.xyz` (written by `code/grid/make_examples.py`).
- Run scripts from the project folder, e.g. `python code/grid/grid_optimize.py ...`.
  Each script puts `code/` on `sys.path` itself; modules import as packages
  (`from core.cube import Cube`, `from grid.grid import Grid`).
- Tests: `python -m pytest code/tests -q` (115 tests, about 1 min); `python -m pytest cubefit/tests -q` (cubefit,
  28 tests, about 5 min);
  `python code/tests/test_grid.py` for the grid only (about 30 s).
- Python: use `.venv/bin/python` (or activate `.venv`); the `python` on PATH is miniconda
  without torch.
- Outputs: single-cube fits go to `data/fits/`, grid fits to `data/fits/grid/`
  (`<target>[_cloud]__<model>__<method>__<cells>.json`), overview images there too.
  The 32³ Stanford fits (bunny, armadillo; 625-40000 points) are in
  `data/work/stanford/fits`, their clouds in `data/work/stanford`; video results in
  `data/compression` (viewer: `grid_video_viewer.html`, from `code/compress/viewer_page.py`; the triangle-mesh
  baseline `mesh_baseline.json`/`.png` from `mesh_baseline.py`, and `grid_vs_mesh.html` + `grid_vs_mesh_files/` from
  `compare_page.py`: Python computes everything, the page only shows it). In scripts that use pymeshlab, import torch first. Load fits with `grid_optimize.load_fit`, do not refit.
  Fits with normals go to `data/fits/grid_normals/`. The fit explorer (both methods, 896 fits, 8³ and 16³, not 32³):
  fits in `data/explorer/fits/{normals,positions}/`, measurements in `data/explorer/measured/`, the page
  `data/explorer/cubespline_fit_explorer_normals.html` (one file, opens from disk; Python measures, the page only shows).
  The scans' clouds with normals (scan-mesh normals at the same points) are in `data/work/stanford/normals/`.
  GeomScrabble3D datasets are in `data/geomscrabble3d/datasets/` (train8.npz: 100 000 shapes, seed 0; val8.npz:
  2 000, seed 1; clouds8_train/val.npz: the same shapes with 512 exact surface points, games from the densest cell), training runs in `data/geomscrabble3d/runs/<name>/` (model.pt, log, result, eval, pictures; `shapes8`
  unconditioned, `size8` with the size condition, `cloud8` from point clouds), generation reports in
  `data/geomscrabble3d/generation/<name>/`, cloud evaluations in `data/geomscrabble3d/clouds/<name>/`;
  the model trains on the Mac GPU (MPS) in float32.

## Conventions

- Corner order `n = i + 2j + 4k`, `(i, j, k)` along `(x, y, z)`. Inside is `f < level`
  (default 0). Everything in float64.
- Grid vertex id `a + (nx+1) * (b + (ny+1) * c)`; cells are cubic (edge `h`).
- Grid models: `scalar` (value G per vertex) and `warp` (G plus a 3D displacement D per
  vertex, in cell units): `f(x) = G(x + h D(x))`, the warped point clamped to the grid.
- Errors are reported as RMS distance in world units and in cells, plus the number of
  surface pieces and a watertightness check.

## Decisions (keep them)

- The 16-value single cube (8 offsets along the cube diagonals + 8 values) was removed
  on purpose. Do not reintroduce it. A single cube with displacements is a 1x1x1 warp
  grid (32 numbers). Old 16-value fits in `data/` no longer load.
- Grid chamfer fit: closed-form start for several `--anchor-weights` (0.03, 0.3), keep
  the one with the fewest pieces, then the lowest RMS; after that a result is kept only
  if it lowers the RMS without adding surface pieces.
- ES and GRPO on grids use learning rate 0.01 (larger values flip signs of noisy
  vertices and create extra pieces); classification starts from the vertex labels.
- Two grid methods, kept separate (Tiberiu, 2026-12-15: "keep the code with normals separate
  from the one without normals, I would like to have both"): `code/grid` (positions only,
  the default) and `code/grid_normals` (`code/grid`'s `grid_optimize.py` and `targets.py` as of
  commit 02487f7, fits marked `"normals": true`). Do not merge them, do not import
  `grid_normals` from `code/grid`, and fix a bug in one only after checking the other.
- No normals in `code/grid` (2026-11-23, Tiberiu's choice): point clouds are positions only (normals in
  files are ignored, none are estimated) and no stage uses normals, for functions
  either. Function targets keep the exact distance `|g| / |grad g|` (and `sign g`) as
  the reference the cloud fits are judged by (Tiberiu, 2026-11-23). Inside/outside of a cloud: `grid/inside_outside.py`, a 26-ray parity vote
  (default, shell 3 point spacings) or a flood fill (shell 5; it leaks at 3). Distances
  to a cloud are to the nearest point, also in the error report, which therefore has a
  floor `sqrt(area / (2 pi N))` (printed as `rms_floor`). Do not bring back tangent
  planes or normal estimation without asking.
- Chamfer stages 1-2 use 6000 labelled points 0.25-1.5 cells off the target (random
  directions, half inside, half outside): stage 1 fits `f = y d` there instead of
  `h grad f = n`; stage 2 (scalar and warp Sampson) has the sign term
  `--shell-weight 1e-2` on the first-order distance, `y f / (h |grad f|) >= d` (margin
  1), and tight L-BFGS tolerances. Without the sign term the field makes wrong-sign
  bubbles off the surface and the stage is rejected (README, "The warp Sampson stage");
  on `f` itself (`y f >= d`) L-BFGS scaled G up to ~1e4 and made extra pieces (test
  `test_scalar_sampson_keeps_the_scale`). Margins 0.5 and 0.25 broke on thin shapes.
  Refining from a rejected result was tried and does not help.
- Keep rule for point clouds: its RMS leaves out the floor (fit -> target counts only
  beyond 3 point spacings, `KEEP_SPACINGS`); with the full point-to-point distance the
  floor's sampling noise decided keep/reject.
- GeomScrabble3D (Tiberiu, 2026-12-15): scalar 8³ first, warp later (with |D| bounded,
  about 0.5 cell, since a warped cell reaches its neighbours). A cube's embedding comes from
  its values only; position enters only as relative 3D encoding in attention. A move
  predicts only the free corners (known ones are copied from placed cubes); moves follow
  open faces oldest first, so the order is fixed by the values (`Game.replay`).
  Conditions (text, images, point clouds later; the size now) are tokens before the first move, placed at
  the start cube in the rotary encoding (at (0,0,0) a move could read its absolute cell); the model then picks
  the start cube itself (start head).
- cubefit (Tiberiu, 2026-12-16): inputs are triangle SOUPS (never rely on connectivity or the file's
  orientation) or point clouds; several files are one shape; normals, where a method uses them, are estimated
  (triangle plane / PCA) and oriented by the inside test; the fit is a best fit (the signed-distance estimate is
  only stage 1's first guess); the closed field is always saved, `--trim` only opens the mesh over gaps;
  `--hierarchical` (default from 64^3) refines the field exactly between levels. Soups' inside test (Tiberiu's
  idea, 2026-12-16: sample the soup with very many points, so triangles and their normals stop mattering):
  a flood fill with a thin shell (millions of points, 512 voxels, radius 1.5 voxels, `inside.ThinFlood`);
  walls inside overlapping parts are the points with no outside within reach (no normals); if the fill
  leaks (holes), `auto` falls back to winding (several files) or rays. On the rover (83 overlapping closed
  parts in one file) rays were 21 % wrong near the surface, the thin flood 2 %. Keep rule in cubefit
  (Tiberiu, 2026-12-22): `--count-pieces none | large | all`, the pieces counted when a stage must not add any;
  the decision is for the whole grid. `none` is the default (Tiberiu, 2026-12-22): the RMS alone decides; `large`
  counts pieces a cell or more across (and removes specks, `--speck-cells`); `all` was the default before.
  `sweep.py` always names the value. The rover sweep was run with both: `data/cubefit_sweep/rover` (`none`, 2026-12-22) and
  `rover_count_all` (`all`, the backup: do not write to it). `none` is better in all 11 fits at 64^3 (up to 83 %), better or the same
  at 32^3, mixed at 16^3; best fit winding-file, warp, 64^3: 2.65e-3 (`all` 2.70e-3). `none` keeps small wrong pieces (two overlapping
  boxes: a pocket 0.8 cells across). They replaced `--keep-pieces off-input` (pieces a median of >= 0.5 cells off
  the input); the sweep page shows its runs as "off the input (earlier rule)". On the
  rover at 64^3 the old rule rejected a Sampson stage of 3.8e-3 (27 pieces: the floating antenna, a broken
  thin rod, specks where parts meet; no bubble) and kept 2.1e-2.
- GRPO: the importance ratio is capped at 3 (`GRPOPolicy.DUAL_CLIP`, dual-clip PPO).
  The log-ratio is a sum over all the numbers; uncapped, `exp` overflowed on warp 16^3
  grids (NaN) and single samples dominated the gradient (README, "The ratio cap").

## Working with Tiberiu

- Commit only when asked, to `main`, and only code, README and examples: not `data/` or
  `docs/`. He pushes to GitHub (tiperiu/cubespline) himself.
- On his Mac he uses MacPorts, not Homebrew.
- `docs/cubespline_methods.docx` describes the current code (rewritten 2026-12-22). It stays out of git (Tiberiu).

## Open issues

- Without normals the fits are 1.0-1.24x the error of the fits with normals (geometric
  means per setup, README "Without normals"); worst are the spheres at scalar 8^3
  (1.25-1.47x) and the small sphere and ellipsoid at warp 16^3 (1.55-1.63x). The sign
  term's margin 1 bends small curved shapes; smaller margins made extra pieces.
- Logistic / ES / GRPO on grids were rerun for the fit explorer (2026-12-15, both methods);
  the README "Grids of cubes" GRPO numbers are older.
- With normals, the scan fits (bunny, armadillo) make surface where there is none: extra
  pieces in all 8 at 16³, positions only 2-3x better overall, though with normals
  target -> fit is lower (README "Fit explorer"). Cause: a point's side is the side of
  the nearest cloud point's tangent plane, wrong in concave places away from the points.
- GeomScrabble3D (8³): `shapes8` 3.00 bits per free value, half-given shapes completed and closed (median
  0.055 cells off). Samples close too early: with the size condition (`size8`, 2.81 bits) they reach 0.84 of
  the cubes asked for (0.78 for large shapes); holes 2 % against 11 %, one piece 93 % against 99 %, 1-NNA 66 %
  against 50 % for real shapes (README "Conditions and the generation report").
- GeomScrabble3D from point clouds (`cloud8`): 0.19 cells from the exact surface, about the 0.14 of the grids it is
  trained on (the field sampled at the vertices); the grid fit of the same cloud is 0.05-0.08 with >= 256 clean
  points. The model wins only on sparse clouds (64 points: nearer on 60 %, valid 98 % against 76 %). Training
  grids fitted to the surface (`fitted.py`, pilot: 0.05 cells against the sampled grids' 0.14) are the next step
  (README "From point clouds"). Corner values have no meaning of their own (Tiberiu, 2026-12-16): never describe
  them as distances or a sampled grid as the true grid or a floor; the scale of G is only a choice of units.
- The keep rule counts pieces at depth 2, the final report at depth 3; small pieces
  can show only at depth 3.
- GRPO steps far outside the PPO trust region: approximate KL 0.3-0.5 after one
  epoch on the 8-value cube, log-ratios of tens to hundreds on grids. A KL target or a
  learning rate that shrinks with the number of values is untested; either would also
  change the single-cube results.
- The fits in `data/fits/grid` and its overview images are from before the sign term
  (2026-11-22) and use normals; the README tables are newer (2026-11-23, no normals).
