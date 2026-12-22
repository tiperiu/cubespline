# cubespline

A cube with 8 corner values, and grids of such cubes. Inside a cube the field is the
trilinear interpolation of the values; its level set `f = level` (default 0) is a
surface. This repo extracts that surface with subdivided marching cubes, views it
with Polyscope, and optimizes the values so the surface matches a target: one cube
(`code/core`, `code/optimization`), or a whole grid of cubes that share their corner
values (`code/grid`, see [Grids of cubes](#grids-of-cubes-codegrid)). The grid fit uses
positions only; the earlier method with normals is kept apart in `code/grid_normals`
(see [With normals](#with-normals-kept-apart-codegrid_normals)). `cubefit/` is an
application on top of both: OBJ triangle soups or point clouds in, a fitted field and its
mesh out, with a viewer of the whole grid ([cubefit](#cubefit-obj-files-to-a-grid-cubefit)).

## Project layout

```
cubespline/
  README.md  CLAUDE.md  requirements.txt
  cubefit/          the application: OBJ soups / point clouds -> fitted field + mesh, viewer (own README)
  code/
    core/           the single cube: representation, meshing, placement; mesh geometry
    optimization/   the single-cube optimizers
    grid/           grids of cubes: models, meshing, targets, optimizer, examples script (positions only)
    grid_normals/   the grid fit with normals (the method of 2026-11-22), kept apart from grid/
    explorer/       runs both grid methods on every target and builds the fit explorer page
    compress/       grid fits as short videos; the triangle-mesh baseline
    geomscrabble3d/ GeomScrabble3D: a grid surface built one cube at a time by a small transformer
    visualization/  the viewers
    tests/          tests
  examples/
    functions/      example implicit functions g(x): spheres, ellipsoids, tori
    point_clouds/   the same shapes as point clouds (.xyz), plus two harder variants
  data/
    fits/           fit files of the single-cube optimizers (default --out)
    fits/grid/      fit files of the grid optimizer
    fits/grid_normals/  fit files of the grid optimizer with normals
    explorer/       the fit explorer: fits of both methods, measurements, the page
```

| file | what it does |
|---|---|
| `code/core/cube.py` | `Cube` (PyTorch `nn.Module`): 8 values as a parameter, `evaluate`, `basis`, `gradient`, `basis_gradient`, presets |
| `code/core/marching.py` | octree subdivision with exact pruning + marching cubes → `V` (positions), `F` (connectivity); `mesh_from_grid` for any sampled function |
| `code/core/box.py` | `Box`: where a cube sits (`lo`, `size`), lattices, `--lo/--size` options, grid helpers (`grid_cell`, `corner_vertex_ids`) |
| `code/core/geometry.py` | mesh helpers: connected pieces, closest point on a triangle, exact point-to-mesh distances |
| `code/core/paths.py` | the project folders (`data/fits`, `data/fits/grid`, `examples`) used for default outputs and by the viewers |
| `code/optimization/optimize.py` | targets, and the fit of the 8 values to a target surface (function or mesh); live view with `--view` |
| `code/optimization/classify_optimize.py` | fit the cube by inside/outside classification: logistic loss + Adam, evolution strategies, or GRPO (reward only); the grid optimizer reuses it |
| `code/grid/grid.py` | `Grid` (cells, vertex ids, interpolation) and `GridModel`: `scalar` (a value per vertex) or `warp` (a value and a 3D displacement per vertex) |
| `code/grid/grid_marching.py` | marching cubes over the whole grid, differentiable vertices, watertightness check |
| `code/grid/targets.py` | grid targets: function files `g(X)` and point clouds (.xyz, .ply, .obj, …; positions only), inside/outside labels, distances |
| `code/grid/inside_outside.py` | inside/outside of a point cloud without normals: a vote of 26 rays, or a flood fill |
| `code/grid/grid_optimize.py` | fit a grid to a target: chamfer (closed form → Sampson → chamfer through marching cubes), logistic, ES, GRPO |
| `code/grid/fit_examples.py` | fit every example, save the fits and print a results table |
| `code/grid/make_examples.py` | write the example point clouds from the example functions |
| `code/grid_normals/grid_optimize.py`, `targets.py` | the grid fit **with normals**: `code/grid`'s two files as of commit 02487f7, with their own output folder `data/fits/grid_normals/` |
| `code/explorer/run_fits.py` | run every fit of the explorer with both methods (normals / positions only), in parallel |
| `code/explorer/build_page.py`, `page.html` | measure all of them against the true surface and write the fit explorer, one HTML file that opens from disk |
| `code/compress/grid_video.py` | a grid fit as a short video (slices as frames, ffmpeg), the band, and the surface change after decoding |
| `code/compress/report.py`, `cloud_check.py` | tables of the results; the error against the cloud after coding |
| `code/compress/viewer_page.py`, `viewer.html` | one HTML file (opens from disk) to compare each fit with its decoded versions in 3D, with sizes |
| `code/compress/mesh_baseline.py` | the scan simplified and stored with Draco, against the grids coded as video, all measured against the scan |
| `code/compress/compare_page.py`, `compare.html` | a page (opens from disk) to compare any two of them: numbers, chart and the two surfaces, all computed in Python |
| `code/geomscrabble3d/board.py` | the GeomScrabble3D board: which cube comes next, which corners are known, when the surface is closed; a grid as a sequence of moves and back |
| `code/geomscrabble3d/tokens.py`, `model.py`, `play.py`, `train.py` | GeomScrabble3D: values as 256 levels and tokens, the transformer (3D rotary attention), the model playing the game, training |
| `code/geomscrabble3d/shapes.py`, `data.py`, `evaluate.py` | GeomScrabble3D: random shapes (rotated, shifted), datasets of their games, measuring a model (bits, completion, samples) |
| `code/geomscrabble3d/generation.py` | GeomScrabble3D: the generation report (valid, realistic, set scores, new) of a model's samples against real shapes |
| `code/geomscrabble3d/clouds.py`, `cloud_eval.py` | GeomScrabble3D from point clouds: exact surface points, datasets, the cloud as tokens; the model against the exact surface and the grid fit |
| `code/geomscrabble3d/fitted.py` | GeomScrabble3D training grids fitted to the surface instead of sampled (`--pilot N`: 300 shapes, 0.05 cells off against 0.14 sampled) |
| `code/visualization/viewer.py` | Polyscope viewer for one cube: cube, corner values, mesh, sliders for the values / depth / level; `--load fit.json` |
| `code/visualization/grid_viewer.py` | Polyscope viewer for grids: examples, fits, cells, displacements; fit from the window |
| `code/tests/test_*.py` | tests: `test_cubespline`, `test_optimize`, `test_classify`, `test_box` (one cube), `test_grid` (grids), `test_grid_normals` (the method with normals), `test_compress` (grids as video), `test_geomscrabble3d` (the board), `test_geomscrabble3d_model` (tokens and model), `test_geomscrabble3d_data` (shapes and datasets), `test_geomscrabble3d_generation` (conditions, batched play, the generation report), `test_geomscrabble3d_clouds` (point clouds) |

**Running.** Run every script from anywhere, e.g. `python code/optimization/optimize.py`
from the project folder: each script puts `code/` on the Python path itself, and
inside the code the modules import each other as packages (`from core.cube import
Cube`). In PyCharm, optionally mark `code/` as a Sources Root so it resolves the
imports in the editor.

**Data.** Unless `--out` says otherwise, the single-cube optimizers write their fit
files to `data/fits/`, the grid optimizer to `data/fits/grid/` and the one with normals
to `data/fits/grid_normals/`. The viewers list
the fit files of the folder they are started from and of those folders, and
`--load NAME` also finds a file by name there.

## Setup

```bash
cd cubespline
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest code/tests -q                         # all tests (115), about 1 min
python code/tests/test_cubespline.py                   # or one file at a time
python code/tests/test_grid.py                         # only the grid tests (26), about 30 s
```

## Use

```bash
python code/visualization/viewer.py                                   # preset "bowl", depth 4
python code/visualization/viewer.py --preset checkerboard --depth 6
python code/visualization/viewer.py --values -1 1 1 1 1 1 1 -1 --depth 5
```

```python
# with code/ on the Python path (e.g. run from code/, or code/ as a PyCharm Sources Root)
from core.cube import Cube
from core.marching import marching_cubes, save_obj

cube = Cube([-1, 1, 1, 1, 1, 1, 1, -1])     # corner n = i + 2j + 4k, cube [-1,1]^3
V, F, topo = marching_cubes(cube, depth=5)  # V: torch (nv,3), F: int64 (nf,3)
save_obj("surface.obj", V, F)
```

### Corner numbering

Corner `n = i + 2j + 4k`, with `(i, j, k) ∈ {0,1}³` along `(x, y, z)`:

```
n   : 0    1    2    3    4    5    6    7
ijk : 000  100  010  110  001  101  011  111
```

"Inside" is `f < level`. Triangle normals point towards increasing `f`
(the viewer paints the inside face orange).

## How the mesher works

1. **Subdivision with exact pruning.** The cube is split level by level into
   `2^depth` sub-cubes per axis. A trilinear function on any box has its min and
   max at the box corners, so a sub-cube whose 8 corners are on one side of the
   level cannot contain surface and is discarded with all its children. This is
   exact, not an approximation. All leaves are at the same depth, so they form a
   conforming grid: no cracks, no T-junctions.
2. **Marching cubes with the asymptotic decider.** On a sub-cube face the field is
   exactly bilinear, so the face saddle value decides correctly whether the two
   inside corners of an ambiguous face are connected. Both neighbours sharing
   that face make the same decision, so the mesh is watertight. The triangle
   table is generated from these face rules in code, not typed in.
3. **Exact vertices.** Along an axis-aligned edge the trilinear field is linear,
   so linear interpolation finds the exact crossing: all vertices lie on the true
   surface (|f(V)| ≈ 1e-16) at every depth. Increasing the depth only refines the
   triangulation between them, and resolves the interior ambiguities (tunnels)
   that a single marching cube cannot see.

A trilinear field has no interior extrema, so the surface is never closed inside
the cube: every component reaches the cube boundary, and the mesh boundary lies
on the cube faces.

## Fitting the 8 values (`optimize.py`)

```bash
python code/optimization/optimize.py --list                          # built-in targets and loss terms
python code/optimization/optimize.py --target 'sphere flank'         # prints progress, writes data/fits/fit.json
python code/optimization/optimize.py --target 'sphere flank' --no-refine   # closed-form start only
python code/optimization/optimize.py --target torus --view           # live: Run / Step / Reset, loss plot
python code/optimization/optimize.py --mesh my.obj --loss chamfer=1 --loss normal=0.1
python code/visualization/viewer.py --load fit.json                   # inspect the result
```

In the viewer, every `*.json` fit in the folder you run it from and in `data/fits`
appears in the **preset / fit** combo box as `fit: <file> (<target>)`. Selecting one sets its values
and depth and draws its target surface in transparent orange. **Load fit** opens
any other fit file by path; **Rescan \*.json** picks up fits written while the viewer
is open.


**Target.** A function `g(x)` (negative inside) or a triangle mesh with outward
normals, clipped to the cube. Function targets are meshed with the same marching
cubes and sampled area-uniformly, then the samples are projected onto `g = 0`
with Newton steps. Mesh targets are sampled and only samples inside the cube are
kept. Each target provides points `q_i` and unit normals `n_i`.

**Initialisation (closed form).** `f` and `grad f` are linear in the values, so two
cheap fits are tried and the one with the smallest true surface distance is kept:

* Taubin: minimise `Σ f(q_i)² / Σ |∇f(q_i)|²`, a generalised 8×8 eigenproblem. It is
  exact when the target is itself trilinear. It ignores orientation, so the sign is
  fixed from the normals afterwards.
* With normals: least squares `Σ f(q_i)² + μ Σ |∇f(q_i) − n_i|²` for a few μ. It
  follows the target's inside/outside and does better on e.g. the paraboloid.

**Refinement (through marching cubes).** Each iteration:

```
topology = extract_topology(cube, depth)        # discrete, no gradients
V        = topology.vertices(values)            # differentiable in the 8 values
P        = area-uniform samples on (V, F)       # differentiable in V
loss     = Σ w_k LOSSES[k](ctx)                 # default: two-sided chamfer(P, target points)
Adam step (cosine-decayed lr), then |values| = √8 (the surface is scale invariant)
```

The chamfer nearest neighbours are found without gradients and the loss is formed
from the matched pairs only. That gives the same gradient as the full distance
matrix and is about 7× faster (≈ 33 ms per iteration at depth 5 with 3000 samples).
Every 10 iterations a deterministic version of the loss is evaluated, and the best
iterate is returned, so refinement never ends worse than it started.

**Adding a loss.** Write `def my_loss(ctx) -> scalar tensor` using the fields of
`LossContext` (cube, values, mesh `V`/`F`, mesh samples, target), register it with
`LOSSES["my_loss"] = my_loss`, and select it with `--loss my_loss=0.5`. Built in:
`chamfer`, `algebraic` (Sampson distance of the target points to the level set) and
`normal` (1 − cos between ∇f and the target normals).

**Metrics** (`evaluate`): first-order distances to the true surfaces in both
directions, `|f(q)|/|∇f(q)|` and `|g(p)|/|∇g(p)|`, reported as RMS and max. For mesh
targets the fit-to-target direction uses 50k dense target samples.

### Results on the built-in targets

Defaults (depth 5, 300 iterations, lr 0.05 → 5e-4, 3000 samples), cube [-1, 1]³ (width 2).
RMS and max are true distances to the surfaces, in world units:

| target | init chosen | RMS after init | RMS after refinement | max distance |
|---|---|---|---|---|
| trilinear | Taubin | 7.6e-05 | 7.6e-05 | 0.00 |
| plane | normals μ=0.001 | 2.8e-14 | 2.8e-14 | 0.00 |
| paraboloid | normals μ=0.001 | 0.30 | 0.27 | 0.92 |
| hyperboloid | Taubin | 0.29 | 0.23 | 1.58 |
| cylinder | Taubin | 0.26 | 0.25 | 1.02 |
| sphere | Taubin | 0.25 | 0.24 | 1.29 |
| small sphere | Taubin | 0.33 | 0.33 | 1.15 |
| torus | Taubin | 0.27 | 0.26 | 0.82 |

Each run takes about 10 s on a laptop CPU.

What this shows:

* **Representable targets are recovered.** A trilinear target comes back to 0.0001
  of the cube width; the closed-form start is already there and refinement keeps it.
* **Curved targets hit the limit of one cube, not of the optimizer.** Random starts
  plus refinement end at the same ≈ 0.23–0.27 RMS as the closed-form start. A
  trilinear field has no interior extremum, so it cannot be negative inside a
  closed shape. For the sphere, cylinder and torus the best fit is a saddle-like
  surface whose inside/outside agrees with the target's at only about half the
  points. Open, graph-like targets (plane, paraboloid) keep the target's orientation.
* **Refinement from a poor start works, but it needs a good basin.** From a start
  perturbed by 0.3 per value, chamfer refinement alone recovers a trilinear target
  from 0.44 to 8e-4 RMS. From fully random starts it often stops at 0.04–0.6, so
  the closed-form initialisation matters.

### Slices of a large sphere or torus

One cube cannot close a surface, so the realistic targets are patches of big
shapes clipped by the cube. These slices are built in (`python code/optimization/optimize.py --list`):

| target | apex / crest | RMS | max distance |
|---|---|---|---|
| sphere cap (r 2.5, centred below) | inside the cube | 0.087 | 0.29 |
| large sphere cap (r 5) | inside in z | 0.0094 | 0.039 |
| torus outer (R 3, r 1.5) | inside | 0.098 | 0.35 |
| torus inner, saddle side (R 3.5, r 1.5) | inside | 0.13 | 0.35 |
| **sphere flank** (r 2.5) | outside | **0.0084** | 0.047 |
| **large sphere flank** (r 5) | outside | **0.0035** | 0.021 |
| **torus outer flank** (R 3, r 2.6) | outside | **0.0085** | 0.044 |
| **torus inner flank**, saddle side (R 4.4, r 2.6) | outside | **0.0066** | 0.024 |

Making the shape bigger helps, but where the patch sits matters more. On every
plane `z = const` the field is bilinear in `(x, y)`, so the fitted curve there is
`y(x) = −(A + Bx)/(C + Dx)`, a Möbius function, which is monotone (likewise for the
other two plane families). Checked numerically on 2000 random cubes: no turning
points. So a single cube's surface cannot have a bump, dip or crest inside the
cube; equivalently, no component of its normal can change sign there.

* In a **cap** the apex is inside the cube. However large the sphere, one cube
  must flatten it, and the error stays at a fixed fraction of the cap's height.
* In a **flank** the sphere centre, or the torus's tube centre and axis, lies outside
  the cube's range in x, y and z. The normal keeps its signs and one cube follows
  the patch closely. The `sphere flank` has the same radius as the `sphere cap` and
  fits 10× better.

This also decides how a grid of cubes must be laid out: every cell has to see a
monotone piece, so cells must be small enough, or placed so that no apex or crest
falls strictly inside one.

The natural next step for curved targets is several cubes sharing corner values,
a grid of trilinear cells (the "cube spline"). That is `code/grid`, described
[below](#grids-of-cubes-codegrid). It reuses the mesher's case table, the
differentiable vertices and the classification optimizers.

## Cube position and size (`box.py`)

Every cube is an axis-aligned cube `[lo, lo + size]³`, by default `[-1, 1]³`. All
the single-cube optimizers and the viewer take `--lo X Y Z` and `--size S`:

```bash
python code/optimization/optimize.py --target "sphere cap" --lo 0 -1 0 --size 1        # a corner octant of the default cube
python code/optimization/classify_optimize.py --target "sphere cap" --lo 0 -1 0 --size 1
python code/visualization/viewer.py --preset saddle --lo 2 0 0 --size 0.5
```

* **Targets live in world space** and are clipped to the cube. The built-in
  functions were designed around `[-1, 1]³`, so a cube placed elsewhere sees a
  different part of them, or nothing. Then you get the error "no surface inside
  the cube".
* **Values are dimensionless.** The same values give the same shape, moved and
  scaled, in any cube.
* **Saved fits** store `"lo"` and `"size"`. Files without them load as the
  default cube. The viewers move the cube, the target and the camera to each
  fit's box. Presets use `--lo/--size`. The current box is shown under the combo
  box.
* **Errors** (RMS, max) are in world units, and as a percentage of the cube width.

Example: the corner octant `--lo 0 -1 0 --size 1` of the sphere cap. The fit
reaches RMS 1.8e-3, well under 1 % of the cube width. That octant contains only a
flank-like part of the cap.

`Box.grid_cell(origin, h, ijk)` is cell `ijk` of a regular grid, and
`corner_vertex_ids(ijk, dims)` gives the ids of its 8 corners (order `n = i + 2j + 4k`)
in the grid's `(nx+1)(ny+1)(nz+1)` vertex array. Neighbouring cells that share their
corner values meet without a seam (`test_box.py` checks that the field agrees
exactly on the common face). `code/grid` uses the same numbering.

## Second optimizer: inside/outside classification (`classify_optimize.py`)

Instead of distances to the target surface, points are sampled in the cube and
labelled by the analytic target g: `y = +1` outside (g > 0), `y = -1` inside. The
cube is right at x when `sign(f(x)) == y`. The reward is

    R = mean_x  y · sign(f(x))   =  2 · accuracy − 1

R is a step function of the values. A small change almost never flips a sample,
so its gradient is zero almost everywhere and Adam cannot use it directly. There
are three ways around that:

| `--method` | what it optimizes | how |
|---|---|---|
| `logistic` (default) | a smooth version of the reward: `softplus(−y f / τ)` + weight decay | Adam on its gradient. This is logistic regression; for the 8-value cube the features are the 8 trilinear weights, so the loss is **convex**: one optimum, reached from zero values. |
| `es` | the true ±1 reward | evolution strategies (REINFORCE / policy gradient on the values): sample `θ = μ + σε` in ± pairs, rank the rewards, step μ along `Σ u_i ε_i / (pop σ)` with Adam. No derivative of f is used. |
| `grpo` | the true ±1 reward | Group Relative Policy Optimization (as in DeepSeek-R1 training): a Gaussian policy N(μ, diag σ²) over the values, with **μ and σ both learned**. Each iteration samples a group of G value vectors on the same batch of points, takes advantages `A_i = (R_i − mean R) / std R` (no critic), and runs `--grpo-epochs` Adam steps on the PPO clipped surrogate `min(r_i A_i, clip(r_i, 1±ε) A_i)`, with the ratio capped at 3 (dual clip), optionally minus β·KL(π‖π_ref). |

Samples (`--sampling`):

* `random` (default): a fresh batch every step. Most points lie near the target
  surface (surface points moved along the normal by N(0, band²)), and `--uniform`
  (25 %) lie anywhere in the cube. Far from the surface everything is classified
  correctly and carries no information. The iterate with the best reward on a
  fixed set of random validation points is kept.
* `lattice`: the same regular `k × k × k` lattice every step (`--k`, default 10,
  i.e. 1000 points). By default the points are cell centres, `(i + ½)/k`, all
  strictly inside the cube. With `--lattice-faces` they are `i/(k−1)`, which puts
  points on the faces, edges and corners too. The reward is the accuracy on
  exactly these points, and the iterate kept is the best on the lattice. The
  report also gives the accuracy on independent random points, to show how well
  the lattice fit generalises.

```bash
python code/optimization/classify_optimize.py --target "sphere flank"                      # logistic
python code/optimization/classify_optimize.py --target "sphere flank" --method es
python code/optimization/classify_optimize.py --target "torus inner flank" --method grpo
python code/optimization/classify_optimize.py --target "sphere cap" --chamfer-iters 200      # then chamfer refinement
python code/optimization/classify_optimize.py --target "sphere flank" --sampling lattice     # 10x10x10 = 1000 points
python code/optimization/classify_optimize.py --target "sphere flank" --sampling lattice --k 20 --lattice-faces
python code/visualization/viewer.py --load classify_fit.json                                 # view the result
```

| option | default | meaning |
|---|---|---|
| `--iters` | 400 | steps (ES: generations) |
| `--sampling` | random | `random` (fresh batches) or `lattice` (fixed k³ points) |
| `--k`, `--lattice-faces` | 10, off | lattice: points per axis; include the faces, edges and corners |
| `--batch` | 4000 | random: labelled samples per step |
| `--band`, `--uniform` | 0.1, 0.25 | random: near-surface jitter (for a cube of width 2, scales with the cube), fraction of uniform samples |
| `--lo`, `--size` | -1 -1 -1, 2 | the cube |
| `--tau`, `--weight-decay` | 0.02, 1e-3 | logistic: soft-boundary width, scale of the field |
| `--pop`, `--sigma` | 32, 0.1 | ES: perturbations per generation, perturbation size (decays to 0.02) |
| `--group`, `--grpo-epochs`, `--clip` | 32, 4, 0.2 | GRPO: group size G, Adam steps per group, ratio clipping ε |
| `--grpo-sigma`, `--grpo-lr` | 0.2, 0.02 | GRPO: initial policy std (then learned), learning rate for μ and log σ |
| `--kl-coef`, `--ref-every` | 0, 10 | GRPO: β of KL(π‖π_ref), and how often π_ref is refreshed |
| `--chamfer-iters` | 0 | refine afterwards with the chamfer optimizer of `optimize.py` |

The report gives the validation accuracy (overall, and within 0.05 of the
surface), the same RMS distance as the other optimizers, and the number of
pieces of the fitted surface.

**GRPO settings.** The KL term is off by default. In LLM training it keeps the
model close to the pretrained one. Here the policy has to travel far from its
start, and β = 0.04 (the DeepSeek value) made the fits worse. Without it, the
reference policy plays no role. The learned σ shrinks by itself (0.2 → about
0.003 over a run), which replaces the fixed σ schedule of ES.

**The ratio cap.** The ratio `r_i = π(θ_i) / π_old(θ_i)` is a product over all the
numbers, and Adam moves every one of them by about the learning rate. So the policy
moves far in one epoch: for the 8-value cube the approximate KL is already 0.3–0.5
after the first epoch (PPO usually aims at about 0.01), and on grids (729–19652
numbers) the log-ratios reach tens to hundreds, with 85–100 % of the samples outside
the clip range. A sample with a huge ratio and a negative advantage is not clipped by
the PPO surrogate, so it set the whole gradient, and on warp 16³ grids `exp` overflowed
(7 of 20 runs ended in NaN). The ratio is now capped at 3 (dual-clip PPO, Ye et al.
2020). On the single cube that changes the results only within the spread between
seeds. On grids it removes the crashes but does not make GRPO better: over the 80
example fits (20 targets, scalar and warp, 8³ and 16³) the geometric-mean RMS is the
same within 1 %, and the warp 16³ fits stay poor (0.12 cells, 16 of 20 with extra
pieces). A smaller step per epoch (a KL target, or a learning rate that shrinks with the
number of values) is not used: it would change the single-cube results too.

### Results (default settings, about 1–2 s per run)

RMS distance to the target (cube width 2); the last column is the chamfer
optimizer (`optimize.py`) from the tables above. The GRPO column is with the ratio cap
(rerun 2026-11-22).

| target | logistic | ES | GRPO | chamfer |
|---|---|---|---|---|
| sphere flank | 8.9e-3 | 9.5e-3 | 1.0e-2 | 8.4e-3 |
| large sphere flank | 3.7e-3 | 3.8e-3 | 3.8e-3 | 3.5e-3 |
| torus outer flank | 8.8e-3 | 9.0e-3 | 9.2e-3 | 8.5e-3 |
| torus inner flank | 7.0e-3 | 6.7e-3 | 7.3e-3 | 6.7e-3 |
| sphere cap | 8.8e-2 | 1.0e-1 | 1.0e-1 | 8.7e-2 |
| large sphere cap | 1.1e-2 | 1.0e-2 | 9.8e-3 | 9.4e-3 |
| torus outer | 1.1e-1 | 1.2e-1 | 1.1e-1 | 9.8e-2 |
| torus inner | 1.3e-1 | 1.5e-1 | 1.2e-1 | 1.3e-1 |

* All three methods match the chamfer optimizer, starting from zero values, with
  no closed-form start and no mesh.
* ES and GRPO need no derivatives and do about as well as logistic.

### Lattice sampling (`--sampling lattice`)

RMS distance to the target, with random sampling for comparison (from the table
above). The lattice is 10³ = 1000 or 20³ = 8000 cell-centre points.

| target | logistic k=10 / 20 | ES k=10 / 20 | GRPO k=10 / 20 | random (logistic / ES / GRPO) |
|---|---|---|---|---|
| sphere flank | 1.5e-2 / 1.1e-2 | 1.1e-2 / 9.7e-3 | 1.4e-2 / 1.1e-2 | 8.9e-3 / 9.5e-3 / 1.0e-2 |

* One seed per entry, and the spread between seeds is large: GRPO at k = 10 gives
  0.94–1.4e-2 over seeds 0–3 (1.0–1.7e-2 before the ratio cap).
* At k = 10 nearly every lattice point ends up on the right side, but the surface
  is still free to move anywhere between neighbouring lattice points, about 0.2
  apart. So the RMS is up to 1.7× that of random near-surface sampling (logistic).
* k = 20 closes part of that gap, at about 3× the time for ES and GRPO.

## Grids of cubes (`code/grid`)

A grid of `nx × ny × nz` cubic cells of edge `h` over a box, with the numbers stored
at the `(nx+1)(ny+1)(nz+1)` grid vertices. Every cell is a cube as above, and
neighbouring cells share the numbers on their common corners, so the field is
continuous over the whole grid and the surface can close: a sphere, an ellipsoid or a
torus comes out as one watertight mesh. The single-cube code above is unchanged and
keeps its own tests; a `1 × 1 × 1` grid is exactly the 8-value cube (tested).

```bash
python code/grid/grid_optimize.py --function sphere_medium                 # fit: scalar grid, 8³ cells
python code/grid/grid_optimize.py --function torus_medium --model warp     # value + displacement per vertex
python code/grid/grid_optimize.py --points my_scan.ply --dims 16           # a point cloud
python code/visualization/grid_viewer.py                                   # look at examples and fits
python code/tests/test_grid.py
```

### Two models (`--model`)

| model | numbers per vertex | field |
|---|---|---|
| `scalar` (default) | 1: a value `G` | `f(x) = Σ_n w_n(t) G[corner n of x's cell]`, trilinear in every cell |
| `warp` | 4: a value `G` and a 3D displacement `D`, in cell units | `x' = x + h Σ_n w_n(t) D[corner n]`, then `f(x) = G(x')`, the scalar grid at `x'` |

`t ∈ [0, 1]³` are the local coordinates of `x` in its cell and `w_n` the trilinear
weights, with the corner order `n = i + 2j + 4k` used everywhere.

* The displacement and `G` are both interpolated over the whole grid, so the warp
  field is continuous too. `D = 0` gives the scalar model. On a single cell the warp
  model has 8 values + 8 displacements = 32 numbers.
* `x'` may land in another cell. It is clamped to the grid domain: `G` is only
  defined on the grid, and extending a boundary cell's polynomial outwards made small
  spurious surface pieces at the domain faces.
* Gradients with respect to `x` are analytic (`∇f = Jᵀ ∇G(x')`, with
  `J = I + h ∂D/∂x`), and everything is differentiable in the numbers.

### Meshing (`grid_marching.py`)

Every cell is split into `2^depth` sub-cells per axis (`--depth`, default 2). Only
the cells the surface can pass through are meshed (`candidate_cells`), decided from
the numbers alone:

* **scalar**: the field in a cell is a weighted average of its 8 corner values
  (trilinear weights are ≥ 0 and sum to 1), so a cell whose corners are all on one
  side of the level has no surface;
* **warp**: the displacement in a cell is a weighted average of its 8 corner
  displacements, so the warped points of a cell stay in a box
  `[c + min D, c + 1 + max D]` (per axis, in cells); `G` is trilinear in each cell,
  so over that box it lies between its values at the corners of the pieces the cell
  faces cut the box into. A quick window test (`ceil(max |D|)` cells) drops the
  cells far from the surface first.

A cell is dropped only when all these values are beyond a few round-off tolerances
from the level. The mesh is the same, in the same order, as when every sub-cell of
the grid is looked at (test `test_meshing_only_candidate_cells_gives_the_same_mesh`;
also checked bit for bit on all the saved Stanford fits), so fits made before this
change are unchanged. The work and memory grow with the surface (4× per doubling of
the cells) instead of the volume (8×): at 64³, depth 2, looking at every sub-cell
took 4.5–7 s and 11 GB per mesh.

In the cells kept, the field is evaluated once at every lattice point, so
neighbouring cells always agree. The sub-cells whose corners change sign are
triangulated with the case table, face decider and welding of the single-cube
mesher, and one vertex is placed on each crossed lattice edge:

* **scalar**: exact, because the field is linear along a lattice edge;
* **warp**: found by bisection, then written as `t = t* − f/f_t` with `f_t`
  detached, so the vertices are differentiable (implicit-function derivative).

The mesh is watertight wherever the surface is inside the grid. `mesh_check` checks
it: every edge is shared by two consistently oriented triangles, except edges on the
domain faces where a surface leaves the grid.

### Targets (`targets.py`)

`--function FILE` or `--points FILE`. Wherever a target is asked for, the name of an
example (below) works as well as a path.

* **Function file**: a Python file defining `g(X)` for an `(..., 3)` NumPy array,
  negative inside, and optionally a display name:

  ```python
  import numpy as np
  NAME = "my sphere"

  def g(X):
      return np.linalg.norm(X - np.array([0.1, 0.0, 0.0]), axis=-1) - 0.5
  ```

  It is meshed on a fine lattice over the domain, sampled area-uniformly, and the
  samples are projected onto `g = 0`, as for the single cube.
* **Point cloud**: `.xyz`, `.txt`, `.csv`, `.pts` (columns `x y z`, more columns
  are ignored), `.npy`, `.ply` (ASCII or binary) or `.obj` (`v` lines). **Only the
  positions are used**: normals in the file are ignored, and none are estimated.
* **Inside/outside** (the start, the sign terms and the classification labels): the
  sign of `g`, or for a cloud the test of `inside_outside.py` (`--inside`, below).
* **Distances**: `|g| / |∇g|`, or for a cloud the distance to the nearest point.
  That has a floor: a perfect surface is on average `sqrt(area / (π N))` from the
  nearest of `N` random points on it, so the two-sided RMS of a perfect surface is
  `sqrt(area / (2π N))`, which the report prints as the floor. For the 5000-point
  examples it is 7e-3 to 1.6e-2, more than the shape error of most fits.

**Inside/outside without normals** (`inside_outside.py`). Both tests work on a voxel
grid around the cloud (voxels half a point spacing, at most 192 per axis):

1. The **shell**: the voxels within `r` of a point (`--inside-radius`, in point
   spacings). Where the gaps between points are narrower than `2r`, the shell is
   closed.
2. The voxels off the shell are labelled:
   * `rays` (default, `r` = 3 spacings): 26 rays along the lattice directions (axes,
     face and body diagonals); a ray that enters the shell an odd number of times
     before it leaves the grid votes inside, and the votes are averaged over each
     3×3×3 block of free voxels before the majority is taken (rays that graze the
     shell flip a few votes next to it). A hole in the cloud misleads only the rays
     that pass through it.
   * `flood` (`r` = 5 spacings): outside if connected to the border of the voxel grid.
     Exact for a closed shell, but a hole wider than `2r` lets the outside in. Random
     samples leave gaps of several spacings: with `r` = 3 the flood leaked into the
     medium sphere and the small torus.
3. The shell voxels take the side that is nearer (the two regions grow into the shell
   one voxel per step), so the sign changes half-way through the shell, on the cloud;
   `label(x)` is the sign of that field, interpolated trilinearly.

Against the exact inside/outside of the 11 example clouds (points near the surface
as the classifiers draw them, plus 25 % uniform): rays 99.2–99.7 % correct, flood
98.7–99.6 %, and both 100 % beyond 0.02 from the surface. The errors are within about
a point spacing of the surface: within 0.005 of it rays is 77–90 % correct and flood
67–87 %, where the tangent planes of the previous estimated normals got 93–99 % (66 %
on the noisy cloud). Each test takes 1–4 s. A part thinner than `2r` is lost (it is
all shell), and an open cloud has no inside (the fit then warns).

**The grid domain.** For a function, `[-1, 1]³` or `--lo X Y Z --size S`. For a
point cloud, `[-1, 1]³` if the cloud lies inside it, otherwise its bounding box plus
one cell of margin (`--fit-domain` always does that). `--dims n` (or `nx ny nz`) sets
the cells per axis; cells are always cubes.

### Examples (`examples/`)

Nine functions in `examples/functions/`, and the same shapes as point clouds in
`examples/point_clouds/` (5000 points each, written by `make_examples.py` with normals,
which the fits ignore), all inside `[-1, 1]³`:

| examples | sizes |
|---|---|
| `sphere_small`, `sphere_medium`, `sphere_large` | radius 0.3, 0.55, 0.8 |
| `ellipsoid_small`, `ellipsoid_flat`, `ellipsoid_long` | semi-axes (0.4, 0.25, 0.18), (0.8, 0.5, 0.25), (0.85, 0.3, 0.3); the small and long ones rotated |
| `torus_small`, `torus_medium`, `torus_large_thin` | major / tube radius 0.35 / 0.12, 0.55 / 0.2, 0.75 / 0.12; the small and thin ones rotated |

Two more point clouds: `sphere_medium_noisy` (Gaussian noise of std 0.005) and
`torus_medium_no_normals` (the points of `torus_medium` without the normal columns;
since normals are no longer read, it fits exactly like `torus_medium`).

### Fitting (`grid_optimize.py`)

`--method chamfer` (default) has three stages. **No stage uses normals**: the target
is its points, the inside/outside label `y` (+1 outside, −1 inside) and the distance
`d` to the target. Stages 1 and 2 share 6000 **labelled points** 0.25–1.5 cells off the
target: target points moved by up to 1.8 cells in random directions, kept if their
distance to the target is in range, half of them outside and half inside (random
moves from a convex surface end up outside about twice as often).

1. **Closed-form start** for `G`: least squares on `f(q) = 0` at the target points
   and `f(x) = y d` (in cells) at the labelled points (`--off-weight`), a small
   smoothness term (second differences of `G`), and a pull of every vertex towards
   the same signed-distance estimate (the distance to the nearest target point, with
   the inside/outside sign). The pull keeps the vertices far from the target well
   defined. It is solved for each weight in `--anchor-weights` (0.03 and 0.3), and the
   result with the fewest surface pieces, then the lowest RMS, is kept. (With normals,
   the second term was `h ∇f(q) = n` at the target points.)
2. **Sampson fit** (L-BFGS, no mesh, tight tolerances) of `f(q)² / |∇f(q)|²` plus a
   **sign term** `--shell-weight · mean(relu(d − y f / (h|∇f|))²)` at the labelled
   points (`f / (h|∇f|)` is the first-order distance to the surface in cells; neither
   term changes when G is scaled): the scalar grid first, then for the warp
   model `G` and `D` together, plus `--disp-penalty · mean(D²)`. The Sampson loss only
   sees the target points; without the sign term the field made small bubbles of the
   wrong sign 0.5–1 cell off the surface, extra surface pieces that got the stage
   rejected (see [the warp Sampson stage](#the-warp-sampson-stage)).
3. **Chamfer refinement through marching cubes** (Adam, `--iters`): mesh samples to
   the nearest target point (all of the cloud; 20000 samples of a function) and target
   points to the mesh triangles (exact). The first term has the sampling floor of the
   distances above. The best iterate is kept.

After stage 1, a result replaces the current one only if it lowers the RMS **without
adding surface pieces**. Small detached pieces barely change the RMS but are wrong;
without this rule the warp Sampson fit of the small ellipsoid "improved" the RMS
while making 9 pieces.

`--method logistic | es | grpo` are the classification optimizers of
`classify_optimize.py`, with the points labelled by the target: target points moved
by a Gaussian of std `--band` in all directions, plus 25 % uniform. They start from each
vertex's own label (±1), and for the warp model the scalar grid is trained first.
On grids ES and GRPO use learning rate 0.01: with hundreds of numbers, most of whose
estimated gradients are noise, a larger rate becomes a random walk that flips signs
and creates extra pieces. `--chamfer-iters N` refines the result with stage 3.

```bash
python code/grid/grid_optimize.py --list                                    # the example targets
python code/grid/grid_optimize.py --function sphere_medium                  # scalar, 8³ cells, chamfer
python code/grid/grid_optimize.py --function torus_small --model warp --dims 12
python code/grid/grid_optimize.py --function my_shape.py --lo -2 -2 -2 --size 4
python code/grid/grid_optimize.py --points ellipsoid_long --dims 10
python code/grid/grid_optimize.py --points my_scan.ply --fit-domain          # grid around the cloud
python code/grid/grid_optimize.py --points torus_medium --inside flood      # flood-fill inside/outside
python code/grid/grid_optimize.py --function sphere_small --method logistic --chamfer-iters 100
python code/grid/grid_optimize.py --function sphere_small --method grpo --dims 4
```

| option | default | meaning |
|---|---|---|
| `--function`, `--points` | | the target: a file, or an example name |
| `--model` | scalar | `scalar` or `warp` |
| `--dims` | 8 | cells per axis: `n`, or `nx ny nz` |
| `--lo`, `--size`, `--fit-domain` | | the grid domain (see Targets) |
| `--depth` | 2 | marching-cubes subdivision of each cell |
| `--method` | chamfer | `chamfer`, `logistic`, `es`, `grpo` |
| `--anchor-weights`, `--off-weight`, `--smooth-weight` | 0.03 0.3, 1, 0.01 | chamfer stage 1 |
| `--sampson-iters` | 100 | chamfer stage 2 |
| `--iters`, `--lr` | 300, 1e-3 | chamfer stage 3 |
| `--disp-penalty` | 1e-3 | warp: λ · mean(D²), D in cells (also used by the classifiers) |
| `--shell-weight` | 1e-2 | chamfer stage 2: weight of the sign term off the target (0 = off) |
| `--inside`, `--inside-radius` | rays, 3 (flood: 5) | point clouds: the inside/outside test and its shell radius in point spacings |
| `--samples` | 3000 | target points used by the optimizers |
| `--class-iters`, `--class-lr`, `--sampling`, … | 400, … | classification: the options of `classify_optimize.py` |
| `--chamfer-iters` | 0 | classification: chamfer refinement afterwards |
| `--out` | | the fit file; default `data/fits/grid/<target>__<model>__<method>__<cells>.json`, with `_cloud` after the target name for a point cloud |

The report gives the two-sided RMS distance (target to fit: exact point-to-mesh
distances; fit to target: to the nearest point for a cloud), the maxima in both
directions, the RMS in cells, the number of surface pieces, the watertightness check
and, for warp, the largest displacement. For a cloud it also prints the floor, the RMS
a perfect surface would get, `sqrt(area / (2π N))`.

**Fit files.** A fit is saved as JSON: the grid, the model, all the values (G, and D
for warp), the target (kind, name, path), the settings, the stages and the error
report. `grid_optimize.load_fit(path)` reads it back with its target, so nothing is
fitted again; the viewer, `grid_overview.py` and `code/compress/grid_video.py` load fits
this way. If the target file is no longer where the fit says (a temporary folder
cleared by a restart), `load_fit` looks for the same file name next to the fit file,
in the folder above it or a `clouds` folder there, and in `examples/`.

### Viewing

```bash
python code/visualization/grid_viewer.py                                   # examples and fits in the combo box
python code/visualization/grid_viewer.py --function torus_medium --dims 6
python code/visualization/grid_viewer.py --points sphere_medium_noisy
python code/visualization/grid_viewer.py --load sphere_medium__warp__chamfer__8.json
python code/visualization/grid_viewer.py --load torus_medium_cloud__scalar__chamfer__8.json
python code/visualization/grid_overview.py                                 # images of all fits
```

* The combo box lists the example functions and point clouds and every grid fit in
  `data/fits/grid` and the current folder.
* The target is drawn in transparent orange (a mesh, or points for a cloud), the
  fitted surface in blue (inside face orange). Also drawn: the domain box, optionally
  every cell edge, and for warp fits the displacement arrows `h · D` at the vertices.
* With an example selected, the cells-per-axis slider and the model choice set up a
  grid, and **Fit (chamfer)** fits it from the window (20–60 s) and saves it to
  `data/fits/grid`. Sliders for the meshing depth and the iso level, and the error
  panel, work for any fit.
* `grid_overview.py` renders the fits in `data/fits/grid` without a window, into
  `overview_functions.png` and `overview_point_clouds.png` there: a row per target,
  the target first, then every fit of it.

### All examples (`fit_examples.py`)

```bash
python code/grid/fit_examples.py                         # 9 functions x (scalar, warp), 8³ cells: about 10 min
python code/grid/fit_examples.py --points                # the 11 point clouds: about 13 min
python code/grid/fit_examples.py --dims 16 --examples torus_small ellipsoid_small   # 1-4 min per fit
python code/grid/fit_examples.py --method logistic
```

**Results** (chamfer, depth 2, default settings, no normals, `--inside rays`). RMS
distance in world units (the domain is 2 wide), and in cells in parentheses (cell 0.25
at 8³, 0.125 at 16³). All 80 fits are one closed, watertight piece, like their
targets. On this Mac (5 fits at a time, 2 threads each) a fit takes 20–40 s (scalar)
and 30–90 s (warp) at 8³, 1–2 min and 1–4 min at 16³. Run on 2026-11-23.

Functions (the error to the exact surface):

| example | scalar 8³ | warp 8³ | scalar 16³ | warp 16³ |
|---|---|---|---|---|
| `ellipsoid_flat` | 2.8e-03 (0.011) | 2.0e-03 (0.008) | 1.0e-03 (0.008) | 6.9e-04 (0.006) |
| `ellipsoid_long` | 8.4e-03 (0.033) | 3.0e-03 (0.012) | 2.0e-03 (0.016) | 1.1e-03 (0.009) |
| `ellipsoid_small` | 6.9e-03 (0.027) | 3.3e-03 (0.013) | 3.4e-03 (0.027) | 1.3e-03 (0.010) |
| `sphere_large` | 1.8e-03 (0.007) | 1.0e-03 (0.004) | 7.7e-04 (0.006) | 6.5e-04 (0.005) |
| `sphere_medium` | 3.5e-03 (0.014) | 1.9e-03 (0.008) | 9.5e-04 (0.008) | 6.5e-04 (0.005) |
| `sphere_small` | 7.8e-03 (0.031) | 3.2e-03 (0.013) | 2.0e-03 (0.016) | 1.1e-03 (0.009) |
| `torus_large_thin` | 9.5e-03 (0.038) | 3.4e-03 (0.014) | 2.6e-03 (0.021) | 1.5e-03 (0.012) |
| `torus_medium` | 3.9e-03 (0.016) | 2.5e-03 (0.010) | 1.6e-03 (0.013) | 9.6e-04 (0.008) |
| `torus_small` | 2.0e-02 (0.081) | 4.3e-03 (0.017) | 3.6e-03 (0.028) | 1.5e-03 (0.012) |

Point clouds (5000 points each), measured against the exact surface of the function
each was sampled from (`fit_examples.py --points` prints this as "exact RMS"):

| point cloud | scalar 8³ | warp 8³ | scalar 16³ | warp 16³ |
|---|---|---|---|---|
| `ellipsoid_flat` | 2.9e-03 (0.012) | 2.0e-03 (0.008) | 1.2e-03 (0.009) | 7.8e-04 (0.006) |
| `ellipsoid_long` | 8.1e-03 (0.032) | 2.8e-03 (0.011) | 1.9e-03 (0.016) | 1.0e-03 (0.008) |
| `ellipsoid_small` | 6.8e-03 (0.027) | 3.6e-03 (0.014) | 3.6e-03 (0.028) | 1.3e-03 (0.010) |
| `sphere_large` | 1.7e-03 (0.007) | 1.0e-03 (0.004) | 1.0e-03 (0.008) | 8.6e-04 (0.007) |
| `sphere_medium` | 3.5e-03 (0.014) | 1.9e-03 (0.007) | 1.1e-03 (0.009) | 8.8e-04 (0.007) |
| `sphere_medium_noisy` | 3.5e-03 (0.014) | 2.2e-03 (0.009) | 2.4e-03 (0.020) | 2.7e-03 (0.021) |
| `sphere_small` | 7.8e-03 (0.031) | 3.3e-03 (0.013) | 2.0e-03 (0.016) | 1.1e-03 (0.008) |
| `torus_large_thin` | 9.5e-03 (0.038) | 3.5e-03 (0.014) | 2.7e-03 (0.021) | 1.5e-03 (0.012) |
| `torus_medium` | 3.9e-03 (0.015) | 2.5e-03 (0.010) | 1.7e-03 (0.014) | 1.1e-03 (0.009) |
| `torus_medium_no_normals` | 3.9e-03 (0.015) | 2.5e-03 (0.010) | 1.7e-03 (0.014) | 1.1e-03 (0.009) |
| `torus_small` | 2.0e-02 (0.081) | 4.1e-03 (0.016) | 3.6e-03 (0.029) | 1.5e-03 (0.012) |

* **Against the fits with normals** (2026-11-22, same machine, same measure): the
  geometric mean of new / old is 1.00 (scalar 8³), 1.17 (warp 8³), 0.97 (scalar 16³)
  and 1.21 (warp 16³) for the functions, and 0.99, 1.19, 1.04 and 1.24 for the clouds.
  Better without normals: the thin and small shapes with the scalar model at 8³ (small
  ellipsoid 0.63×, thin torus 0.80×, small torus 0.83×), because the scalar Sampson
  step is now kept (with normals it was rejected for most shapes). Worse: the spheres
  with the scalar model at 8³ (1.25–1.47×) and the small sphere and small ellipsoid
  with warp at 16³ (1.55–1.63×); the sign term (margin 1) bends small curved shapes a
  little, and the refinement does not undo it.
* **16³ against 8³** cuts the error 2.0–5.7× for scalar (geometric mean 3.2) and
  1.5–2.9× for warp (2.6). **Warp against scalar** is 1.4–4.7× better at 8³ (2.2) and
  1.2–2.6× at 16³ (1.7); only the noisy cloud at 16³ is slightly worse with warp
  (2.7e-3 against 2.4e-3).
* **Point clouds fit about as well as the functions** they were sampled from
  (0.93–1.36×; the larger gaps are the large and medium spheres at 16³). The noisy
  cloud (std 0.005) comes within 2.2–3.5e-3 of the exact sphere, below the noise.
* **The reported RMS of a cloud fit** (to the nearest point) is 5.6e-3–2.2e-2, and
  for 33 of the 44 fits within 10 % of its floor (the RMS of a perfect surface): it
  does not separate the fits, which is why the table measures against the exact
  shapes. Only the coarse scalar 8³ fits of the small shapes stand out (1.6–2.7× the
  floor).
* **`--inside flood`** gives the same fits: flood / rays is 0.96–1.15 per fit, 1.00 on
  average.

`grid_overview.py` draws all of these; `overview_functions.png` and
`overview_point_clouds.png` in `data/fits/grid` show them next to their targets.

### The warp Sampson stage

Before the sign term (chamfer stage 2), the warp Sampson result was rejected in 22 of
the 40 warp fits of these tables, so their refinement started from `D = 0`: most fits
at 16³, and function targets as well as point clouds. Whether it was rejected changed
with the seed and with the machine (the same code, run in the cloud and on a laptop,
disagreed on 7 of the 40, and rejected it in 22 and 19). The rejected results were 2–7× better in RMS but had one
extra surface piece: a bubble of 4–200 triangles 0.5–1.2 cells off the surface, inside
(f < 0) where the target is outside. The Sampson loss is measured only at the target
points, so nothing held the sign of f away from the surface. Refining from the
rejected result as well did not help: the bubbles survived the refinement, and more
pieces showed at depth 3.

With the sign term the warp Sampson result is one piece at depths 2 and 3 in 48 of 48
runs (6 shapes × 8 seeds; 31 before), and all 40 fits of the tables keep it. Against
the previous code on the same machine the final RMS is 0.64× on average (0.14–1.11×;
only the flat ellipsoid function at 8³ got worse, 1.8e-3 against 1.6e-3), and
0.23–0.63× on the seeds where the old code had rejected the stage. Stage 2 takes 2.5 s
instead of 0.9 s. The warp L-BFGS also runs with tight tolerances: with the default
ones it sometimes stopped after one step (the loss is about 1e-5), leaving `D = 0`.

Two things remain:

* The keep rule counts pieces at depth 2, the report at depth 3. The previous code's
  8³ fit of the long ellipsoid on the laptop passed with one piece at depth 2 and had 5
  at depth 3 (RMS 1.5e-2).
* The scalar Sampson step had the same weakness: for most shapes it added pieces and
  was rejected. Since the change to no normals it has the sign term too (see below), and
  it is kept in 36 of the 40 scalar fits of the tables.

### Without normals

Since 2026-11-23 no stage uses normals (before: normals from the file or estimated,
tangent-plane distances, and `h ∇f = n` in stage 1). What had to change, and what was
tried:

* **The scale of `G`.** `h ∇f = n` used to fix the scale of `G` in stage 1. Without it,
  the Sampson loss `f² / |∇f|²` does not change when `G` is scaled, and a sign term on
  `f` itself (`y f ≥ d`) is met by any large enough `f`: L-BFGS scaled `G` up to 1e4,
  and the field made extra pieces away from the labelled points (37 on the thin torus
  cloud at 8³). The scalar step was rejected in 8 of 12 test runs. The sign term is
  now on the first-order distance `f / (h |∇f|)`, which is scale-free: kept in 10 of
  the 12. Tried and dropped: an eikonal term `(|h ∇f| − 1)²` (it held the scale but made
  the fits worse), margins 0.5 and 0.25, and capping the margin at 0.5 or 0.75 cells
  (each more accurate on some shapes, and extra pieces on thin or small ones).
* **The floor of the point-to-point distance.** A perfect surface is about 1e-2 RMS
  from the examples' 5000 points, against shape errors of 1e-3. In the keep rule the
  floor's sampling noise was larger than the differences it decides on (a Sampson step
  that cut the exact error from 1.8e-3 to 6.8e-4 was rejected), and in stage 3 its
  gradient is noise: the refinement stalled (warp 16³ clouds were 1.7× the fits with
  normals, now 1.24×). Both count fit → target only beyond 3 point spacings, where a
  perfect surface has 0.2 % of its samples; target → fit is exact and sets the
  accuracy. The report still gives the full point-to-point RMS, with the floor and the
  target → fit RMS next to it.
* **Stage 1** fits `f = y d` at the labelled points instead of `h ∇f = n`. Its weight
  (`--off-weight` 1, 0.3, 0.1) changed the start but not the result after stage 2.
* **The labelled points** are moved from target points in random directions, so they
  are balanced (half inside): random moves from a convex surface end up outside about
  twice as often.

### With normals, kept apart (`code/grid_normals`)

The method with normals is kept as a second, separate method (2026-12-15), so both can be
run and compared. `code/grid_normals/grid_optimize.py` and `targets.py` are
`code/grid`'s two files as they were at commit 02487f7 (2026-11-22), the last version with
normals; they share only the grid, the marching cubes and the optimizers with
`code/grid`. Normals enter in stage 1 (`h ∇f = n`), stage 2 (a normal term; the sign-term
points are moved along the normals), stage 3 (fit → target to the nearest point's tangent
plane), a cloud's inside/outside (the side of the nearest point's tangent plane) and the
classification samples (moved along the normals). A function's normals are `∇g`; a
cloud's come from its file (`x y z nx ny nz`) or are estimated by PCA of 16 neighbours,
oriented by propagation. Fits go to `data/fits/grid_normals/` and carry `"normals": true`.

```bash
python code/grid_normals/grid_optimize.py --points ellipsoid_long --model warp --dims 16
python -m pytest code/tests/test_grid_normals.py -q        # 7 tests, about 20 s
```

### Fit explorer: with and without normals (`code/explorer`)

Every target fitted by both methods with the same settings (defaults, seed 0): the 9
example functions, the 11 example clouds and the Stanford bunny and armadillo (clouds of
40 000, 10 000, 2 500 and 625 points), on 8³ and 16³ cells, scalar and warp, chamfer,
logistic, ES and GRPO: 896 fits, 73 min on the Mac (8 at a time, one thread each, so the
times compare). The scans' clouds with normals are `data/work/stanford/normals/*.xyz`:
the same points, with the scan mesh's normals (area-weighted vertex normals interpolated
at the point; by the ray vote, 99.9 % (bunny) and 98.7 % (armadillo) point outward).

```bash
python code/explorer/run_fits.py       # → data/explorer/fits/{normals,positions}/ (skips fits that exist)
python code/explorer/build_page.py     # → data/explorer/cubespline_fit_explorer_normals.html (about 3 min)
```

`build_page.py` measures both methods the same way, against the true surface: a function
(and a cloud, against the function it was sampled from) by `evaluate()` (mesh samples →
`|g| / |∇g|`, 20 000 surface samples → mesh, exact), a scan against its mesh (exact
point-to-mesh both ways, 20 000 samples each). The page is one file (15 MB, opens from
disk; three.js and the Draco decoder from a CDN): pick the targets (functions, clouds,
or bunny / armadillo and the number of points), A and B (model, grid, method, with
normals or positions only), then see a summary of what the normals change, the per-target
chart, both surfaces in 3D and a table of all fits.

Positions only ÷ with normals, geometric means of the RMS to the true surface (above 1:
better with normals), chamfer:

| targets | model | 8³ | 16³ | 16³ target → fit | 16³ fit → target | 16³ extra pieces (N / P) |
|---|---|---|---|---|---|---|
| functions (9) | scalar | 0.96 | 0.95 | 0.95 | 0.95 | 0 / 0 |
| functions | warp | 1.17 | 1.21 | 1.20 | 1.23 | 0 / 0 |
| example clouds (11) | scalar | 0.89 | 1.03 | 1.03 | 1.03 | 0 / 0 |
| example clouds | warp | 1.19 | 1.24 | 1.23 | 1.24 | 0 / 0 |
| scans (8) | scalar | 0.49 | 0.40 | 1.17 | 0.35 | 8 / 2 |
| scans | warp | 0.45 | 0.34 | 1.17 | 0.30 | 8 / 2 |

* On the example shapes the normals help the warp fits (1.2× lower RMS, lower on 10 of 11
  clouds at 16³) and change little for scalar ones.
* On the scans positions only is 2–3× better: the fits with normals cover the scan more
  closely (target → fit 1.17× lower) but make surface where there is none, extra pieces
  in all 8 at 16³. A point's side with normals is the side of the nearest cloud point's
  tangent plane, which is wrong in concave places away from the points (worst on the
  625-point clouds); the ray vote of the positions method does not have that problem.
* Logistic, ES and GRPO: on functions mixed (0.72–1.32); on the example clouds logistic
  warp is about 1.25× better with normals; on the scans positions only is 1.5–3× better,
  again by fit → target, while with normals target → fit is 1.5–2.3× lower at 16³.
* Time: positions-only chamfer takes 1.3–2.1× longer on functions, about 1.1× on clouds;
  positions-only classification of clouds and scans is 2–5× faster (the ray-vote labels
  are a lookup, the tangent-plane labels a nearest-point search).

## Grids as video (`code/compress`)

A grid fit stored as a short video: the vertex lattice cut into slices along z, one
frame per slice (33 frames of 33 × 33 at 32³), monochrome for G and YUV 4:4:4 for the
displacement (Dx, Dy, Dz) of the warp model. The values are quantized to 8–16 bits and
coded with ffmpeg (x264, x265, AV1 through libaom, FFV1 lossless). The decoded grid is
meshed (depth 2) and its surface compared with the original surface: RMS and maximum
point-to-mesh distance both ways, in cells, plus surface pieces and watertightness.

```bash
python code/compress/grid_video.py data/work/stanford/fits/bunny_10000:32:scalar:chamfer.json   # → data/compression/<fit>/
python code/compress/report.py data/compression > data/compression/summary.md
python code/compress/cloud_check.py --limit 0.02          # the error against the cloud after coding
python code/compress/viewer_page.py                       # → data/compression/grid_video_viewer.html
```

`viewer_page.py` decodes the saved bitstreams again (ffmpeg, decoding only) and writes one
HTML file of about 27 MB that opens straight from disk. Pick a fit, then two codings in the
rows **Left** and **Right** (codec, bit depth, frames, band, quality, stored signs; Left can
also be the fit itself). The page opens on AV1 10-bit tiled CRF 48 against CRF 24. It shows
both sizes and surface changes side by side, every run of the fit in a size-against-change
chart (click a point for Right, shift-click for Left), the two surfaces side by side (coloured
by their distance to each other, extra pieces ringed), the frames of the right run going into
the encoder and coming out of the decoder, and a table of all runs. Both choices stay when the
fit changes. It shows only runs that `grid_video.py` measured.
The page stores grids, not meshes, and meshes them itself with the same lattice, case table
(exported from `core.marching`), face decider and welding as `extract_topology`, only in the
candidate cells (a warp vertex is placed by regula falsi instead of bisection). Over 648 runs
of the 12 fits the face count matched the Python mesh on 645; on 3 it was 4 faces off (one of
them with one tiny piece fewer): quantized values make exact ties on a face saddle, where the
order of the floating-point sums decides. A surface takes about 25 ms (scalar) or 70 ms (warp).

**The band.** The surface depends on few of the values. A trilinear cell lies between
its smallest and largest corner value, so a cell whose corners share a sign has no
surface: for the scalar model only the corners of the cells with surface matter, the
other values only by their sign. Before coding, G is clamped to `[-T, T]`, `T` the
largest `|G|` on the band; the mesh is exactly the same and most of each frame becomes
flat. For warp, D matters at the corners of the candidate cells and G at the vertices
of the cells their warped boxes reach; D is set to 0 and G clamped elsewhere, and the
band is grown where the mesh changed (on the 12 fits below it never had to be). On the
32³ Stanford fits the band holds 11–17 % of G for scalar, and 23–33 % of G and 12–18 %
of D for warp; `T` is 0.3–0.8 against `max |G|` of 2.5–2.9.

**Results** (32³ fits of the bunny and the armadillo from 2500, 10000 and 40000 points;
bytes, geometric mean over the 6 fits of each model; the fits are 0.10–0.46 cells RMS
from their clouds):

| | scalar (35 937 values) | warp (143 748 values) |
|---|---|---|
| float32 | 143 748 | 574 992 |
| float32 + xz/zstd | 119 643 | 171 897 |
| band, float32 + xz/zstd (same mesh) | 35 377 | 101 584 |
| band, 8 bits + xz/zstd (≤ 0.0074 cells) | 9 524 | 25 001 |
| best video, ≤ 0.02 cells | 6 343 (AV1 10 bits, slices tiled into one image) | 26 573 (x264 10 bits) |
| best video, ≤ 0.05 cells | 3 620 (AV1 10 bits, tiled) | 14 363 (AV1 12 bits) |
| without the band, ≤ 0.01 cells | 18 342 (AV1 10 bits, lossless) | 49 666 (10 bits + xz/zstd) |

* The band does most of the work: 3.4× (scalar) on its own with no change at all, and
  at the same surface change the files without it are 2–5× larger.
* Video codecs win over quantization + xz/zstd only when some change is allowed: at
  ≤ 0.02 cells AV1 is 1.5× smaller than 8 bits + xz/zstd, at ≤ 0.05 cells 2.6×. Near
  lossless, 8 bits + xz/zstd is as small as any codec. The smallest AV1 files are
  about 850 bytes whatever the content (headers and the frames' fixed costs).
* At ≤ 0.02 cells the RMS to the cloud changes by at most 1.2 % (bunny, 10000 points,
  scalar: 0.2004 → 0.2028 cells; 4.7 KB for bunny 40000 scalar, 30× smaller than
  float32). `cloud_check.py` runs `evaluate` at depth 3 on one file per fit.
* Warp costs 2.6–4.2× the bytes of scalar at the same change, and at 32³ its fits are
  at most 10 % closer to the clouds (0.201 vs 0.200 cells for bunny 10000, 0.097 vs
  0.108 for armadillo 40000): per byte, scalar is the better model at this resolution.
* Topology. The decoded surfaces were always watertight. Coding adds tiny surface
  pieces (8 faces of about 94 000 on the bunny) where a face with alternating corner
  signs connects the other way; storing the signs of G losslessly (590–840 bytes; the
  `+ signs` rows) does not prevent them, since the vertex signs do not change there.
  The report shows the pieces next to the sizes instead of requiring them.
* Tiling the slices into one image is slightly better than the video for AV1 at
  ≤ 0.02 cells (6.3 KB vs 7.7 KB) and the same at ≤ 0.05. The quality steps of the
  sweep are coarse (AV1 crf 0, 12, 24, …), so the sizes at a limit are upper bounds.
* This ffmpeg build (MacPorts, 9.0.2) has x265 in 8 bits only, and x265's lossless mode
  changed a few values by 1 when B-frames were on; lossless x265 runs use
  `bframes=0`.

### Against triangle meshes (`mesh_baseline.py`, `compare_page.py`)

The same shapes stored as triangle meshes: the scan simplified by quadric edge collapse
(pyfqmr) to 125–128 000 triangles (and all of them), stored with Draco (DracoPy,
compression level 10, 7–16 bits per coordinate). Everything is measured against the scan
itself, not the point cloud: the meshes, each fit stored exactly, every coded run without
stored signs (decoded from the saved bitstreams, meshed at depth 2) and each fit's own
marching-cubes mesh stored with Draco. The measure is the RMS distance both ways, from
100 000 points spread over each surface, exact point-to-triangle (pymeshlab), in cells.

```bash
OMP_NUM_THREADS=4 python code/compress/mesh_baseline.py   # → data/compression/mesh_baseline.json, .png (about 35 min)
OMP_NUM_THREADS=4 python code/compress/compare_page.py    # → data/compression/grid_vs_mesh.html and grid_vs_mesh_files/
```

`compare_page.py` computes everything the page shows, in Python: the surfaces (each
fit, and of each fit the runs on its size/distance front, AV1 10-bit tiled at every CRF
and the run in the table below; every mesh), the distance of each of their vertices to
the scan, pieces, fronts and the table. Each surface is one Draco file in
`grid_vs_mesh_files/`, loaded when it is shown, so the page opens from disk. Pick A and B
(a mesh by triangles and bits, a grid by points, model and coding, the exact grid or the
scan) and see their numbers, the size-against-distance chart and the two surfaces
coloured by distance to the scan. Large triangles are split into smaller flat ones for
the colours, since a coarse mesh's error is inside its triangles. torch must be imported
before pymeshlab, or torch crashes (two OpenMP runtimes).

For each fit: its distance to the scan, the smallest coded run within 10 % of it, and
the smallest mesh at the same distance (bytes):

| fit | fit (cells) | smallest video | smallest mesh | video ÷ mesh |
|---|---|---|---|---|
| bunny 2500 scalar | 0.234 | 1 617 | 821 (499 triangles, 7 bits) | 1.97 |
| bunny 10000 scalar | 0.095 | 2 833 | 1 320 (999, 7) | 2.15 |
| bunny 40000 scalar | 0.075 | 3 216 | 2 144 (1 999, 7) | 1.50 |
| armadillo 2500 scalar | 0.357 | 638 | 441 (250, 7) | 1.45 |
| armadillo 10000 scalar | 0.099 | 2 647 | 1 150 (1 000, 7) | 2.30 |
| armadillo 40000 scalar | 0.080 | 2 889 | 1 914 (2 000, 7) | 1.51 |
| bunny 2500 / 10000 / 40000 warp | 0.216 / 0.089 / 0.072 | 12 370 / 15 315 / 14 951 | 821 / 1 583 / 2 144 | 15.1 / 9.7 / 7.0 |
| armadillo 2500 / 10000 / 40000 warp | 0.321 / 0.089 / 0.063 | 7 951 / 12 793 / 9 133 | 441 / 1 914 / 2 342 | 18.0 / 6.7 / 3.9 |

* At the accuracy of the 32³ fits a simplified mesh with Draco is smaller: 1.5–2.3×
  for the scalar grids, 3.9–18× for warp. Only on the bunny, between 804 and 1 217
  bytes, is a scalar grid closer to the scan than any mesh of that size: about the
  smallest AV1 file, against meshes of at most 499 triangles.
* The grids stop at their fit: 0.062–0.079 cells at best (40 000 points; 0.2–0.3 % of
  the height). A mesh gets there with 2 000–4 000 triangles in 2.1–4.1 KB and keeps
  going: 0.01 cells at 34 KB (bunny) and 60 KB (armadillo).
* A fit's own mesh (about 65 000–95 000 triangles) stored with Draco takes 24–45 KB at
  the same distance, 9–53× the scalar grid as video and 2–4× the warp grid. The grid
  stores that surface well; the surface just has far more triangles than the shape needs.
* Against the scan the fits are 0.06–0.36 cells off, against their clouds 0.10–0.46:
  the cloud numbers include the nearest-point floor. The bunny scan has holes in its
  base, which the closed grid surfaces cover; that adds to their surface → scan side.
* The meshes are simplified from the whole scan (35 000 and 173 000 vertices), the grids
  were fitted to 2 500–40 000 points, so this compares storage at equal accuracy, not
  reconstruction from a cloud; and only 32³ grids.

## cubefit: OBJ files to a grid (`cubefit/`)

An application in its own folder, documented in [cubefit/README.md](cubefit/README.md):

- **Input:** one or more OBJ files, fitted as one shape. They are read as a triangle soup (no connectivity is used) or as a point cloud.
- **Fit:** a scalar or warp grid of 8-128 cells per side, with any of the grid methods, with or without normals. Normals are estimated: the line from the triangle or PCA, the direction from the inside/outside test. Optionally coarse to fine (exact refinement between levels).
- **Output:** the field (`.field.npz`), the mesh at a chosen depth (optionally trimmed where the input has gaps) and a report.
- **Viewer:** Polyscope, showing the whole grid (vertex values and signs, displacements, crossed cells, the value volume, one cube) and running fits in the background.

It imports `code/grid` and `code/grid_normals` and copies nothing from them.

For 64³ and 128³ the shared code bounds its memory without changing any result:
- the mesher keeps only the lattice points it uses and can mesh a part of the cells;
- distance searches run in blocks of 50M entries (`core.geometry.block_rows`, `nearest_k`).

## GeomScrabble3D (`code/geomscrabble3d`)

A small transformer is to build a grid surface one cube at a time, like tiles in
Scrabble: each new cube must agree with the corners of the cubes already placed. Step 1
is the board, `board.py`: the rules of the game, no learning. Scalar grids, any n³ (the
first model will use 8³).

**The rules.**
* A cube is a cell with its 8 corner values. A corner shared with a placed cube is
  *known* (copied, never chosen again); the others are *free*. With the border rule (the
  default) a free corner on the border of the box is *outside*: free, but ≥ 0, so the
  surface closes inside the box.
* Only cubes with surface are placed (corners of both signs). A face of a placed cube
  whose 4 corners have both signs is *open*: the surface crosses it, so the cube behind it
  must be placed. The move enters that cube through the open face, so the face's 4
  corners are known and the free ones are on the far face (fewer when other placed
  cubes fixed some).
* Moves take the oldest open face first (breadth-first; a cube's faces in the order
  −x, +x, −y, +y, −z, +z). When no open face is left the piece is closed, watertight
  inside the box; a start begins the next piece.
* The order depends only on the starts and the values placed, so a game replays from its
  values (`Game.replay`): the training sequences and generation follow the same rules.

`walk(G)` plays the game with a grid's own values. Every cube with surface is reached (a
crossed grid edge joins the 4 cubes around it through open faces), and the grid rebuilt
from the placed cubes (`Game.grid_values`: every other vertex takes the side of the
vertices it shares a cell with) gives the same mesh as the original. `Game.to_arrays` is
the sequence: per move the cell, the parent move and direction, the state of the 8
corners and their values.

```bash
python code/geomscrabble3d/board.py data/explorer/fits/positions/*:8:scalar:chamfer.json
python -m pytest code/tests/test_geomscrabble3d.py -q     # 20 tests, about 2 s
```

On 84 scalar chamfer fits of the fit explorer (8³ and 16³ positions only, 8³ with
normals) every walk reached all cubes with surface and rebuilt the same mesh. The scans
reach the box and are walked without the border rule (4–96 open faces on the box); three
8³ scan fits with normals have a second piece. A shape is 24–224 cubes at 8³ (median 85)
and 94–903 at 16³ (median 360). Free corners per cube, 8³ positions-only fits:

| free corners | 0 | 1 | 2 | 3 | 4 | 8 (a start) |
|---|---|---|---|---|---|---|
| cubes | 3 % | 32 % | 42 % | 5 % | 17 % | 1 % |

About 2 values per cube: 1.9–2.0 on the scans and the large sphere, up to 2.6 on the smallest shapes.

### The model (`tokens.py`, `model.py`, `play.py`, `train.py`)

**Values.** The values have no meaning of their own; only the surface G = 0 counts, and
it does not change when G is multiplied by a positive number. That free scale is fixed by
dividing G by the median |∇G| per cell over the cells with surface (a choice of units: G
then changes by about 1 per cell near the surface). Each value then becomes one of 256
levels over ±3 (step 0.023): 128 below
0 and 128 at or above, so a level never changes a sign. The grid is quantized before the
game is played, so the moves are those of the original grid.

**Tokens.** Per move two tokens: a *move* token (the cube about to be placed: its known
values, the state of each corner, the direction it came from) and a *cube* token (the
placed cube's 8 values). A token's 512-vector comes from its numbers only (a small MLP
per kind).

**Transformer.** Decoder-only, 8 layers, 8 heads, d = 512 (26 M parameters), float32.
Position enters only in attention, as 3D rotary encoding: in each head of 64 dimensions,
3 × 10 pairs are rotated by the cell index along x, y and z (1 to 0.05 radians per
cell), so the score between two tokens depends on their offset, not on where they are
(tested: shifting every cell gives the same predictions). Causal: a move sees the cubes
placed before it, not its own. At a move token the free values are predicted one after
another in corner order, each from the move's vector plus the values known so far, as a
distribution over the 256 levels; a corner that must be outside gets only the levels ≥ 0.

**Playing** (`play.py`): the board's game with the model as the player (the most likely
level, or sampled with a temperature); the game decides where the next cube goes and
when the surface is closed. `compare` checks a played game against a target: the same
moves and levels, and the distance between the surfaces in cells.

```bash
python code/geomscrabble3d/train.py --fit data/explorer/fits/positions/torus_medium:function:8:scalar:chamfer.json \
    --out data/geomscrabble3d/runs/one_torus      # model.pt, log.txt, result.json, a picture
python -m pytest code/tests/test_geomscrabble3d_model.py -q    # 8 tests, about 2 s (tiny models, CPU)
```

Options: `--symmetries` (each game one of the 48 rotations / reflections), `--random-starts`,
`--steps`, `--batch`, `--lr`, `--d`, `--layers`, `--heads`, `--device` (default: the Mac GPU,
MPS). Training stops when every free value is the most likely level at 3 evaluations in a
row.

**One shape (step 2).** Trained on one 8³ scalar fit, then played from the same start
cube; the model chooses every value, the start cube's 8 included (Mac M1 Max, MPS):

| shape | cubes | free values | steps to 100 % | time | played | surface to the original |
|---|---|---|---|---|---|---|
| torus_medium | 86 | 183 | 200 | 8 s | identical: all moves and levels | 0.0025 cells RMS (the levels alone: 0.0025) |
| bunny_10000 (scan) | 196 | 383 | 200 | 9 s | identical | 0.0061 cells RMS (0.0061) |

So the whole path works: tokens, the 3D rotary attention, the corner-by-corner head and
the game; the only error left is the 256 levels. Their largest effect is 0.14 cells on
the bunny, where both ends of an edge are within a step of 0: levels finer near 0 would
help. One model on several shapes needs something to choose between them (the start cube
alone cannot): conditioning or sampling, with the many shapes of step 3.

### Many shapes, rotated and moved (`shapes.py`, `data.py`, `evaluate.py`)

**The shapes.** 1–3 primitives (sphere, ellipsoid, box with rounded edges, torus,
capsule, cylinder) with random sizes, turned and placed near the first one, combined by
union, smooth union, difference or intersection. The grid's values are the shape's
signed distance (exact for the primitives, a bound for the combinations) sampled at the
vertices: a quick way to make many grids, not the best values for the surface (a fit
places it about 3× nearer, see "From point clouds"). Then the whole shape
is turned by a uniform random rotation (any angle: the grid has fixed axes, so every
rotation gives other values), scaled to a largest half-extent of 0.3–0.8 of the box,
centred and moved by a random shift of up to 1 cell per axis (any fraction of a cell: a
whole-cell shift only changes how near the border is, since the model sees offsets, not
places; a fraction of a cell changes every value). A shape is kept if it stays inside the
box, is one piece (game and mesh) and has at least 2n cubes with surface. Shape i of a
dataset comes from the random generator seeded with (seed, i), so it can be made again.

```bash
python code/geomscrabble3d/data.py --shapes 100000 --seed 0 --out data/geomscrabble3d/datasets/train8.npz   # 5 min, 8 cores
python code/geomscrabble3d/data.py --shapes 2000 --seed 1 --out data/geomscrabble3d/datasets/val8.npz
python code/geomscrabble3d/train.py --data data/geomscrabble3d/datasets/train8.npz \
    --val data/geomscrabble3d/datasets/val8.npz --out data/geomscrabble3d/runs/shapes8 --batch 64 --steps 10000
python code/geomscrabble3d/evaluate.py data/geomscrabble3d/runs/shapes8 --val data/geomscrabble3d/datasets/val8.npz
python -m pytest code/tests/test_geomscrabble3d_data.py -q     # 6 tests, about 4 s
```

At 8³ the 100 000 training shapes are 7.3 M moves (16–263 per shape, median 66) and
15.5 M free values; the file is 59 MB. Training takes batches of 64 games of similar
length (little padding) at about 9 000 moves/s on the M1 Max (13 min per pass over the
data), keeps the checkpoint with the lowest validation loss, then runs `evaluate.py`:

* **bits**: teacher-forced cross-entropy on all 2 000 validation shapes, in bits per free
  value and per shape, against the levels' frequencies alone (no context) and 8 bits;
  with an arithmetic coder this is the size the model would code a shape in.
* **completion**: the first half of a validation game is placed as recorded, the model
  plays the rest (the most likely level): is the surface closed, the same as the target,
  how far from it (cells).
* **samples**: the model plays from a validation game's start cube alone, sampling at
  temperature 1: closed, consistent, one piece, watertight; a picture of 12.

**Results at 8³** (10 000 steps of 64 games, 96 min on the M1 Max; `data/geomscrabble3d/runs/shapes8`,
pictures `samples.png` and `completions.png` there):

| measure | result |
|---|---|
| bits per free value, 2 000 validation shapes | **3.00** (the levels' frequencies alone 6.82, raw 8) |
| bits per shape | 472, for 157 free values (59 bytes) |
| sign of a free value right | 97.7 % |
| most likely level exactly right | 33 %; 2.4 levels off on average (0.06 cells) |
| completion, first half given (32 shapes) | closed 100 %; surface to the target median 0.055 cells (mean 0.11); a torus's hole is completed |
| samples from a start cube, temperature 1 (32) | closed 100 %, watertight 100 %, one piece 94 %, median 36 cubes |

The validation loss was still falling at the last step (3.04 → 3.01 bits over the last
1 000 steps), with no overfitting: longer training should give more. The samples are
smaller and simpler than the training shapes (median 36 cubes against 66; blobs, no
holes among the 12 drawn): nothing asks a sample for a size, and closing the surface is
always a legal move. Next: longer training; conditioning (a size, a coarse shape or a
point cloud); 16³; warp grids with |D| ≤ 0.5 cell.

### Conditions and the generation report (`generation.py`)

The plan for generating from a text, an image or a point cloud is a small encoder per
kind of input whose output is a few **condition tokens** before the first move; the game
and the decoder stay as they are. Step 0 is the smallest such condition, the shape's
**size** (its number of cubes), with the report that every later condition is measured by.

* **Condition tokens** (`Config.cond`): `"size"` makes one token from log(cubes / 64) (a
  small MLP); a learned "no condition" token replaces it for 15 % of the training games
  (`--cond-drop`), so the same model also samples without a size. The tokens sit at the
  start cube in the 3D rotary encoding: a move sees them at its offset from the start, so
  the model still sees no absolute position (`test_the_size_reaches_every_move...`: the
  predictions do not change when the whole game is moved). With the tokens at (0, 0, 0),
  as first written, a move could read its absolute cell from them.
* **Start head**: with a condition there is no real shape to take the start cube from,
  so the model picks it: a distribution over the n³ cells from the last condition token,
  trained with the start cube's cross-entropy (`--start-weight`). This is the only place
  where the model knows an absolute cell (where in the box to begin).
* **Fine-tuning** (`--init`): the conditioned model starts from `shapes8` (the decoder's
  weights; the condition MLP, the no-condition token and the start head are new).
* **Batched play** (`play.play_batch`): all games take one transformer call per move
  (64 games in about 5 s; the earlier tokens are computed again at each move, there is no
  cache). It plays exactly as `play` (test).

`generation.py` scores a set of samples against real shapes the model never saw
(validation games [0, N); [N, 2N) give the sizes and start cubes asked for; [2N, 3N) are
a second real set, the reference row: what the numbers are for real against real):

* **valid**: closed, consistent, watertight, one piece, and at least 2n cubes (the
  smallest training shape);
* **realistic**: cubes, volume and area (cells), genus (holes, from V − E + F of the
  mesh), the principal lengths and their ratios, sphericity; each with its
  Kolmogorov–Smirnov distance D to the real shapes' (0 the same, 1 no overlap);
* **set scores** on the Chamfer distance in cells between 256 surface points per shape,
  centred and turned to their principal axes (sign by the third moment), so a rotated or
  shifted copy is the same shape and sizes count: **1-NNA** (samples and real shapes
  pooled, each labelled by its nearest neighbour's set; 50 % is best, the sets cannot be
  told apart), **coverage** (the share of real shapes that are some sample's nearest),
  **MMD** (a real shape's nearest sample, on average, in cells);
* **new**: each sample's distance to its nearest training shape (10 000 of them),
  against the same for the reference shapes;
* **open faces** after each move, and the share of games not yet closed; with a size,
  the cubes asked for against those generated.

```
python code/geomscrabble3d/train.py --data data/geomscrabble3d/datasets/train8.npz \
    --val data/geomscrabble3d/datasets/val8.npz --out data/geomscrabble3d/runs/size8 \
    --init data/geomscrabble3d/runs/shapes8/model.pt --cond size --steps 4000 --batch 64 --lr 2e-4 --warmup 200
python code/geomscrabble3d/generation.py --val data/geomscrabble3d/datasets/val8.npz \
    --train data/geomscrabble3d/datasets/train8.npz --out data/geomscrabble3d/generation/step0 \
    --setting shapes8 data/geomscrabble3d/runs/shapes8/model.pt given-start \
    --setting "size8, no size" data/geomscrabble3d/runs/size8/model.pt none \
    --setting "size8, size" data/geomscrabble3d/runs/size8/model.pt size
python -m pytest code/tests/test_geomscrabble3d_generation.py -q   # 7 tests, about 3 s
```

**Results at 8³** (`size8`: 4 000 steps of 64 games from `shapes8`, 38 min; report in
`data/geomscrabble3d/generation/step0`: `report.md`, `generation.json`, `measures.png`,
`open_faces.png`, `size.png`, galleries; 500 shapes per row, temperature 1, 3.5 min):

| | `shapes8` (real start cubes) | `size8`, no size | `size8`, size asked | real (reference) |
|---|---|---|---|---|
| bits per free value (validation) | 3.01 | 2.83 | 2.81 | |
| valid (closed, watertight, one piece, ≥ 16 cubes) | 90 % | 91 % | 91 % | 99 % |
| one piece | 92 % | 93 % | 93 % | 99 % |
| median cubes (real 68) | 39 | 41 | 56 | 69 |
| with a hole (real 12 %) | 1 % | 2 % | 2 % | 11 % |
| KS distance: cubes, volume | 0.31, 0.30 | 0.40, 0.38 | **0.12, 0.12** | 0.05, 0.06 |
| KS distance: sphericity, flatness | 0.22, 0.17 | 0.19, 0.17 | 0.23, 0.16 | 0.04, 0.04 |
| 1-NNA (50 % best) | 66.2 % | 71.4 % | **65.6 %** | 49.8 % |
| coverage | 39.8 % | 38.0 % | **45.8 %** | 53.2 % |
| MMD (cells) | 0.275 | 0.277 | 0.270 | 0.241 |
| to the nearest training shape, median (cells) | 0.18 | 0.19 | 0.23 | 0.23 |

* **The size works, but falls short.** Generated against asked-for cubes correlate at
  0.84; the median sample has 0.84 of the cubes asked for (0.89 for the smaller half of
  the sizes, 0.78 for the larger), 25 % are within 10 %. The size distribution moves from
  KS 0.31 to 0.12, coverage from 40 % to 46 %. Knowing the size is worth little to the
  values (2.83 → 2.81 bits); most of the gain over `shapes8` is the extra training.
* **Still closing early**: the games-not-yet-closed curve (`open_faces.png`) sits left of
  the real one even with the size; with no size the open faces stay at about 9 against
  the real 13-15.
* **Shapes, not only sizes, differ**: holes 2 % against 11 %, one piece 93 % against
  99 %, sphericity KS about 0.2 in every row. The real shapes have a peak at principal
  ratios 1 and sphericity 0.95-1 (spheres and other round shapes, `measures.png`) that no
  model makes: their samples are always a little lopsided. 1-NNA 66 % against the reference 50 %: a
  nearest-neighbour test still tells samples from real shapes two times in three.
* **Not copies**: samples are as far from their nearest training shape as new real
  shapes are (0.18-0.23 against 0.23 cells; smaller shapes are nearer to everything).

Next: the closing bias (guidance with the size, `logits_size + w (logits_size -
logits_none)`; or the number of cubes still to place as a running condition), holes
(the torus and the difference recipes), then the point-cloud condition.

### From point clouds (`clouds.py`, `cloud_eval.py`)

Step 1 of the conditions: build the 8³ grid of a shape from a point cloud of its surface.

* **Clouds** (`clouds.py`): the random shapes are fields whose zero set is the exact
  surface, so the points are exact: a 32³ mesh of the field, sampled uniformly by area,
  then 3 Newton steps onto f = 0 (|f| ≈ 1e-16; stored as float16, 0.002 cells). The
  datasets `clouds8_train.npz` (100 000 shapes, seed 0) and `clouds8_val.npz` (2 000,
  seed 1) are the same shapes as `train8`/`val8`, each with 512 points (10 min, 309 MB).
* **Start**: a cloud gives no start cube, so a cloud game starts in the cell with
  surface that holds the most points (`densest_cell`; `board.walk(first=...)`), and the
  model is started in the densest cell of the cloud it is given (the same cell for 95 %
  of the full 512-point clouds, 26 % for 128 points: then the model starts elsewhere than
  in training, any cell with surface is a valid start).
* **Cloud tokens** (`Config.cond = "cloud"`): one token per cell that holds points, from
  the points' offsets to the cell's centre (a PointNet: an MLP per point, the maximum over
  the cell, an MLP), at its cell in the rotary encoding, so a move sees the points at
  their offset from it and the model still sees no absolute position (test: moving the
  game and the cloud together changes nothing, moving the cloud alone does). The cloud
  tokens see each other both ways; padding of clouds of different sizes changes nothing
  (test).
* **Views in training** (`random_view`): per game and batch a new view of its 512
  points: a count log-uniform in 32-512, Gaussian noise uniform in 0-0.1 cells for half
  of the clouds, and one half of the shape (cut by a random plane through the centroid)
  for a quarter of them.

`cloud_eval.py` takes fresh exact clouds of validation shapes in six views (64, 256 and
2048 points; 256 with noise 0.05 and 0.1 cells; one half of 512 points), lets the model
build the grid (the most likely level for each value) and measures the distance to the
exact surface (a 32³ mesh of the field; 4000 points on each surface, both ways, in cells).
For reference, the dataset's own 8³ grid (the exact field sampled at the vertices, 256
levels): what the model was trained to imitate. It is not a floor: fitted values place
the trilinear surface about 3× nearer.
The baseline is the project's grid fit (`code/grid`, scalar 8³, chamfer method, positions
only, ray-vote inside/outside) of the same cloud in the same box.

```
python code/geomscrabble3d/clouds.py --shapes 100000 --seed 0 --out data/geomscrabble3d/datasets/clouds8_train.npz
python code/geomscrabble3d/clouds.py --shapes 2000 --seed 1 --out data/geomscrabble3d/datasets/clouds8_val.npz
python code/geomscrabble3d/train.py --data data/geomscrabble3d/datasets/clouds8_train.npz \
    --val data/geomscrabble3d/datasets/clouds8_val.npz --out data/geomscrabble3d/runs/cloud8 \
    --init data/geomscrabble3d/runs/shapes8/model.pt --cond cloud --steps 4000 --batch 64 --lr 2e-4 --warmup 200
python code/geomscrabble3d/cloud_eval.py --model data/geomscrabble3d/runs/cloud8/model.pt \
    --val data/geomscrabble3d/datasets/clouds8_val.npz --out data/geomscrabble3d/clouds/eval --shapes 200 --baseline 100
python -m pytest code/tests/test_geomscrabble3d_clouds.py -q   # 5 tests, about 5 s
```

**Results at 8³** (`cloud8`: 4 000 steps of 64 games from `shapes8`, 98 min (1.1 s per step: the
cloud tokens add about 100 per game); validation 3.02 bits per value and still falling.
`data/geomscrabble3d/clouds/eval`: `cloud_eval.json`, `examples.png`, `baseline.json`.)
Distance to the exact surface, RMS in cells (median; "bad": over 0.25 cells), 200 shapes
for the model, the first 100 for the grid fit; valid = watertight and one piece:

| cloud | model | model bad | grid fit | fit bad | model nearer | valid, model / fit | bits per value |
|---|---|---|---|---|---|---|---|
| 64 points | **0.227** | **36 %** | 0.259 | 51 % | **60 %** | **98 %** / 76 % | 2.96 |
| 256 points | 0.191 | 26 % | **0.070** | **8 %** | 8 % | 98 % / 100 % | 2.86 |
| 2048 points | 0.189 | 28 % | **0.046** | **0 %** | 0 % | 96 % / 100 % | 2.83 |
| 256, noise 0.05 cells | 0.188 | 22 % | **0.081** | **13 %** | 14 % | 98 % / 98 % | 2.87 |
| 256, noise 0.1 cells | 0.177 | 23 % | **0.136** | 21 % | 31 % | 98 % / 96 % | 2.91 |
| one half (~256) | 0.502 | 95 % | **0.444** | 91 % | 31 % | 95 % / 100 % | 3.03 |
| 1 point | no surface | | | | | | 3.29 |
| the dataset's 8³ grid of the exact field | 0.143 | | | | | 100 % | |

* **The model reaches about the grids it imitates, which are worse than a fit.** Its
  surfaces are 0.19 cells off, its training grids (the field sampled at the vertices)
  0.143; the grid fit of 2048 clean points is 0.046, 3x better than those grids: fitted
  values place the trilinear surface better than sampled ones. More points do not help
  the model (256 and 2048 the same; it was trained on at most 512).
* **It wins on sparse clouds**: with 64 points it is nearer on 60 % of the shapes, bad on
  36 % against 51 %, and 98 % valid against 76 % (the fit's ray vote fails with few points:
  extra pieces, holes filled; `examples.png` shows three such fits at 256 points, among
  the fit's 8 % bad ones there). With noise 0.1 the two are close.
* **Half clouds**: both are poor (about half a cell); the model does not yet make a
  plausible hidden side.
* **What the cloud is worth**: 3.29 bits per value from one point, 2.83 from 2048 points;
  with one point the model makes no surface at all.
* **Speed**: the model plays 200 shapes in 40-100 s (0.2-0.5 s each, batched, no cache),
  the grid fit takes 5-20 s per shape.

Next: train on better grids (values fitted to the exact surface: 0.05 cells off instead
of the sampled grids' 0.14; `fitted.py --pilot` tried it on 300 shapes); longer training (the loss was still
falling); and the model's grid as the start of the grid fit (its topology from few
points, the fit's accuracy).
