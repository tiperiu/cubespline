# cubefit: OBJ files to a cubespline grid

`cubefit` fits a cubespline grid to one or more OBJ files and saves two things: the field, natively, and its mesh at a depth you choose. It shows the input, the fit and the whole grid in a Polyscope viewer. The fit is a best fit: the grid's values are optimized until the isosurface matches the input. They are never set by evaluating a distance function at the corners, and they have no meaning of their own.

The fitting is the project's own code in `../code`, imported, not copied:
- `code/grid`: the fit with positions only;
- `code/grid_normals`: the fit with normals;
- the shared grid, mesher and optimizers.

`cubefit` reads the input, builds the inside/outside test, estimates normals, chains the methods' stages, adds the hierarchical levels and writes the files.

## Contents

- [Quick start](#quick-start)
- [Input: triangle soups and point clouds](#input-triangle-soups-and-point-clouds)
- [Inside and outside, and gaps](#inside-and-outside-and-gaps)
- [The grid and the levels](#the-grid-and-the-levels)
- [Methods](#methods)
- [Options and defaults](#options-and-defaults)
- [Output](#output)
- [The viewer](#the-viewer)
- [Test data](#test-data)
- [Results and times](#results-and-times)
- [Tests](#tests)
- [Files](#files)
- [Limits](#limits)

## Quick start

Run these from the project folder, with `.venv/bin/python`.

```bash
python cubefit/fit.py cubefit/data/bunny_soup.obj                      # scalar 32^3, chamfer
python cubefit/fit.py cubefit/data/torus_soup.obj --model warp --res 16
python cubefit/fit.py cubefit/data/two_parts/*.obj                     # several files, one shape
python cubefit/fit.py cubefit/data/torus_cloud.obj --normals           # with estimated normals
python cubefit/fit.py cubefit/data/bunny_soup.obj --res 128            # hierarchical 16 -> 128
python cubefit/fit.py cubefit/data/open_sphere_soup.obj --inside winding --trim 1.5
python cubefit/fit.py --remesh cubefit/results/X.field.npz --mesh-depth 3
python cubefit/viewer.py                                               # pick inputs and fits in the window
python cubefit/viewer.py --field cubefit/results/X.field.npz           # open a saved fit
python cubefit/viewer.py --folder ~/models                             # inputs from ~/models, fits to ~/models/cubefit_results
```

- **Help:** `python cubefit/fit.py --help` lists every option with its default.
- **Output:** results go to `cubefit/results/`, which git ignores; `--out` chooses another folder.

## Input: triangle soups and point clouds

`--as auto|soup|points` (default `auto`) sets how a file is read.

- **Point cloud:** a file without faces is a point cloud. `--as points` reads only the vertices, even when the file has faces.
- **Several files:** several files are always **one shape**. Their triangles or points are put together and fitted as one surface.
- **OBJ support:**
  - read: `v` and `f` lines; polygons are fanned into triangles; `a`, `a/b`, `a//c` and `a/b/c` forms; negative indices;
  - ignored: everything else, including `vn` and the corner order.

**A soup is assumed, never a connected mesh.** Vertices need not be shared, and triangles may be in any order, flipped, duplicated, overlapping or leave gaps. No step uses connectivity or the file's orientation:

- **Sample points:** points are sampled on the triangles uniformly by area, and each knows its triangle.
- **Normals:** where normals are used, they are **estimated**.
  - The normal line of a soup point is its triangle's plane; of a cloud point, the PCA of its 16 nearest points.
  - Which way it points comes from the inside/outside test (`shapes.orient_normals`). The test field is compared a small step to each side; where both sides agree (a part thinner than two steps), the nearest decided points vote.
  - The flipped-third sphere soup gets 99.5 % of its normals pointing out (test).
- **Distances:** distances to a soup are exact, measured to its triangles (`pipeline.SoupDistance`), not to sample points, so the error of a soup fit has no sampling floor. Distances to a point cloud are to the nearest point, as in `code/grid`; that measure has a floor, `rms_floor` in the report.
- **Internal walls:** a point with the inside on both of its sides is not on the shape's surface, for example where parts overlap. `--drop-internal` removes such points; it is on by default with several files.

## Inside and outside, and gaps

Every method needs to know what is inside: an isosurface is always closed inside the grid, so a gap in the input is always filled by something. `--inside` chooses how:

| `--inside` | how | gaps | overlapping parts |
|---|---|---|---|
| `rays` | the project's 26-ray parity vote on a voxel shell around the points (`code/grid/inside_outside.py`) | a gap misleads only the rays through it | read as outside where they overlap |
| `flood` | the same shell, flood fill from the border | the outside leaks through any gap wider than the shell | fine |
| `winding` | generalised winding number of the triangles (Jacobson et al. 2013); for clouds, of oriented points with an area each (Barill et al. 2018) | closes large gaps | fine (inside counts as > 1/2) |

The default, `auto`, is `winding` for a soup in several files (files often overlap) and `rays` otherwise.

- **How winding gets oriented triangles:** the winding number needs every triangle facing out. A soup's triangles are first turned out by the ray test, at their centres. With several files, each file is turned out by a ray test of that file alone: the ray test of the whole reads the overlap as outside and would turn the walls inside it the wrong way. The windings of the files then add up. With `--winding-orientation file`, the file's orientation is used instead.
- **Where it is computed:** on a lattice of up to `--winding-voxels` (default 96) per axis, using the GPU if there is one, and exactly at points within a voxel of the input.
- **`--close-gaps N`:** widens the ray and flood shell so it bridges gaps up to N cells wide.

**Open or gappy models: `--trim D`.** The field and its mesh are always closed. `--trim D` removes the mesh triangles farther than D cells from the input, which are the surface the fit had to invent over gaps.
- The saved mesh is then open.
- The saved field is always complete.
- The default is 0, which keeps the closed surface.
- Trimming is on a half-cell voxel grid, so it is good to about half a cell.

`open_sphere_soup.obj` shows the difference:
- with `flood`, the centre reads as outside: the outside leaked in through the hole;
- with `winding` it is inside;
- with `--trim 1` the mesh is open over the hole (tests).

## The grid and the levels

`--res 8|16|32|64|128` is the number of cells along the longest side of the input's bounding box. The other sides get as many cubic cells as they need.
- **Margin:** `--margin` (default 1) empty cells of the first level are left on every side.
- **Models:** `--model scalar` (a value per vertex) or `warp` (a value and a displacement D per vertex, in cells).

**Hierarchical (`--hierarchical`):** on by default from 64³; `--no-hierarchical` turns it off.
1. **The first level** has `--start-res` (default 16) cells and is fitted with the chosen method.
2. **Each next level** has twice the cells per axis. It starts from the previous field, refined exactly (`field.refine`):
   - a trilinear function on a half-size cell is trilinear;
   - D, in cells, doubles;
   - so the refined grid holds the **same** field, for scalar and for warp (test).
3. **At each level** the field is scaled to cell units at the surface, then the Sampson fit and the chamfer refinement run.
   - The scaling matters: the refined field, scaled to RMS 1, has a slope at the surface about 30 times below one per cell, so the chamfer's Adam steps (lr 0.001) were too large and made extra pieces.

**Bubbles (`--bubble-cells 1`):** the Sampson fit sometimes leaves a small piece of surface where there are no input points, for example 8 triangles 1.8 cells off the bunny's ear, next to a good surface. Such pieces cost the fit its keep: the result adds pieces and would be rejected.
- After stage 2, a piece whose triangles are a median of more than `--bubble-cells` cells from the input is removed.
- The corners of the cells it passes through take the side the inside test gives them, and the field is checked again.
- A piece the inside test agrees with (a real separate part) stays.
- On the bunny at 32³ this turned a rejected stage 2 (2 pieces) into a kept one: 3.9e-3, against 10.1e-3 before the stage.

Each level only fixes what the coarser grid could not show. The fit points, labelled points and samples per step are sized for each level.

Without levels, 64³ and 128³ fit directly. The start then needs every vertex's distance to the input (2.1 million vertices at 128³), which is slow.

## Methods

`--method` chooses the method; `--normals` uses the variant with normals (`code/grid_normals`, with estimated normals).

| method | what it does | with `--normals` |
|---|---|---|
| `chamfer` (default) | 1. closed-form start (least squares: f = 0 at the points, f = signed distance at labelled points 0.25-1.5 cells off, smoothness, a weak pull to the signed-distance estimate), 2. Sampson fit (L-BFGS, with a sign term), 3. chamfer refinement through marching cubes (Adam). A stage is kept only if it lowers the RMS without adding surface pieces | stage 1 fits h grad f = n instead of the off-surface values; stage 2 adds a normal term; stage 3 measures to the tangent planes |
| `logistic` | inside/outside classification from the vertex labels, then `--chamfer-after` chamfer steps | samples moved along the normals |
| `es`, `grpo` | the same with evolution strategies / GRPO: gradients from random trials, slow with many numbers, so they run at most at 32³ (`--class-max-res`); with `--hierarchical` the finer levels get stages 2-3 | as above |

- **Labels with normals:** they come from the inside test by default (`--normal-labels inside`). `--normal-labels tangent` uses the side of the nearest point's tangent plane, as `code/grid_normals` does for clouds. In concave places that side is wrong (project README, "Fit explorer").
- **Distance estimate:** the stage 1 start and pull use the distance to the input, signed by the inside test. It is only a first guess, as agreed; the stages that follow move the values wherever the surface needs them.

## Options and defaults

Every option of `pipeline.FitOptions` is a command-line flag (`--name-with-dashes`) and a field in the viewer's "All options". The defaults aim at quality, not speed.

| group | options (defaults) |
|---|---|
| grid | `--res 32`, `--model scalar`, `--margin 1`, `--hierarchical` (from 64), `--start-res 16` |
| method | `--method chamfer`, `--normals` (off), `--normal-labels inside` |
| points | `--fit-points`: 16 per surface cell (4000-300000), per level; `--cloud-points`: 32 per surface cell (30000-400000); `--normal-k 16`; `--drop-internal` (several files) |
| inside | `--inside auto`, `--inside-radius` (3 rays, 5 flood point spacings), `--close-gaps 0`, `--inside-voxels` (max(192, 2 res)), `--winding-orientation estimated`, `--winding-voxels 96` |
| stage 1 | `--anchor-weights 0.03 0.3` (one fit each, the best kept), `--smooth-weight 0.01`, `--off-weight 1`, `--normal-weight 1`, `--closed-iters 300` |
| stage 2 | `--sampson-iters 100`, `--shell-weight 0.01`, `--shell-points` (as fit points, at least 6000), `--disp-penalty 0.001`, `--bubble-cells 1` |
| stage 3 | `--iters 300` (finest level), `--level-iters 150` (coarser levels), `--lr 0.001`, `--lr-final 1e-5`, `--samples` (a quarter of the surface cells, 3000-4000), `--check-every 10`, `--fit-depth` (2 up to 32³, else 1) |
| classification | `--class-iters 400`, `--class-level-iters 200`, `--class-lr` (0.05 logistic, 0.01 ES), `--batch 4000`, `--band 0.1`, `--uniform 0.25`, `--tau 0.02`, `--weight-decay 0.001`, `--pop 32`, `--sigma 0.1`, `--group 32`, `--grpo-epochs 4`, `--clip 0.2`, `--kl-coef 0`, `--ref-every 10`, `--grpo-sigma 0.2`, `--grpo-lr 0.01`, `--chamfer-after 300`, `--class-max-res 32` |
| output | `--mesh-depth` (2 up to 32³, else 1), `--trim 0`, `--eval-points 20000`, `--seed 0` |

**Why these sizes:** `code/grid` fits 4000 points at every resolution and its Sampson stage only 3000. That is about one point per surface cell at 32³ and far too few at 128³, so cubefit gives every stage all the fit points of its level.

## Output

`<out>/<name>__<model>__<method>[_normals]__<res>[_hier].*`:

- **`.field.npz`**, the field. It is numpy's compressed archive:
  - `format`: `"cubefit-field-1"`;
  - `model`: `scalar` or `warp`;
  - the grid: `lo` (3), `h`, `dims` (3);
  - `G`: an array (nx+1, ny+1, nz+1), with `G[a, b, c]` at `lo + h (a, b, c)`;
  - `D` (warp only): an array (nx+1, ny+1, nz+1, 3), in cells;
  - `meta`: JSON holding the options, the report, the input files and the timings.
  - The field is f(x) = G(x) for scalar and f(x) = G(x + h D(x)) for warp, trilinear in each cell, with inside f < 0. G is scaled to RMS 1: only the surface f = 0 has a meaning.
  - Load it with `field.load_field(path)`, which returns the `GridModel`, the parameters and the meta.
- **`.obj`**, the mesh at `--mesh-depth`: each cell split 2^depth times per axis, so depth 0 is plain marching cubes on the cells. Vertex normals come from the field's gradient.
  - The mesh is watertight unless trimmed.
  - Large grids are meshed in blocks that share the lattice, merged edge by edge, so they stay watertight (test).
- **`.json`**, the options and the error report:
  - RMS both ways, in world units and in cells; for clouds, the floor;
  - the maxima;
  - the surface pieces and watertightness;
  - the times per level.

`fit.py --remesh FIELD --mesh-depth D [--trim T]` meshes a saved field again; the viewer does the same with "Mesh again".

## The viewer

`python cubefit/viewer.py [inputs] [--field F] [--folder DIR] [--up y|z]`. Without `--folder` it works in the project: the input list is `cubefit/data`, fits go to `cubefit/results`. With `--folder DIR` the list holds the OBJ files of DIR and its subfolders (two levels, without fitted meshes), fits go to `DIR/cubefit_results`, and paths show relative to DIR. It is Polyscope; the panel has five sections:

- **Input:** a test file, a test folder (as one shape) or any paths; read as soup or points. A soup is coloured by file.
- **Fit:**
  - the main options at the top, every other option under "All options";
  - **Fit** runs in a separate process, so the window stays live and the fit runs at full speed; **Cancel** stops it at once. (In a thread it barely moved: Polyscope's window loop holds Python's lock, the GIL, and lets go of it about once per frame.)
  - the log shows below, and the result is saved and shown.
- **Results:** open a saved fit with its input; mesh it again at another depth, with or without trimming.
- **Show the grid**, the whole grid, not one cube:
  - the vertices with their value (colour), sign and, for warp, displacement h D;
  - the vertices of the crossed cells by default, or all of them;
  - the cells the surface crosses, as a wire frame;
  - the value field as a volume, cut open by a slice plane, with Polyscope's own isosurface of the trilinear field (scalar).
- **One cube:** pick (i, j, k). It shows the cube's edges, the part of the surface inside it, and its 8 corner values (and D) in corner order n = i + 2j + 4k.

`--screenshot out.png [--show cells,volume,all,cube,input]` renders one picture and quits.

## Test data

`cubefit/data`, made by `python cubefit/make_test_data.py`. Every soup is a real soup:
- no shared vertices;
- random order;
- a third of the triangles flipped;
- 2 % duplicated.

| file | what | try |
|---|---|---|
| `sphere_soup.obj` | sphere, radius 1 | any method |
| `torus_soup.obj` | torus, radii 1 and 0.4 | `--model warp` |
| `open_sphere_soup.obj` | sphere with a cap cut away (a hole 1.2 wide) | `--inside winding --trim 1.5` |
| `two_parts/` | a box and a torus, apart | one shape of two pieces |
| `dumbbell/` | two spheres and a bar that overlap | the default (`auto`: winding, as several files); internal walls dropped |
| `torus_cloud.obj` | 3000 points, noise 0.005, no faces | `--normals` |
| `bunny_soup.obj` | Stanford bunny (Stanford 3D Scanning Repository), decimated to 8000 triangles | `--res 128` |

## Results and times

Measured on 2026-12-16 on an Apple M-series Mac (10 cores, 64 GB), scalar grid, `--method chamfer`, default options unless shown.
- **RMS** is the symmetric chamfer RMS (as in the project README).
- **input → fit** is the RMS distance from the input to the fit's surface: does the surface pass through the input?
- **fit → input** is the other direction: is there surface where the input has none?
- Distances to a soup are exact (to the triangles), so there is no sampling floor.

| input | grid | RMS | input → fit | max fit → input | pieces | triangles (depth) | time |
|---|---|---|---|---|---|---|---|
| `sphere_soup.obj` | 16³ | 1.03e-3 (0.007 cells) | | | 1, watertight | | 55 s |
| `torus_soup.obj` | 16³ warp | 1.42e-3 (0.007 cells) | | | 1 | | 87 s |
| `dumbbell/` (3 files) | 32³ | 1.50e-3 (0.014 cells) | | | 1, watertight | 42 080 (2) | 119 s |
| `bunny_soup.obj` | 32³ | 4.25e-3 (0.064 cells) | 2.28e-3 (0.034 cells) | 0.106 | 1, watertight | 100 384 (2) | 134 s |
| `bunny_soup.obj` | 32³, 16 → 32 | 4.33e-3 (0.061 cells) | 2.20e-3 (0.031 cells) | 0.103 | 1, watertight | 87 204 (2) | 139 s |
| `bunny_soup.obj` | 64³, 16 → 64 | 4.43e-3 (0.124 cells) | 0.84e-3 (0.024 cells) | 0.106 | 1, watertight | 87 548 (1) | 148 s |
| `bunny_soup.obj` | 128³, 16 → 128 | 4.49e-3 (0.252 cells) | 0.67e-3 (0.037 cells) | 0.113 | 1, watertight | 349 760 (1) | 889 s, 3.5 GB |

**The dumbbell.**
- Before each file was oriented on its own, the walls inside the overlap stayed in the fit: 6184 triangles inside the spheres, RMS 3.1e-3.
- After: 19 % of the points are dropped as internal walls and no surface is left inside, at half the error.

**The bunny: why the RMS does not fall with the resolution.**
- The scan's base is open: 178 boundary edges, down to its lowest point.
- A watertight fit closes those holes, and the closing surface is up to 0.11 from any input triangle at every resolution. That is the max fit → input in the table.
- That side dominates the symmetric RMS. What the finer grid gains shows in input → fit: 2.3e-3 at 32³, 0.84e-3 at 64³, 0.67e-3 at 128³.
- `--trim` removes the closing surface from the mesh (not from the field).

**The cost of 128³.** For this input, 64³ gets most of the gain.
- 128³ took 6 times as long as 64³ and improved input → fit by a fifth.
- Of its 889 s, 690 s were the 300 chamfer steps at 128³, with 8000 samples per step.
- The default is now at most 4000 samples per step. That should roughly halve the chamfer time; it is not measured yet.

**Not measured yet:**
- the open sphere with `--inside winding --trim 1.5`;
- the torus cloud with `--normals`;
- the other methods (logistic, ES, GRPO) on these inputs.

The sphere and torus rows are from before the bubble removal and the per-level scaling. Neither applies to a single-level fit that keeps its stages.

## Tests

`.venv/bin/python -m pytest cubefit/tests -q`: 22 tests, about 3 minutes. They cover:
- reading OBJ files;
- several files as one shape;
- normal orientation on a flipped soup;
- the three inside tests on a sphere;
- winding against flood on the open sphere;
- exact refinement, scalar and warp;
- block meshing equal to whole-grid meshing;
- fitting, saving, loading and remeshing;
- hierarchical warp;
- two files giving two pieces;
- overlapping files (the dumbbell) without internal walls;
- removing a bubble away from the input;
- trimming;
- a cloud with normals;
- logistic;
- the ES limit;
- the command line;
- a fit started from the viewer while its window loop runs (Polyscope's mock backend, no window);
- every widget of the viewer's panel with its own ImGui ID.

## Files

| file | what |
|---|---|
| `fit.py` | command line |
| `viewer.py` | Polyscope viewer |
| `pipeline.py` | options, grid, targets, stages, levels, report, saving |
| `shapes.py` | OBJ reading and writing, the shape, sampling, normals |
| `inside.py` | inside/outside: rays, flood, winding number |
| `field.py` | the field file, exact refinement, meshing in blocks, trimming |
| `make_test_data.py` | the test inputs |
| `tests/test_cubefit.py` | tests |

## Limits

- **Sampson stage rejected:** on fine levels it often makes small extra pieces and is rejected by the keep rule. The chamfer refinement then does the work.
- **Overlaps:** `rays` reads overlapping parts as outside where they overlap; use `winding` or `flood` for such inputs.
- **Winding cost:** it costs the number of triangles times the number of query points. It is fine for 10⁵ triangles; slow for millions.
- **ES and GRPO:** they run at most at 32³.
- **Point-cloud distances:** distances to a cloud are to its nearest point, by brute force, so clouds of more than about 400 000 points are subsampled.
