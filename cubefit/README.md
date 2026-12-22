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
- [Parameter sweeps](#parameter-sweeps)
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
- **Internal walls:** where closed parts overlap, the walls inside the overlap are not on the shape's surface. `--drop-internal` removes their points, and then the distances to a soup go only to the triangles of the points kept.
  - With the flood test (the default for a soup): a point with no outside region within reach (the shell radius and a voxel) is on a wall inside. No normals are needed.
  - With the other tests: a point with the inside on both of its sides, a small step along its estimated normal each way.
  - It is on by default with a soup's flood test and with several files.

## Inside and outside, and gaps

Every method needs to know what is inside: an isosurface is always closed inside the grid, so a gap in the input is always filled by something. `--inside` chooses how:

| `--inside` | how | gaps | overlapping parts |
|---|---|---|---|
| `rays` | the project's 26-ray parity vote on a voxel shell around the points (`code/grid/inside_outside.py`) | a gap misleads only the rays through it | read as outside where they overlap |
| `flood` | the same shell, flood fill from the border: what the fill does not reach is inside. For a soup the shell is thin (below) | the outside leaks through any gap wider than the shell | fine: the walls inside an overlap are behind the outer walls |
| `winding` | generalised winding number of the triangles (Jacobson et al. 2013); for clouds, of oriented points with an area each (Barill et al. 2018) | closes large gaps | fine (inside counts as > 1/2) |

The default, `auto`:
- a soup gets the thin-shell flood;
- if the fill leaks (less than 90 % of the surface has an inside next to it, so the soup has holes), it takes `winding` for several files and `rays` for one;
- a point cloud gets `rays`.

**The thin-shell flood of a soup.** A soup can be sampled as densely as wanted, so its shell can be as thin as the voxels allow:
- millions of points on the triangles (about 4 per voxel face, at most 10 million);
- 512 voxels per axis (`--inside-voxels`), shell radius 1.5 voxels;
- the shell is built from the voxels that hold a point, grown by the radius (`inside.ThinFlood`), in about 15 s for the rover.

Thin gaps between parts then stay open, and thin parts keep an inside. It needs no normals and no orientation, and it handles parts that overlap in one file. `rover.obj` (83 closed parts in one file, many overlapping), against its exact inside (the union of the parts by their winding numbers):

| test | volume on the wrong side | points 0.01-0.08 off the surface on the wrong side | time |
|---|---|---|---|
| `rays` | 4.0 % | 21 % | 11 s |
| `winding` (orientation from the ray test) | 7.1 % | 26 % | 60 s |
| `flood`, thick shell (192 voxels, radius 5 point spacings: the old flood) | 0.77 % | 7.1 % | 13 s |
| `flood`, thin shell (the default) | 0.28 % | 2.2 % | 15 s |
| `winding --winding-orientation file` | 0 % | 0 % | 60 s |

Of the rover's surface, 48.6 % is walls inside other parts; the thin flood drops 43.7 %. The rest are walls within about a voxel of the outside surface.

- **How winding gets oriented triangles:** the winding number needs every triangle facing out. A soup's triangles are first turned out by the ray test, at their centres. With several files, each file is turned out by a ray test of that file alone: the ray test of the whole reads the overlap as outside and would turn the walls inside it the wrong way. The windings of the files then add up. With `--winding-orientation file`, the file's orientation is used instead.
- **Where it is computed:** on a lattice of up to `--winding-voxels` (default 96) per axis, using the GPU if there is one, and exactly at points within a voxel of the input.
- **`--close-gaps N`:** widens the ray and flood shell so it bridges gaps up to N cells wide. With a thin flood that leaks in a few places, this is the fix.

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
- **Offset grid:** `--grid-offset 0.5` shifts the grid by half a finest cell along x, y and z, so its vertices sit at the centres of the unshifted grid's cells. It has one cell fewer per axis and lies inside the unshifted grid (half a cell of margin left). With levels it loses one first-level cell instead, so the levels still nest; the room above the shape is then half a finest cell. An experiment for now: errors that depend on where the grid lines fall should land elsewhere on the shifted grid.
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

**Which pieces the keep rule counts (`--count-pieces none | large | all`, default `none`):** a new surface replaces the last kept one only if its RMS over the whole surface is lower **and** it has no more pieces. The option says which pieces are counted; the decision is always for the whole grid, never per cube.
- **`none`:** no pieces, so the RMS alone decides. Bubbles away from the input are still removed after stage 2, but only if that does not raise the RMS (`--bubble-cells 0` turns it off).
- **`large`:** only pieces at least one cell across (`LARGE`), wherever they are, also inside the chamfer steps (`chamfer_refine(check=...)`). A speck cannot reject a stage; a separate part or a bubble of a cell or more can.
- **`all`** (the default until 2026-12-22): every piece, as in `code/grid`. One extra piece anywhere rejects the stage.

On the rover at 64³ `all` threw away the best result of the fit:
- **What happened:** the Sampson stage reached 3.8e-3 against the true rover (scalar; warp 3.4e-3). It was rejected for its 27 pieces (warp 14), and the kept fit ended at 2.1e-2 (warp 6.6e-3).
- **What the pieces were:**
  - the antenna that really floats above the body;
  - two fragments of the other antenna, a rod thinner than a cell;
  - specks of 8-32 triangles under a cell across, most within half a cell of the true surface, where parts meet: tiny pockets of empty space in the solid, or of solid in empty space.
  - None was a bubble away from the input.

**Specks (`--speck-cells`, 1 with `--count-pieces large`, else 0):** pieces less than this many cells across are removed after stage 2, as bubbles are: their cells' corners take the inside test's side; a piece the inside test agrees with stays.
- After the chamfer steps they are removed again; that result is kept only if it adds no large piece and raises the RMS by under 1 %.
  - The chamfer steps can leave specks: on the rover's warp 64³ fit, 19 specks of 8-16 triangles (removing them cost 7.6 %, so they stayed). They are under half a cell across and on the surface.

**On two overlapping boxes** (a test, 16³) a pocket of empty space can form inside the solid, where one box's buried wall meets the other. `all` and `large` end with one piece and RMS 5.6e-3. `none` ends at 4.8e-3 but keeps a pocket 0.8 cells across: a small wrong piece hardly changes the RMS, so with `none` nothing guards against it.

Results: see [Results and times](#results-and-times).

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
| grid | `--res 32`, `--model scalar`, `--margin 1`, `--grid-offset 0`, `--hierarchical` (from 64), `--start-res 16` |
| method | `--method chamfer`, `--normals` (off), `--normal-labels inside` |
| points | `--fit-points`: 16 per surface cell (4000-300000), per level; `--cloud-points`: 32 per surface cell (30000-400000); `--normal-k 16`; `--drop-internal` (a soup's flood test, several files) |
| inside | `--inside auto`, `--inside-radius` (3 rays, 5 flood point spacings; a soup's flood 3, and at least 1.5 voxels), `--close-gaps 0`, `--inside-voxels` (max(192, 2 res); a soup's flood max(512, 2 res)), `--winding-orientation estimated`, `--winding-voxels 96` |
| stage 1 | `--anchor-weights 0.03 0.3` (one fit each, the best kept), `--smooth-weight 0.01`, `--off-weight 1`, `--normal-weight 1`, `--closed-iters 300` |
| stage 2 | `--sampson-iters 100`, `--shell-weight 0.01`, `--shell-points` (as fit points, at least 6000), `--disp-penalty 0.001`, `--bubble-cells 1`, `--speck-cells` (1 with `--count-pieces large`, else 0) |
| keep rule | `--count-pieces none` (only the RMS decides; `large`: no more pieces a cell or more across; `all`: no more pieces, as `code/grid`) |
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
  - **drop internal** (among the main options): auto (on for a soup whose flood test worked, or several files), on (drop the points on walls inside the shape) or off (keep them). Options that the fit decides when left alone (this one, hierarchical) are a choice of three, not a checkbox;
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
| `dumbbell/` | two spheres and a bar that overlap | the default (`auto`: the thin flood); internal walls dropped |
| `rover.obj` | a rover made in Blender: 83 closed parts in one file, many overlapping; antennas 0.05 and wheel caps 0.04 thin in a size of 3.4 | the default; `--res 64` or more for the thin parts |
| `kayak.obj` | a kayak made in Blender | |
| `torus_cloud.obj` | 3000 points, noise 0.005, no faces | `--normals` |
| `bunny_soup.obj` | Stanford bunny (Stanford 3D Scanning Repository), decimated to 8000 triangles | `--res 128` |

## Results and times

Measured on 2026-12-16 on an Apple M-series Mac (10 cores, 64 GB), scalar grid, `--method chamfer`, default options unless shown. The default keep rule was then `--count-pieces all`; it is `none` since 2026-12-22, and these tables have not been rerun with it.
- **RMS** is the symmetric chamfer RMS (as in the project README).
- **input → fit** is the RMS distance from the input to the fit's surface: does the surface pass through the input?
- **fit → input** is the other direction: is there surface where the input has none?
- Distances to a soup are exact (to the triangles), so there is no sampling floor.

| input | grid | RMS | input → fit | max fit → input | pieces | triangles (depth) | time |
|---|---|---|---|---|---|---|---|
| `sphere_soup.obj` | 16³ | 1.03e-3 (0.007 cells) | | | 1, watertight | | 55 s |
| `torus_soup.obj` | 16³ warp | 1.42e-3 (0.007 cells) | | | 1 | | 87 s |
| `dumbbell/` (3 files) | 32³ | 1.64e-3 (0.015 cells) | | | 1, watertight | | 68 s (thin flood; winding: 1.50e-3, 119 s) |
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
- the other methods (logistic, ES, GRPO) on these inputs (on the rover: below).

The sphere and torus rows are from before the bubble removal and the per-level scaling. Neither applies to a single-level fit that keeps its stages.

**The earlier rule `off-input`** (`--keep-pieces off-input`, 2026-12-16 to 22: only pieces a median of half a cell or more off the input counted; replaced by `large` and `none`). All eight test inputs (bunny, dumbbell, kayak, open sphere, sphere, torus cloud and soup, two parts), refitted with it, have the same RMS as before. The bunny gained one 8-triangle speck; that refit ran before the specks were also removed after the chamfer steps.

**The rover** (`rover.obj`: 83 overlapping closed parts, 32 988 triangles, half of its surface walls inside other parts; one antenna floats above the body, so the true shape has 2 pieces). The same sweep of 42 runs (`sweep.py`) was run twice, measured against the true shape, the union of the parts:
- with `--count-pieces none`, the default (2026-12-22, page `data/cubefit_sweep/rover/rover_sweep.html`). 41 runs finished; rays + warp with normals at 64³ was stopped by hand, too slow for its time limit;
- with `--count-pieces all`, the default before (2026-12-17, page `data/cubefit_sweep/rover_count_all/rover_sweep.html`).

RMS both ways, no normals, `all` → `none` (surface pieces with `none`):

| inside test | model | 16³ | 32³ | 64³ (16 → 64) |
|---|---|---|---|---|
| flood (the default) | scalar | 2.5e-2 → 2.7e-2 (4) | 7.8e-3 → 7.8e-3 (8) | 2.1e-2 → 3.6e-3 (27), 12 min |
| flood | warp | 9.4e-3 → 1.1e-2 (6) | 3.9e-3 → 3.7e-3 (9) | 6.6e-3 → 2.9e-3 (20), 45 min |
| winding, the file's orientation | scalar | 2.6e-2 → 2.7e-2 (3) | 8.1e-3 → 7.9e-3 (6) | 1.9e-2 → 3.2e-3 (16), 18 min |
| winding, the file's orientation | warp | 1.9e-2 → 1.0e-2 (8) | 4.7e-3 → 4.6e-3 (5) | 2.70e-3 → **2.65e-3** (8), 38 min |
| rays, walls kept | scalar | 6.8e-2 → 6.9e-2 (4) | 5.9e-2 → 5.9e-2 (4) | 6.6e-2 → 5.7e-2 (43) |
| rays, walls kept | warp | 6.7e-2 → 6.6e-2 (6) | 5.8e-2 → 5.7e-2 (6) | 6.4e-2 → 5.7e-2 (31) |

- **`none` against `all`**, over the 41 runs finished in both:
  - 64³: all 11 better, by 2-83 % (geometric mean 44 %), so without normals 64³ is now better than 32³ with flood and winding (1.3-2.4 times); with rays it is about the same. With `all` it was mostly worse: the Sampson stage was rejected for pieces on the input.
  - 32³: 9 of 15 better, by up to 43 %, the other 6 the same.
  - 16³: mixed. 5 of 15 better, by up to 55 %; 7 worse, by 1-6 % and once 17 % (flood, warp). A stage kept for its lower RMS can lead the next one to a worse end.
  - The price is more pieces, most with normals at 64³: 13-89.

- **The inside test matters most.**
  - Rays are 7-21 times worse at 32³ and 64³: up to a third of their surface is extra (walls inside the parts).
  - The thin flood matches the winding test with the file's orientation, without trusting the file.
- **Estimated normals** make things worse (flood and winding, `none`): 1.2-1.5 times at 32³; at 64³ 1.4 times with warp, 5 times with scalar.
- **Warp** is about twice as good as scalar at 16³ and 32³, 1.2 times at 64³, for 1.5-4 times the time.
- **With the earlier rule `off-input` (flood, 64³):** scalar 3.8e-3 (`all`: 2.1e-2), the floating antenna separate; warp 3.0e-3 (`all`: 6.6e-3), with 19 specks.
- **Other methods** (flood, scalar, 32³): logistic 8.4e-3 with 72 pieces, ES 2.8e-2, both the same with either rule; GRPO 2.7e-2 (`all`: 2.9e-2).
- **Times:** 16³ 2-7 min, 32³ 5-26 min, 64³ 12-131 min (with normals the slowest), with up to 5 fits sharing the 10 cores.

## Parameter sweeps

`sweep.py` runs `fit.py` over every combination of a few options on one input. Each run is its own process with a time limit, so a combination that does not finish is stopped and recorded with the stage it was in. `sweep_page.py` then measures the runs and writes one HTML page.

```bash
python cubefit/sweep.py cubefit/data/rover.obj --out data/cubefit_sweep/rover \
    --axis inside=flood,rays,winding-file --axis drop=on --axis normals=off,on \
    --axis model=scalar,warp --axis res=16,32,64 --workers 5
python cubefit/sweep_page.py data/cubefit_sweep/rover        # -> data/cubefit_sweep/rover/rover_sweep.html
```

- **Axes:** `--axis name=v1,v2,...`, repeated. Known names:
  - `inside` (`rays`, `flood`, `winding`, and `winding-file` for `--inside winding --winding-orientation file`);
  - `drop`, `normals` and `hier` (`on`/`off`);
  - `count` (`none`, `large`, `all`: `--count-pieces`; not given, `sweep.py` adds the default and names it; the page shows runs of the earlier rule as "off the input"); on the page, runs made without this axis show as `all`, the default they ran with;
  - `offset` (`0`, `0.5`: `--grid-offset`); runs without it show as `0`;
  - `model`, `res`, `method`;
  - any other option of `fit.py`, for example `iters=300,600`.
- **Running:** smallest grids first; `--workers` runs at a time (default 4) with `--threads` CPU threads each (default 2).
  - `--limit` gives the time limit per resolution, in minutes (default 16=20, 32=45, 64=90, 128=180).
  - A run that has a status file is skipped, so a stopped sweep continues where it was; `--redo` runs it again.
  - Several `sweep.py` calls can write to one folder; the page shows them together.
- **Measured against the true shape, not the points:** when every part of the input is closed (the OBJ's objects, or its files), the true shape is their union.
  - Its surface is the input's triangles where they are not inside another part, and its inside is inside any part.
  - Each part's orientation is fixed by the sign of its volume, so the file's orientation is not trusted here either.
  - Otherwise the reference is all the triangles and there is no volume measure.
- **What is measured:**
  - RMS distances both ways between the fit's saved mesh and the true surface;
  - the share of the true surface the fit misses and the share of the fit that is extra, beyond 1 % of the diagonal;
  - the volume on the wrong side and the IoU;
  - the error per family of parts;
  - pieces, time, and where the time went.
- **The page:** choose a value on each axis. The fit is shown next to the input, coloured by its distance to the true surface. Below are the error per part, a map of all runs by a chosen measure, and a sortable table.
  - It is one file and opens from disk. three.js and the Draco decoder load from cdn.jsdelivr.net, as on the project's other pages; without them everything but the 3D view works.

## Tests

`.venv/bin/python -m pytest cubefit/tests -q`: 28 tests, about 5 minutes (the flood test of each soup adds about 15 s). They cover:
- reading OBJ files;
- several files as one shape;
- normal orientation on a flipped soup;
- the three inside tests on a sphere;
- winding against flood on the open sphere;
- overlapping boxes in one file: the flood reads the overlap as inside (rays: outside) and finds the walls inside;
- `auto` leaving a flood that leaks;
- the fit of the overlapping boxes: walls inside dropped without normals, no surface on them;
- exact refinement, scalar and warp;
- block meshing equal to whole-grid meshing;
- fitting, saving, loading and remeshing;
- hierarchical warp;
- two files giving two pieces;
- overlapping files (the dumbbell) without internal walls;
- removing a bubble away from the input, and a speck (under a cell) with `--speck-cells`;
- `--count-pieces`: of a sphere, a ball 3 cells across and a speck, `all` counts 3, `large` 2, `none` 0; with `none` a stage that lowers the RMS and adds a piece is kept, one that raises the RMS is not;
- the offset grid lies inside the unshifted one, its vertices at the cells' centres;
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
| `inside.py` | inside/outside: rays, flood (thin shell for soups), winding number; visible points |
| `field.py` | the field file, exact refinement, meshing in blocks, trimming |
| `make_test_data.py` | the test inputs |
| `sweep.py` | runs `fit.py` over combinations of options, each in its own process with a time limit |
| `sweep_page.py`, `sweep_page.html` | measures a sweep against the true shape and builds its page |
| `tests/test_cubefit.py` | tests |

## Limits

- **Sampson stage rejected:** on fine levels it often makes small extra pieces and is rejected by the keep rule. The chamfer refinement then does the work.
- **Overlaps:** `rays` reads overlapping parts as outside where they overlap, and `winding` with the orientation from the ray test inherits that. The default flood handles them, unless the soup has holes; then `--close-gaps` or `--winding-orientation file` (if the file's triangles face out).
- **Winding cost:** it costs the number of triangles times the number of query points. It is fine for 10⁵ triangles; slow for millions.
- **ES and GRPO:** they run at most at 32³.
- **Point-cloud distances:** distances to a cloud are to its nearest point, by brute force, so clouds of more than about 400 000 points are subsampled.
