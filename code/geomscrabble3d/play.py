"""
play.py -- let a GeomScrabble3D model play: build a surface cube by cube, then compare it.

play() runs the board's game (board.Game) with the model as the player: at each move the
model sees the cubes placed so far and the move (known corners, which are free, where it
is), and chooses the free values one after another (the most likely level, or sampled
with a temperature). The game decides where the next cube goes and when the surface is
closed, exactly as for the training sequences.

compare() measures a played game against a target grid: the same moves (cells in the
same order) and values, and the distance between the two surfaces, in cells.
"""

from __future__ import annotations

import numpy as np
import torch

from geomscrabble3d import board as B
from geomscrabble3d import tokens as K
from geomscrabble3d.model import GeomScrabble


@torch.no_grad()
def play(model: GeomScrabble, dims: int, start, border: bool = True, temperature: float = 0.0,
         generator: torch.Generator | None = None, max_moves: int | None = None,
         prefix: dict | None = None, given: int = 0) -> B.Game:
    """A game played by the model from the cube at `start` (its 8 values are chosen too).
    With `prefix` (a game's arrays), its first `given` moves are placed as recorded and the
    model plays the rest. Stops when the surface is closed or after max_moves (default dims^3)."""
    model.eval()
    dev = next(model.parameters()).device
    game = B.Game(dims, border)
    move = game.start(start)
    moves, cubes, cells = [], [], []
    for _ in range(max_moves or dims ** 3):
        if move is None:
            break
        moves.append(K.move_features(move.state, move.values, move.direction))
        cubes.append(np.zeros(8))                         # placeholder: the move does not see its cube
        cells.append(move.cell)
        if len(cells) <= given:
            if tuple(prefix["cell"][len(cells) - 1]) != move.cell:
                raise ValueError(f"move {len(cells) - 1}: the game is at {move.cell}, the prefix at {prefix['cell'][len(cells) - 1]}")
            values = np.asarray(prefix["values"][len(cells) - 1], float)
            game.place(move, values)
            cubes[-1] = values
            move = game.next()
            continue
        h = model.hidden(torch.as_tensor(np.array(moves), dtype=torch.float32, device=dev)[None],
                         torch.as_tensor(np.array(cubes), dtype=torch.float32, device=dev)[None],
                         torch.as_tensor(np.array(cells), device=dev)[None],
                         torch.tensor([len(cells)], device=dev))[0, -1]
        known = move.state == B.KNOWN
        values = np.where(known, move.values, 0.0)
        have = known.copy()
        for n in np.flatnonzero(~known):
            logits = model.corner_logits(h, torch.as_tensor(values, dtype=torch.float32, device=dev),
                                         torch.as_tensor(have, device=dev), torch.tensor(n, device=dev),
                                         torch.tensor(move.state[n] == B.OUTSIDE, device=dev))
            if temperature > 0:
                k = int(torch.multinomial(torch.softmax(logits / temperature, -1).cpu(), 1, generator=generator))
            else:
                k = int(logits.argmax())
            values[n] = K.from_level(k)
            have[n] = True
        game.place(move, values)
        cubes[-1] = values
        move = game.next()
    return game


def surface_distance(G1: np.ndarray, G2: np.ndarray, depth: int = 2) -> dict:
    """Distances between the surfaces of two grids (mesh vertices of each to the other
    mesh), in cells: RMS over both ways, and the largest."""
    from core.geometry import point_mesh_dist2
    n = G1.shape[0] - 1
    (V1, F1), (V2, F2) = B.mesh(G1, depth), B.mesh(G2, depth)
    if not len(F1) or not len(F2):
        return {"rms": float("nan") if len(F1) or len(F2) else 0.0, "max": float("nan")}
    d12 = point_mesh_dist2(torch.as_tensor(V1), torch.as_tensor(V2), F2).sqrt().numpy()
    d21 = point_mesh_dist2(torch.as_tensor(V2), torch.as_tensor(V1), F1).sqrt().numpy()
    d = np.concatenate([d12, d21]) / (2.0 / n)                 # B.mesh is on [-1, 1]^3: cell = 2 / n
    return {"rms": float(np.sqrt(np.mean(d ** 2))), "max": float(d.max())}


def compare(game: B.Game, target: dict, G: np.ndarray | None = None) -> dict:
    """A played game against a target game (tokens.encode arrays); with G, also the
    surfaces against the original grid."""
    played = game.to_arrays()
    m = min(len(played["cell"]), len(target["cell"]))
    same_cells = int(np.cumprod(np.all(played["cell"][:m] == target["cell"][:m], 1)).sum())
    free = target["state"][:same_cells] != B.KNOWN
    lv_p, lv_t = K.to_level(played["values"][:same_cells]), K.to_level(target["values"][:same_cells])
    out = {"moves": len(played["cell"]), "target_moves": len(target["cell"]),
           "same_moves": same_cells, "closed": game.closed, "loose_cells": len(game.loose_cells()),
           "free_values": int(free.sum()), "same_levels": int((lv_p == lv_t)[free].sum()),
           "identical": bool(same_cells == len(target["cell"]) == len(played["cell"])
                             and np.array_equal(played["values"], target["values"]))}
    try:
        R = game.grid_values()
    except ValueError as e:
        out["grid"] = str(e)
        return out
    T = B.Game.replay(target).grid_values()
    out["to_target"] = surface_distance(T, R)
    if G is not None:
        out["to_original"] = surface_distance(B.snap(G) / target["scale"], R)
        out["target_to_original"] = surface_distance(B.snap(G) / target["scale"], T)   # the quantization alone
    return out


def save_png(path, grids: dict, depth: int = 2, cols: int | None = None):
    """The surfaces of a few grids side by side, `cols` per row (matplotlib, no window)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    meshes = {title: B.mesh(G, depth) for title, G in grids.items()}
    pts = np.concatenate([V for V, F in meshes.values() if len(F)] or [np.array([[-1.0, -1, -1], [1, 1, 1]])])
    mid, half = (pts.max(0) + pts.min(0)) / 2, (pts.max(0) - pts.min(0)).max() / 2 * 1.05
    cols = min(cols or len(grids), max(len(grids), 1))
    rows = max(-(-len(grids) // cols), 1)
    fig = plt.figure(figsize=(4.2 * cols, 4.4 * rows))
    for i, (title, (V, F)) in enumerate(meshes.items()):
        ax = fig.add_subplot(rows, cols, i + 1, projection="3d")
        if len(F):
            ax.plot_trisurf(V[:, 0], V[:, 1], V[:, 2], triangles=F, color="#4a7fd4", edgecolor="none",
                            shade=True, linewidth=0)
        ax.set(xlim=(mid[0] - half, mid[0] + half), ylim=(mid[1] - half, mid[1] + half),
               zlim=(mid[2] - half, mid[2] + half))
        ax.set_title(title, y=0.95)
        ax.set_box_aspect((1, 1, 1), zoom=1.25)
        ax.view_init(20, 35, vertical_axis="y")                     # y up, as the scans
        ax.set_axis_off()
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
