"""
model.py -- the GeomScrabble3D transformer.

A decoder-only transformer over the tokens of tokens.py (move, cube, move, cube, ...):
  * a token's vector comes from its numbers only (a small MLP for each kind); there is
    no position in it.
  * position enters only in attention, as 3D rotary encoding (RoPE): in each head, 3 x
    `rope_pairs` pairs of dimensions are rotated by the cell index along x, y and z, at
    frequencies from w_max to w_min radians per cell. The score between two tokens then
    depends on their offset only, not on where they are; the remaining dimensions of a
    head carry no position.
  * causal attention: a move token sees the cubes placed before it, not its own cube.
  * at a move token, the free values are predicted one after another in corner order:
    corner n's distribution over the 256 levels comes from the move's vector plus the
    values known so far (the known corners and the free corners before n). A corner that
    must be outside gets only the levels >= 0.
  * conditions (Config.cond): tokens before the first move, seen by every move. They sit
    at the start cube (rotated by its cell), so a move sees them at its offset from the
    start, and nothing absolute; among themselves they have the same position, so their
    own vectors do not depend on it. cond "size": one token from the number of cubes the
    shape is to have, or a learned "no condition" token (condition dropout in training, so
    the model also plays without it); cond "none": only that token. With a condition the
    model also picks the start cube: a distribution over the n^3 cells from the last
    condition token (the only absolute position in the model: where in the box to begin).
    cond "cloud": one token per cell that holds points of a point cloud (a PointNet: an
    MLP per point on its offset from the cell's centre, the maximum over the cell, an
    MLP), at its cell in the rotary encoding, so a move sees the points at their offset
    from it; the condition tokens see each other both ways. The start cube is given
    (clouds.densest_cell).
    cond "" (older models): no condition tokens, the start cube is given.

Float32 (the board and the meshes stay float64).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from geomscrabble3d import board as B
from geomscrabble3d.tokens import LEVELS, MOVE_FEATURES


@dataclass
class Config:
    d: int = 512
    layers: int = 8
    heads: int = 8
    mlp: int = 4                 # MLP width, times d
    dropout: float = 0.0
    rope_pairs: int = 0          # per axis and head; 0: (head dim - 4) // 6 (10 for a head of 64: 60 of 64 dims)
    w_max: float = 1.0           # radians per cell
    w_min: float = 0.05
    cond: str = ""               # "" (no condition tokens, start given), "none", "size" or "cloud"
    dims: int = 8                # cells per axis, for the start cube's distribution

    def to_dict(self) -> dict:
        return asdict(self)


def mlp(n_in, d, n_out=None):
    return nn.Sequential(nn.Linear(n_in, d), nn.GELU(), nn.Linear(d, n_out or d))


class Rope3D(nn.Module):
    def __init__(self, head_dim: int, pairs: int, w_max: float, w_min: float):
        super().__init__()
        if 6 * pairs > head_dim:
            raise ValueError(f"3 x {pairs} rotation pairs do not fit a head of {head_dim}")
        k = torch.arange(pairs, dtype=torch.float32) / max(pairs - 1, 1)
        self.register_buffer("freqs", w_max * (w_min / w_max) ** k, persistent=False)
        self.n = 3 * pairs

    def angles(self, cell: torch.Tensor) -> torch.Tensor:
        """(B, T, 3) cells -> (B, T, 3 * pairs) angles."""
        return (cell.float()[..., :, None] * self.freqs).flatten(-2)

    def forward(self, x: torch.Tensor, ang: torch.Tensor) -> torch.Tensor:
        """Rotate the first 2 * 3 * pairs dimensions of x (B, H, T, D)."""
        c, s = ang.cos()[:, None], ang.sin()[:, None]
        x1, x2 = x[..., 0:2 * self.n:2], x[..., 1:2 * self.n:2]
        rot = torch.stack([x1 * c - x2 * s, x1 * s + x2 * c], -1).flatten(-2)
        return torch.cat([rot, x[..., 2 * self.n:]], -1)


class Block(nn.Module):
    def __init__(self, cfg: Config, rope: Rope3D):
        super().__init__()
        self.cfg, self.rope = cfg, rope
        self.ln1, self.ln2 = nn.LayerNorm(cfg.d), nn.LayerNorm(cfg.d)
        self.qkv = nn.Linear(cfg.d, 3 * cfg.d)
        self.proj = nn.Linear(cfg.d, cfg.d)
        self.mlp = mlp(cfg.d, cfg.mlp * cfg.d, cfg.d)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x, ang, mask):
        Bn, T, d = x.shape
        H = self.cfg.heads
        q, k, v = self.qkv(self.ln1(x)).view(Bn, T, 3, H, d // H).permute(2, 0, 3, 1, 4)
        q, k = self.rope(q, ang), self.rope(k, ang)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask,
                                           dropout_p=self.cfg.dropout if self.training else 0.0)
        x = x + self.drop(self.proj(a.transpose(1, 2).reshape(Bn, T, d)))
        return x + self.drop(self.mlp(self.ln2(x)))


class GeomScrabble(nn.Module):
    def __init__(self, cfg: Config = Config()):
        super().__init__()
        self.cfg = cfg
        hd = cfg.d // cfg.heads
        rope = Rope3D(hd, cfg.rope_pairs or max((hd - 4) // 6, 1), cfg.w_max, cfg.w_min)
        self.move_in = mlp(MOVE_FEATURES, cfg.d)
        self.cube_in = mlp(8, cfg.d)
        self.blocks = nn.ModuleList([Block(cfg, rope) for _ in range(cfg.layers)])
        self.ln = nn.LayerNorm(cfg.d)
        self.corner_in = mlp(24, cfg.d)                              # values so far, which, corner n
        self.head = nn.Sequential(nn.LayerNorm(cfg.d), mlp(cfg.d, cfg.d, LEVELS))
        self.rope = rope
        if cfg.cond not in ("", "none", "size", "cloud"):
            raise ValueError(f"unknown condition '{cfg.cond}'")
        if cfg.cond in ("none", "size"):
            self.null = nn.Parameter(0.02 * torch.randn(1, 1, cfg.d))
            self.start_head = nn.Sequential(nn.LayerNorm(cfg.d), mlp(cfg.d, cfg.d, cfg.dims ** 3))
        if cfg.cond == "size":
            self.size_in = mlp(1, cfg.d)
        if cfg.cond == "cloud":
            self.point_in = mlp(3, cfg.d)
            self.cell_out = mlp(cfg.d, cfg.d)

    # ------------------------------------------------------------ conditions
    def prefix(self, cond: dict | None, Bn: int, device):
        """The condition tokens, or None for a model without them: (B, K, d) at the start
        cube (size, none), or (tokens (B, K, d), cells (B, K, 3), valid (B, K)) for a cloud.
        cond: {"size": (B,) cubes, "cond_use": (B,) bool (False: the no-condition token)},
        or a cloud batch (clouds.cloud_batch: cloud_offset, cloud_point_cell, ...)."""
        if not self.cfg.cond:
            return None
        if self.cfg.cond == "cloud":
            off = cond["cloud_offset"].to(device).float()                           # (B, N, 3)
            pv, pc = cond["cloud_point_valid"].to(device), cond["cloud_point_cell"].to(device)
            cells, cv = cond["cloud_cell"].to(device), cond["cloud_valid"].to(device)
            f = self.point_in(off).masked_fill(~pv[..., None], float("-inf"))
            pooled = torch.full((Bn, cells.shape[1], self.cfg.d), float("-inf"), device=device)
            pooled = pooled.scatter_reduce(1, pc[..., None].expand(-1, -1, self.cfg.d), f, "amax")
            pooled = torch.where(cv[..., None], pooled, torch.zeros((), device=device))
            return self.cell_out(pooled), cells, cv
        tok = self.null.expand(Bn, 1, self.cfg.d)
        if self.cfg.cond == "size" and cond is not None and cond.get("size") is not None:
            size = torch.as_tensor(cond["size"], dtype=torch.float32, device=device).reshape(Bn, 1)
            st = self.size_in((size.clamp(min=1).log() - math.log(64))[..., None])      # (B, 1, d)
            use = cond.get("cond_use")
            use = torch.ones(Bn, dtype=torch.bool, device=device) if use is None else use.to(device)
            tok = torch.where(use[:, None, None], st, tok)
        return tok

    def start_logits(self, h_prefix: torch.Tensor) -> torch.Tensor:
        """(B, n^3) start cube logits (cell index a n^2 + b n + c) from the last condition token."""
        return self.start_head(h_prefix)

    def hidden(self, move, cube, cell, length, prefix=None):
        """The vector at each move token, (B, m, d). move (B, m, MOVE_FEATURES), cube (B, m, 8),
        cell (B, m, 3), length (B,) moves per game. With condition tokens `prefix` (B, K, d)
        (at the start cube; every move sees them) returns (moves (B, m, d), last condition
        token (B, d))."""
        Bn, m = cell.shape[:2]
        dev = cell.device
        x = torch.stack([self.move_in(move), self.cube_in(cube)], 2).reshape(Bn, 2 * m, self.cfg.d)
        ang = self.rope.angles(cell.repeat_interleave(2, dim=1))
        px, pcell, pvalid = prefix if isinstance(prefix, tuple) else (prefix, None, None)
        K = 0 if px is None else px.shape[1]
        if K:
            x = torch.cat([px, x], 1)
            if pcell is None:                                            # at the start cube
                at = cell[:, :1] if m else torch.zeros(Bn, 1, 3, dtype=torch.long, device=dev)
                ang = torch.cat([self.rope.angles(at).expand(Bn, K, -1), ang], 1)
            else:
                ang = torch.cat([self.rope.angles(pcell), ang], 1)
        T = K + 2 * m
        idx = torch.arange(T, device=dev)
        valid = idx[None, :] < K + 2 * length.to(dev)[:, None]          # (B, T)
        if pvalid is not None:
            valid = torch.cat([pvalid.to(dev), valid[:, K:]], 1)
        i, j = idx[:, None], idx[None, :]
        see = (i >= j) | ((i < K) & (j < K))                             # causal; the condition both ways
        mask = (see[None] & valid[:, None, :]) | (i == j)[None]          # a token always sees itself
        mask = mask[:, None]                                             # (B, 1, T, T)
        for blk in self.blocks:
            x = blk(x, ang, mask)
        x = self.ln(x)
        if prefix is None:
            return x[:, 0::2]
        return x[:, K::2], x[:, K - 1]

    def corner_logits(self, h, prev_values, prev_known, corner, outside) -> torch.Tensor:
        """(..., LEVELS) for corner `corner` (...,) given the vector h (..., d), the values
        known so far (..., 8) and which they are (..., 8 bool); outside (...,) bool keeps
        only the levels >= 0."""
        f = torch.cat([prev_values * prev_known, prev_known.float(), F.one_hot(corner, 8).float()], -1)
        logits = self.head(h + self.corner_in(f))
        neg = torch.arange(LEVELS, device=h.device) < LEVELS // 2
        return logits.masked_fill(outside[..., None] & neg, -1e9)

    def forward(self, batch: dict) -> torch.Tensor:
        """(B, m, 8, LEVELS) logits of every corner of every move, each given the true
        values before it (teacher forcing). Only the free corners are trained."""
        return self.forward_all(batch)[0]

    def forward_all(self, batch: dict):
        """(corner logits as forward, start cube logits (B, n^3) or None)."""
        Bn = batch["cell"].shape[0]
        prefix = self.prefix(batch, Bn, batch["cell"].device)
        out = self.hidden(batch["move"], batch["cube"], batch["cell"], batch["length"], prefix)
        h, start = (out, None) if prefix is None else (out[0], self.start_logits(out[1]) if hasattr(self, "start_head") else None)
        state = batch["state"]
        known = state == B.KNOWN                                          # (B, m, 8)
        n = torch.arange(8, device=h.device)
        before = n[None, :] < n[:, None]                                  # [corner, other]: other comes first
        prev_known = known[..., None, :] | (~known[..., None, :] & before)   # (B, m, 8 corner, 8)
        prev_values = batch["cube"][..., None, :].expand(*known.shape, 8)
        corner = n.expand(*known.shape)
        logits = self.corner_logits(h[..., None, :].expand(*known.shape, h.shape[-1]),
                                    prev_values, prev_known, corner, state == B.OUTSIDE)
        return logits, start


def loss_and_stats(model: GeomScrabble, batch: dict, start_weight: float = 1.0) -> tuple[torch.Tensor, dict]:
    """Cross-entropy over the free corners (the reported 'loss'); level and sign accuracy.
    With a start head, plus start_weight x the start cube's cross-entropy per game."""
    logits, start = model.forward_all(batch)
    free = batch["state"] != B.KNOWN
    lf, tf = logits[free], batch["target"][free]
    loss = F.cross_entropy(lf, tf)
    total = loss
    with torch.no_grad():
        pred = lf.argmax(-1)
        half = LEVELS // 2
        stats = {"loss": float(loss), "level_acc": float((pred == tf).float().mean()),
                 "sign_acc": float(((pred >= half) == (tf >= half)).float().mean()),
                 "level_err": float((pred - tf).abs().float().mean()), "free": int(free.sum())}
    if start is not None:
        sl = F.cross_entropy(start, batch["start"])
        total = loss + start_weight * sl
        stats.update({"start_loss": float(sl.detach()), "start_acc": float((start.argmax(-1) == batch["start"]).float().mean())})
    return total, stats


def take(prefix, rows):
    """The condition tokens (model.prefix) of some games only."""
    if prefix is None:
        return None
    return tuple(t[rows] for t in prefix) if isinstance(prefix, tuple) else prefix[rows]


def save(model: GeomScrabble, path, extra: dict | None = None):
    torch.save({"config": model.cfg.to_dict(), "state": model.state_dict(), **(extra or {})}, path)


def load(path, device="cpu") -> GeomScrabble:
    ck = torch.load(path, map_location=device, weights_only=False)
    model = GeomScrabble(Config(**ck["config"])).to(device)
    model.load_state_dict(ck["state"])
    return model.eval()


def init_from(model: GeomScrabble, path) -> list[str]:
    """Copy the weights of a saved model into `model` where names and shapes agree (e.g.
    the decoder of an unconditioned model into a conditioned one); returns the names
    left as they were."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    own = model.state_dict()
    take = {k: v for k, v in ck["state"].items() if k in own and own[k].shape == v.shape}
    own.update(take)
    model.load_state_dict(own)
    return sorted(set(own) - set(take))
