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

Float32 (the board and the meshes stay float64).
"""

from __future__ import annotations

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

    def hidden(self, move, cube, cell, length) -> torch.Tensor:
        """(B, m, d): the vector at each move token. move (B, m, MOVE_FEATURES), cube (B, m, 8),
        cell (B, m, 3), length (B,) moves per game."""
        Bn, m, _ = move.shape
        x = torch.stack([self.move_in(move), self.cube_in(cube)], 2).reshape(Bn, 2 * m, -1)
        ang = self.rope.angles(cell.repeat_interleave(2, dim=1))
        T = 2 * m
        idx = torch.arange(T, device=move.device)
        valid = idx[None, :] < 2 * length.to(move.device)[:, None]       # (B, T)
        mask = (idx[None, :, None] >= idx[None, None, :]) & valid[:, None, :]
        mask = mask[:, None]                                             # (B, 1, T, T)
        for blk in self.blocks:
            x = blk(x, ang, mask)
        return self.ln(x)[:, 0::2]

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
        h = self.hidden(batch["move"], batch["cube"], batch["cell"], batch["length"])
        state = batch["state"]
        known = state == B.KNOWN                                          # (B, m, 8)
        n = torch.arange(8, device=h.device)
        before = n[None, :] < n[:, None]                                  # [corner, other]: other comes first
        prev_known = known[..., None, :] | (~known[..., None, :] & before)   # (B, m, 8 corner, 8)
        prev_values = batch["cube"][..., None, :].expand(*known.shape, 8)
        corner = n.expand(*known.shape)
        return self.corner_logits(h[..., None, :].expand(*known.shape, h.shape[-1]),
                                  prev_values, prev_known, corner, state == B.OUTSIDE)


def loss_and_stats(model: GeomScrabble, batch: dict) -> tuple[torch.Tensor, dict]:
    """Cross-entropy over the free corners; level and sign accuracy."""
    logits = model(batch)
    free = batch["state"] != B.KNOWN
    lf, tf = logits[free], batch["target"][free]
    loss = F.cross_entropy(lf, tf)
    with torch.no_grad():
        pred = lf.argmax(-1)
        half = LEVELS // 2
        stats = {"loss": float(loss), "level_acc": float((pred == tf).float().mean()),
                 "sign_acc": float(((pred >= half) == (tf >= half)).float().mean()),
                 "level_err": float((pred - tf).abs().float().mean()), "free": int(free.sum())}
    return loss, stats


def save(model: GeomScrabble, path, extra: dict | None = None):
    torch.save({"config": model.cfg.to_dict(), "state": model.state_dict(), **(extra or {})}, path)


def load(path, device="cpu") -> GeomScrabble:
    ck = torch.load(path, map_location=device, weights_only=False)
    model = GeomScrabble(Config(**ck["config"])).to(device)
    model.load_state_dict(ck["state"])
    return model.eval()
