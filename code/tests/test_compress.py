"""Tests for code/compress: the band leaves the mesh unchanged, frames and quantization
round-trip, and a lossless codec gives back the same values."""

import sys as _sys
from pathlib import Path as _Path
_CODE = str(_Path(__file__).resolve().parents[1])
if _CODE not in _sys.path:
    _sys.path.insert(0, _CODE)

import shutil
import tempfile

import numpy as np
import pytest
import torch

from compress.grid_video import (Reference, band, dequantize, encode_decode, from_frames, from_volumes, quantize,
                                 to_frames, volumes)
from grid.grid import DT, Grid, GridModel


def _sphere_model(kind, dims=6, seed=0):
    grid = Grid.cube(dims)
    model = GridModel(grid, kind)
    X = torch.as_tensor(grid.vertex_positions(), dtype=DT)
    G = X.norm(dim=1) - 0.55 + 0.05 * torch.randn(len(X), generator=torch.Generator().manual_seed(seed), dtype=DT)
    D = None if kind == "scalar" else 0.3 * torch.randn(len(X), 3, generator=torch.Generator().manual_seed(seed + 1),
                                                        dtype=DT)
    return model, model.join(G, D)


@pytest.mark.parametrize("kind", ["scalar", "warp"])
def test_band_keeps_the_mesh(kind):
    model, p = _sphere_model(kind)
    ref = Reference(model, p, depth=2, n=500)
    b = band(model, p, ref)
    assert b["exact"]
    assert ref.compare(b["q"])["identical"]
    G0, _ = model.split(p)
    G1, D1 = model.split(b["q"])
    assert torch.equal(G0[torch.as_tensor(b["gmask"])], G1[torch.as_tensor(b["gmask"])])   # the band is unchanged
    assert torch.equal(torch.sign(G0), torch.sign(G1))                                      # the rest keeps its sign
    assert float(G1.abs().max()) <= b["T"]
    if D1 is not None:
        assert float(D1[torch.as_tensor(~b["dmask"])].abs().max()) == 0.0


def test_frames_round_trip():
    vol = np.arange(5 * 6 * 7 * 3, dtype=np.uint16).reshape(5, 6, 7, 3)
    for layout in ("video", "mosaic"):
        for axis in "xyz":
            fr = to_frames(vol, axis, layout)
            assert fr.shape[1] % 2 == 0 and fr.shape[2] % 2 == 0
            assert np.array_equal(from_frames(fr, vol.shape, axis, layout), vol)


def test_quantization_keeps_zero_and_the_range():
    x = np.array([-2.0, -1.0, 0.0, 0.5, 2.0])
    for bits in (8, 10, 12, 16):
        q = quantize(x, 2.0, bits)
        assert q.min() >= 1 and q.max() <= 2 ** bits - 1
        y = dequantize(q, 2.0, bits)
        assert y[2] == 0.0 and y[0] == -2.0 and y[-1] == 2.0
        assert np.abs(y - x).max() <= 2.0 / (2 ** (bits - 1) - 1) / 2 + 1e-12


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_lossless_codec_round_trip():
    model, p = _sphere_model("warp")
    vols = volumes(model, p)
    dec = {}
    with tempfile.TemporaryDirectory() as d:
        for k, v in vols.items():
            r = float(np.abs(v).max())
            fr = to_frames(quantize(v, r, 16), "z", "video")
            out, nbytes, _ = encode_decode(fr, "ffv1", 16, 0, _Path(d) / f"{k}.nut")
            assert np.array_equal(out, fr) and nbytes > 0
            dec[k] = dequantize(from_frames(out, v.shape, "z", "video"), r, 16)
    q = from_volumes(model, dec)
    assert float((q - p).abs().max()) < 1e-4
