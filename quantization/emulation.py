"""Offline rounding tests with NVFP4 or MXFP8 weights and MXFP8 activations."""

from dataclasses import dataclass

import torch
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _mx(X, Smooth, Y, count, groups: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    idx = row[:, None] * 32 + tl.arange(0, 32)[None, :]
    x = tl.load(X + idx, row[:, None] < count, 0.0).to(tl.float32)
    if Smooth is not None:
        x /= tl.load(Smooth + idx % (groups * 32)).to(tl.float32)
    peak = tl.max(tl.abs(x), 1)
    exponent = tl.ceil(tl.log2(tl.maximum(peak / 448.0, 1.0e-20)))
    q = tl.clamp(x * tl.exp2(-exponent)[:, None], -448.0, 448.0).to(tl.float8e4nv)
    tl.store(Y + idx, q.to(tl.float32) * tl.exp2(exponent)[:, None], row[:, None] < count)


def mx(x, smooth=None):
    """Round-trip E4M3 with a dynamic E8M0 scale per 32 adjacent channels."""
    x = x.contiguous()
    assert x.dtype == torch.half and x.size(-1) % 32 == 0
    assert smooth is None or smooth.shape == (x.size(-1),) and smooth.is_contiguous()
    y = torch.empty_like(x)
    count = x.numel() // 32
    _mx[(triton.cdiv(count, 32),)](x, smooth, y, count, x.size(-1) // 32, 32)
    return y


@triton.jit
def _centered_mx(X, Smooth, Y, T, C: tl.constexpr, BLOCK: tl.constexpr, S, Means, Alpha):
    # Save one FP16 mean per channel per window. Quantize the variations
    # across the 32 input channels independently at each time position.
    start = tl.program_id(0) // (C // 32) * BLOCK
    time = start + tl.arange(0, BLOCK)
    channel = tl.program_id(0) % (C // 32) * 32 + tl.arange(0, 32)
    offset = (tl.program_id(1) * T + time[:, None]) * C + channel[None, :]
    valid = time[:, None] < T
    x = tl.load(X + offset, valid, 0.0).to(tl.float32)
    if Alpha is not None:
        a = tl.load(Alpha + channel).to(tl.float32)[None, :]
        z = tl.sin(a * x)
        x = tl.where(valid, (x + z * z / (a + 1.0e-9)).to(tl.float16).to(tl.float32), 0.0)
    scale = tl.load(Smooth + channel).to(tl.float32)
    mean = tl.sum(x, 0) / tl.minimum(T - start, BLOCK)
    center = (mean / scale).to(tl.float16).to(tl.float32)
    delta = x / scale[None, :] - center[None, :]
    peak = tl.max(tl.abs(delta), 1)
    exp = tl.ceil(tl.log2(tl.maximum(peak / 448.0, 1.0e-20)))
    q = tl.clamp(delta * tl.exp2(-exp)[:, None], -448.0, 448.0).to(tl.float8e4nv)
    if S is None:
        tl.store(Y + offset, q.to(tl.float32) * tl.exp2(exp)[:, None] + center[None, :], valid)
    else:
        batch = tl.program_id(1)
        group = tl.program_id(0) % (C // 32)
        window = batch * tl.cdiv(T, BLOCK) + start // BLOCK
        tl.store(Means + window * C + channel, center)
        tl.store(S + (batch * (C // 32) + group) * T + time, exp + 127.0, time < T)
        tl.store(Y + offset, q, valid)


WINDOW = {768: 4, 384: 8, 192: 32, 96: 64}


def centered_mx(x, smooth):
    """MXFP8 deviations plus one FP16 channel mean per short temporal window."""
    b, t, c = x.shape
    block = WINDOW.get(c, 32)
    assert x.dtype == smooth.dtype == torch.half and c % 32 == 0
    assert smooth.shape == (c,) and smooth.is_contiguous() and smooth.device == x.device
    x = x.contiguous()
    y = torch.empty_like(x)
    _centered_mx[(triton.cdiv(t, block) * (c // 32), b)](
        x, smooth, y, t, c, block, None, None, None
    )
    return y


@dataclass
class Emulated:
    weight: torch.Tensor
    smooth: torch.Tensor
    left: torch.Tensor | None = None
    right: torch.Tensor | None = None

    def __call__(self, x):
        y = F.linear(mx(x, self.smooth), self.weight)
        if self.left is not None:
            y = y + F.linear(F.linear(x, self.right), self.left)
        return y


def projection(state, key, w, corrected=False):
    def tensor(name, shape):
        value = state.get(f"{key}.{name}")
        if (
            value is None
            or value.shape != shape
            or value.dtype != torch.half
            or not value.is_contiguous()
        ):
            raise ValueError(f"Invalid calibration tensor {key}.{name}")
        return value.to(w.device)

    n, k = w.shape
    smooth = tensor("smooth", (k,))
    if not ((smooth >= 0.0625) & (smooth <= 16)).all():
        raise ValueError(f"Invalid smoothing scale for {key}")
    return Emulated(
        tensor("corrected" if corrected else "weight", w.shape),
        smooth,
        tensor("left", (n, 32)) if corrected else None,
        tensor("right", (32, k)) if corrected else None,
    )
