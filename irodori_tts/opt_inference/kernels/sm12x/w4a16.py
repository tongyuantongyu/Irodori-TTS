"""MXFP4 weight-only projections for the text backbone."""

import torch
import triton
import triton.language as tl

from ...tuning import dispatch


@triton.jit
def _expand(bits, factor):
    # The E2M1 fields line up with binary16 after a 14-bit exponent bias correction.
    raw = ((bits & 7) << 9) | ((bits & 8) << 12)
    value = raw.to(tl.uint16).to(tl.float16, bitcast=True)
    return (value.to(tl.float32) * factor).to(tl.float16)


@triton.jit
def _linear(
    X, W, Scales, Smooth, Y, M, N: tl.constexpr, K: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr
):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    cols = tl.program_id(1) * BN + tl.arange(0, BN)
    acc = tl.full((BM, BN), 0.0, tl.float32)
    for group in range(K // 32):
        k = group * 32 + tl.arange(0, 32)
        x = tl.load(X + rows[:, None] * K + k[None, :], rows[:, None] < M, 0.0)
        s = tl.load(Smooth + k)
        a = (x.to(tl.float32) / s[None, :].to(tl.float32)).to(tl.float16)
        offsets = cols[:, None] * (K // 2) + group * 16 + tl.arange(0, 16)[None, :]
        packed = tl.load(W + offsets).to(tl.int32)
        exp = tl.load(Scales + cols * (K // 32) + group).to(tl.int32)
        factor = ((exp + 14) << 23).to(tl.float32, bitcast=True)[:, None]
        lo = _expand(packed, factor)
        hi = _expand(packed >> 4, factor)
        b = tl.reshape(tl.join(lo, hi), (BN, 32))
        acc = tl.dot(a, tl.trans(b), acc)
    tl.store(Y + rows[:, None] * N + cols[None, :], acc.to(tl.float16), rows[:, None] < M)


def project(x, codes, scales, smooth):
    n, k = codes.shape[0], x.shape[-1]
    m = x.numel() // k
    assert x.dtype == torch.half and k % 32 == 0 and n % 64 == 0
    assert codes.shape == (n, k // 2) and scales.shape == (n, k // 32) and smooth.shape == (k,)
    y = x.new_empty((*x.shape[:-1], n))

    def run(config):
        bm, bn, warps = config
        _linear[(triton.cdiv(m, bm), n // bn)](
            x.contiguous(),
            codes,
            scales,
            smooth,
            y,
            m,
            n,
            k,
            bm,
            bn,
            num_warps=warps,
        )
        return y

    choices = ((16, 32, 2), (32, 32, 2), (32, 64, 2), (64, 64, 4))
    return dispatch(x, ("w4a16", m, n, k), choices, run)
