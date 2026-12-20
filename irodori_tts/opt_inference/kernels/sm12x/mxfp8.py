"""MXFP8 activation packing and block-scaled projections for SM12x."""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from ...tuning import dispatch
from .mx_scale import quantize_mx
from .mxfp4 import MXFP4

_HAS_SCALED_MM = all(hasattr(F, name) for name in ("scaled_mm", "ScalingType", "SwizzleType"))


@triton.jit
def _store_mx(x, Y, S, row, col, valid, groups: tl.constexpr):
    quant, sf = quantize_mx(x)
    offset = (row * groups + col)[:, None] * 32 + tl.arange(0, 32)[None, :]
    tl.store(Y + offset, quant, valid[:, None])
    # A cuBLASLt scale tile covers 128 rows by four 32-element blocks.
    tile = (row // 128) * ((groups + 3) // 4) + col // 4
    scale = tile * 512 + row % 32 * 16 + row % 128 // 32 * 4 + col % 4
    tl.store(S + scale, sf, valid)
    if groups == 115:
        # TMA zero-fills the final 32 data columns of a 3680-wide input.
        # Their E8M0 factor must be finite even when the buffer is reused.
        tl.store(S + scale + 1, 127, valid & (col == groups - 1))


@triton.jit
def _pack(
    X, Y, S, rows, K: tl.constexpr, GLU: tl.constexpr, BLOCK: tl.constexpr, Gate, Smooth, Center
):
    groups = K // 32
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row, col = i // groups, i % groups
    valid = row < rows
    offsets = row[:, None] * (2 * K if GLU else K) + col[:, None] * 32 + tl.arange(0, 32)[None, :]
    x = tl.load(X + offsets, valid[:, None], 0.0).to(tl.float32)
    if Center is not None:
        x -= tl.load(Center + col[:, None] * 32 + tl.arange(0, 32)[None, :]).to(tl.float32)
    if GLU:
        gate = tl.load(X + offsets + K, valid[:, None], 0.0).to(tl.float32)
        x = x * tl.sigmoid(x) * gate
    if Gate is not None:
        gate = tl.load(Gate + offsets + row[:, None] * 3 * K, valid[:, None], 0.0).to(tl.float32)
        x = (x.to(tl.float16) * tl.sigmoid(gate).to(tl.float16)).to(tl.float32)

    if Smooth is not None:
        x = x / tl.load(Smooth + col[:, None] * 32 + tl.arange(0, 32)[None, :]).to(tl.float32)
    _store_mx(x, Y, S, row, col, valid, groups)


def _mx_buffers(x, k):
    m = x.numel() // x.shape[-1]
    data = torch.empty((triton.cdiv(m, 16) * 16, k), dtype=torch.float8_e4m3fn, device=x.device)
    scales = torch.empty(
        triton.cdiv(m, 128) * triton.cdiv(k, 128) * 512, dtype=torch.uint8, device=x.device
    )
    return data, scales


def pack(x, glu=False, gate=None, smooth=None, *, for_export=False, center=None):
    """Row-major E4M3 and cuBLASLt swizzled E8M0 block scales."""
    k = x.shape[-1] // (2 if glu else 1)
    assert x.is_contiguous() and k % 32 == 0
    if gate is not None:
        assert not glu and gate.shape == x.shape and gate.stride(-2) == 4 * k
    m = x.numel() // x.shape[-1]
    data, scales = _mx_buffers(x, k)
    if for_export:
        # Unused scale slots in partial tiles are part of the serialized buffer.
        scales.fill_(127)
    # The smoothed SwiGLU reads two projections and a scale per element.
    # A smaller group tile keeps the three streams in registers.
    block, warps = (16, 1) if glu and smooth is not None and k == 3680 else (32, 4)
    _pack[(triton.cdiv(m * (k // 32), block),)](
        x, data, scales, m, k, glu, block, gate, smooth, center, num_warps=warps
    )
    return data, scales.view(torch.float8_e8m0fnu)


@triton.jit
def _transform_pack(
    X,
    Gate,
    Smooth,
    Perm,
    Rotation,
    Y,
    S,
    Rows,
    K: tl.constexpr,
    GLU: tl.constexpr,
    M: tl.constexpr,
    Width: tl.constexpr = 1,
):
    # Each program reuses one calibrated 32x32 basis across several tokens.
    group = tl.program_id(0)
    row = tl.program_id(1) * M + tl.arange(0, M)
    d = tl.arange(0, 32)
    col = group * 32 + d
    src = col
    if Perm is not None:
        src = tl.load(Perm + col)
        if Width > 1:
            src = tl.max_contiguous(tl.multiple_of(src, Width), Width)
    idx = row[:, None] * (2 * K if GLU else K) + src[None, :]
    x = tl.load(X + idx, row[:, None] < Rows, 0.0)
    if GLU:
        gate = tl.load(X + idx + K, row[:, None] < Rows, 0.0)
        v = x.to(tl.float32)
        x = (v * tl.sigmoid(v) * gate.to(tl.float32)).to(tl.float16)
    if Gate is not None:
        gate = tl.load(Gate + idx + row[:, None] * 3 * K, row[:, None] < Rows, 0.0)
        x *= tl.sigmoid(gate.to(tl.float32)).to(tl.float16)
    if Smooth is not None:
        x = (x.to(tl.float32) / tl.load(Smooth + col)[None, :].to(tl.float32)).to(tl.float16)
    if Rotation is not None:
        r = tl.load(Rotation + group * 1024 + d[:, None] * 32 + d[None, :])
        x = tl.dot(x, r).to(tl.float16)
    _store_mx(x.to(tl.float32), Y, S, row, group, row < Rows, K // 32)


def _transformed(weight):
    return isinstance(weight, MXFP4) and weight.transformed


def _smoothing(weight, k):
    if isinstance(weight, MXFP4):
        assert weight.smooth is None or weight.smooth.numel() == k
        return weight.smooth
    assert weight[0].size(1) == k
    return weight[2] if len(weight) == 3 else None


def project(x, weight, glu=False, gate=None, b12x=False):
    if isinstance(x, tuple):
        a, sa, shape = x
    elif _transformed(weight):
        shape = x.shape
        k = x.size(-1) // (2 if glu else 1)
        assert x.is_contiguous() and (weight.smooth is None or k == weight.smooth.numel())
        m = x.numel() // x.size(-1)
        a, sa = _mx_buffers(x, k)
        _transform_pack[(k // 32, triton.cdiv(m, 64))](
            x,
            gate,
            weight.smooth,
            weight.perm,
            weight.rotation,
            a,
            sa,
            m,
            k,
            glu,
            64,
            weight.perm_width,
            num_warps=2 if glu and weight.perm is None else 4,
        )
        sa = sa.view(torch.float8_e8m0fnu)
    else:
        smooth = _smoothing(weight, x.size(-1) // (2 if glu else 1))
        if (
            glu
            and gate is None
            and (b12x or isinstance(weight, MXFP4))
            and smooth is not None
            and smooth.shape == (3680,)
            and x.size(-1) == 7360
            and x.dtype == smooth.dtype == torch.half
            and x.is_contiguous()
            and smooth.is_contiguous()
            and x.data_ptr() % 16 == smooth.data_ptr() % 16 == 0
        ):
            from .cute_swiglu import pack as cute_pack

            def pack_glu(threads):
                if threads:
                    return cute_pack(x, smooth, threads)
                return pack(x, glu=True, smooth=smooth)

            a, sa = dispatch(x, ("mx_swiglu", x.numel() // 7360), (0, 64, 128), pack_glu)
        else:
            a, sa = pack(x, glu, gate, smooth)
        shape = x.shape
    if isinstance(weight, MXFP4):
        from .mxfp4 import gemm

        y = gemm(a, sa, weight)
        return y[: shape[:-1].numel()].view(*shape[:-1], -1)
    w, sw = weight[:2]

    def run(tile):
        if tile:
            from .b12x import gemm

            return gemm(a, w, sa, sw, tile)
        block = F.ScalingType.BlockWise1x32
        layout = F.SwizzleType.SWIZZLE_32_4_4
        return F.scaled_mm(a, w.T, sa, block, sw, block, layout, layout, output_dtype=torch.float16)

    if b12x:
        dims = (a.size(0), *w.shape)
        choices = (0, 64, 128) if _HAS_SCALED_MM else (64, 128)
        y = dispatch(a, ("mxfp8", *dims), choices, run)
    elif _HAS_SCALED_MM:
        y = run(0)
    else:
        raise RuntimeError("MXFP8 needs torch.nn.functional.scaled_mm or CUDA 13 with CuTe DSL")
    return y[: shape[:-1].numel()].view(*shape[:-1], -1)
