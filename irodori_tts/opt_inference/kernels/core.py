"""Triton kernels for v5 Small. Intermediate reductions stay in registers."""

import ctypes
import os
from functools import cache

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from ..tuning import dispatch
from .gemm import try_matmul


@triton.jit
def _gated(
    A,
    B,
    Y,
    N,
    D: tl.constexpr,
    SA: tl.constexpr,
    SB: tl.constexpr,
    GLU: tl.constexpr,
    BLOCK: tl.constexpr,
):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row = idx // D
    a = tl.load(A + idx + row * (SA - D), idx < N, 0.0).to(tl.float32)
    b = tl.load(B + idx + row * (SB - D), idx < N, 0.0)
    # Match the half rounding boundary between SiLU or sigmoid and the product.
    z = tl.div_rn(a, 1.0 + libdevice.exp(-a)) if GLU else tl.sigmoid(a)
    tl.store(Y + idx, z.to(tl.float16) * b, idx < N)


def gated(x, gate=None):
    a, b = x.chunk(2, -1) if gate is None else (gate, x)
    y = torch.empty(b.shape, dtype=b.dtype, device=b.device)
    _gated[(triton.cdiv(y.numel(), 1024),)](
        a, b, y, y.numel(), y.size(-1), a.stride(-2), b.stride(-2), gate is None, 1024
    )
    return y


@cache
def _hgemm():
    # Use the PyTorch stream's cuBLAS handle without changing process-wide math flags.
    if os.name != "nt" or not torch.version.cuda:
        return None
    major = torch.version.cuda.split(".")[0]
    try:
        fn = ctypes.WinDLL(f"cublas64_{major}.dll").cublasHgemm
    except (OSError, AttributeError):
        return None
    ptr, i = ctypes.c_void_p, ctypes.c_int
    fn.argtypes = [ptr, i, i, i, i, i, ptr, ptr, i, ptr, i, ptr, ptr, i]
    fn.restype = i
    return fn


@triton.jit
def _linear(X, W, Y, M, N: tl.constexpr, K: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    cols = tl.program_id(1) * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), tl.float16)
    for start in range(0, K, 32):
        k = start + tl.arange(0, 32)
        a = tl.load(X + rows[:, None] * K + k[None, :], rows[:, None] < M, 0.0)
        b = tl.load(W + cols[None, :] * K + k[:, None], cols[None, :] < N, 0.0)
        acc = tl.dot(a, b, acc, out_dtype=tl.float16)
    tl.store(Y + rows[:, None] * N + cols[None, :], acc, (rows[:, None] < M) & (cols[None, :] < N))


def half_linear(x, weight):
    n, k = weight.shape
    if not (
        x.is_cuda
        and x.dtype == weight.dtype == torch.half
        and x.device == weight.device
        and k % 32 == 0
        and x.size(-1) == k
        and x.is_contiguous()
        and weight.is_contiguous()
    ):
        return F.linear(x, weight)
    m = x.numel() // k

    def run(tile):
        if tile == "torch":
            return F.linear(x, weight)
        if tile == "blas":
            return _blas_linear(x, weight)
        bm, bn = tile
        y = x.new_empty(*x.shape[:-1], n)
        _linear[(triton.cdiv(m, bm), triton.cdiv(n, bn))](
            x, weight, y, m, n, k, bm, bn, num_warps=4, num_stages=3
        )
        return y

    choices = ("torch", (64, 64), (128, 128), "blas")
    return dispatch(x, ("fp16", m, n, k), choices, run)


def _blas_linear(x, weight):
    fn = _hgemm()
    if fn is None:
        return F.linear(x, weight)
    n, k = weight.shape
    if not (
        x.dtype == weight.dtype == torch.float16
        and x.size(-1) == k
        and x.is_cuda
        and x.device == weight.device
        and x.is_contiguous()
        and weight.is_contiguous()
    ):
        return F.linear(x, weight)
    y = x.new_empty(*x.shape[:-1], n)
    # Column-major C = W^T X has the same storage as the row-major linear output.
    one = ctypes.c_uint16(0x3C00)
    zero = ctypes.c_uint16(0)
    with torch.cuda.device(x.device):
        if try_matmul(x, weight, y):
            return y
        status = fn(
            torch.cuda.current_blas_handle(),
            1,
            0,
            n,
            x.numel() // k,
            k,
            ctypes.byref(one),
            weight.data_ptr(),
            k,
            x.data_ptr(),
            k,
            ctypes.byref(zero),
            y.data_ptr(),
            n,
        )
    if status:
        raise RuntimeError(f"cublasHgemm failed with status {status}")
    return y


def project(x, weight, glu=False, gate=None, half_accum=False):
    if glu or gate is not None:
        x = gated(x, gate)
    return half_linear(x, weight) if half_accum else F.linear(x, weight)


@triton.jit
def _norm_values(
    X,
    W,
    EPS: tl.constexpr,
    D: tl.constexpr,
    H: tl.constexpr,
    BLOCK: tl.constexpr,
    MOD: tl.constexpr,
    Residual,
    Gate,
):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    idx = row * D + col
    x = tl.load(X + idx, col < D, 0.0).to(tl.float32)
    if Residual is not None:
        r = tl.load(Residual + idx, col < D, 0.0).to(tl.float32)
        if Gate is not None:
            x = x * tl.load(Gate + col, col < D, 0.0).to(tl.float32)
        x = (r + x).to(tl.float16).to(tl.float32)
        tl.store(Residual + idx, x, col < D)
    x = x * tl.rsqrt(tl.sum(x * x, 0) / D + EPS)
    if MOD:
        shift = tl.load(W + col, col < D, 0.0)
        scale = tl.load(W + D + col, col < D, 0.0)
        x = x * scale + shift
    else:
        x = x * tl.load(W + (row % H) * D + col, col < D, 0.0)
    return x, col, idx


@triton.jit
def _norm(
    X,
    Y,
    W,
    EPS: tl.constexpr,
    D: tl.constexpr,
    H: tl.constexpr,
    BLOCK: tl.constexpr,
    MOD: tl.constexpr,
    Residual,
    Gate,
):
    x, col, idx = _norm_values(X, W, EPS, D, H, BLOCK, MOD, Residual, Gate)
    tl.store(Y + idx, x, col < D)


def norm(x, w, eps, *, mod=False, residual=None, gate=None, warps=None):
    x = x.contiguous()
    d = x.shape[-1]
    y = torch.empty_like(x)
    _norm[(x.numel() // d,)](
        x,
        y,
        w,
        eps,
        d,
        1 if mod else w.numel() // d,
        triton.next_power_of_2(d),
        mod,
        residual,
        gate,
        num_warps=warps or (1 if d <= 128 else 4),
    )
    return y


@triton.jit
def _qk(X, Q, K, V, WQ, WK, Start, Frames, T, Width, EPS: tl.constexpr):
    # Four heads per program, 20 heads in each of Q, K, V and the output gate.
    group = tl.program_id(0)
    row = group // 5
    h = (group % 5) * 4 + tl.arange(0, 4)
    j = tl.arange(0, 32)
    col = h[:, None] * 64 + tl.arange(0, 64)[None, :]
    batch = row // T
    kv_row = row + batch * Width
    limit = T if Frames is None else tl.load(Frames).to(tl.int32)
    target = row % T < limit
    angle = (tl.load(Start + batch) + row % T).to(tl.float32) * tl.exp2(-0.41524101186 * j)
    c = tl.where(h[:, None] < 10, tl.cos(angle)[None, :], 1.0)
    s = tl.where(h[:, None] < 10, tl.sin(angle)[None, :], 0.0)
    for i in tl.static_range(2):
        src = X + row * 5120 + i * 1280 + col
        pairs = tl.reshape(tl.load(src), (4, 32, 2))
        a, b = tl.split(pairs.to(tl.float32))
        inv = tl.rsqrt(tl.sum(a * a + b * b, 1) / 64.0 + EPS)
        w = WQ if i == 0 else WK
        wa, wb = tl.split(tl.reshape(tl.load(w + col), (4, 32, 2)))
        a = a * inv[:, None] * wa
        b = b * inv[:, None] * wb
        dst = Q + row * 1280 if i == 0 else K + kv_row * 1280
        tl.store(
            dst + col,
            tl.reshape(tl.join(a * c - b * s, a * s + b * c), (4, 64)),
            mask=None if i == 0 else target,
        )
    if V is not None:
        tl.store(V + kv_row * 1280 + col, tl.load(X + row * 5120 + 2560 + col), target)


def qk(x, attn, start, kv=None, *, frames=None):
    b, t, _ = x.shape
    q = x.new_empty(b, t, 20, 64)
    k, v = (torch.empty_like(q), None) if kv is None else kv
    _qk[(b * t * 5,)](
        x,
        q,
        k,
        v,
        attn.q_norm.weight,
        attn.k_norm.weight,
        start.contiguous(),
        frames,
        t,
        k.size(1) - t,
        attn.q_norm.eps,
        num_warps=4,
    )
    return q, k


@triton.jit
def _latent_qk(X, Q, K, WQ, WK, Cos, Sin, T, HEADS: tl.constexpr, EPS: tl.constexpr):
    # Latent encoders rotate every head at patch positions.
    idx = tl.program_id(0)
    row, head = idx // HEADS, idx % HEADS
    col = head * 64 + tl.arange(0, 64)
    phase_idx = (row % T) * 32 + tl.arange(0, 32)
    c, s = tl.load(Cos + phase_idx), tl.load(Sin + phase_idx)
    for i in tl.static_range(2):
        x = tl.load(X + (row * 4 + i) * HEADS * 64 + col).to(tl.float32)
        w = WQ if i == 0 else WK
        x = x * tl.rsqrt(tl.sum(x * x, 0) / 64.0 + EPS) * tl.load(w + col)
        a, b = tl.split(tl.reshape(x.to(tl.float16), (32, 2)))
        y = tl.join(a * c - b * s, a * s + b * c)
        dst = Q if i == 0 else K
        tl.store(dst + row * HEADS * 64 + col, tl.reshape(y, (64,)))


def latent_attention(combined, attn, factors, mask, *, mx_weight=None):
    b, t, width = combined.shape
    d = width // 4
    assert d == attn.heads * 64 and combined.is_contiguous()
    q = combined.new_empty(b, t, attn.heads, 64)
    k = torch.empty_like(q)
    _latent_qk[(b * t * attn.heads,)](
        combined,
        q,
        k,
        attn.q_norm.weight,
        attn.k_norm.weight,
        *factors,
        t,
        attn.heads,
        attn.q_norm.eps,
        num_warps=1,
        enable_fp_fusion=False,
    )
    v = combined.view(b, t, 4, attn.heads, 64)[:, :, 2]
    if mx_weight is not None:
        from .sm12x.fused import gated_attention as packed_attention

        return packed_attention(
            q, k, v, mask, combined[..., 3 * d :], mx_weight=mx_weight, encoder=True
        )
    return gated_attention(q, k, v, mask, combined[..., 3 * d :], encoder=True)


@triton.jit
def _attention_values(
    Q,
    K,
    V,
    Mask,
    Gate,
    T,
    L,
    M: tl.constexpr,
    N: tl.constexpr,
    ALIGNED: tl.constexpr,
    HEADS: tl.constexpr,
    ENCODER: tl.constexpr,
):
    D: tl.constexpr = HEADS * 64
    pid = tl.program_id(1)
    batch = pid // HEADS
    d = pid % HEADS * 64 + tl.arange(0, 64)
    m = tl.program_id(0) * M + tl.arange(0, M)
    qoff = (batch * T + m[:, None]) * D + d[None, :]
    q = tl.load(Q + qoff, m[:, None] < T, 0.0)
    top = tl.full((M,), -1.0e30, tl.float32)
    denom = tl.zeros((M,), tl.float32)
    acc = tl.zeros((M, 64), tl.float32)
    for start in range(0, L, N):
        n = start + tl.arange(0, N)
        rows = (batch * L + n[:, None]) * D
        off = rows + d[None, :]
        voff = rows * 4 + d[None, :] if ENCODER else off
        if ALIGNED:
            k = tl.load(K + off)
            v = tl.load(V + voff)
            keep = tl.load(Mask + batch * L + n)
        else:
            k = tl.load(K + off, n[:, None] < L, 0.0)
            v = tl.load(V + voff, n[:, None] < L, 0.0)
            keep = tl.load(Mask + batch * L + n, n < L, 0)
        if ENCODER:
            score = tl.dot(q, tl.trans(k))
        else:
            score = tl.dot(q, tl.trans(k), out_dtype=tl.float16).to(tl.float32)
        score = tl.where(keep[None, :], score, -float("inf"))
        mx = tl.maximum(top, tl.max(score, 1))
        scale: tl.constexpr = 0.18033688011112042  # log2(e) / sqrt(head_dim)
        ratio = tl.exp2((top - mx) * scale)
        p = tl.exp2(score * scale - (mx * scale)[:, None])
        denom = denom * ratio + tl.sum(p, 1)
        if ENCODER:
            acc = tl.dot(p.to(tl.float16), v, acc * ratio[:, None])
        else:
            acc = acc * ratio[:, None] + tl.dot(p.to(tl.float16), v, out_dtype=tl.float16).to(
                tl.float32
            )
        top = mx
    gate = tl.load(Gate + (batch * T + m[:, None]) * (4 * D) + d[None, :], m[:, None] < T, 0.0)
    y = (acc / tl.maximum(denom, 1.0)[:, None]).to(tl.float16)
    y *= tl.sigmoid(gate.to(tl.float32)).to(tl.float16)
    return y


@triton.jit
def _attention(
    Q,
    K,
    V,
    Mask,
    Gate,
    Y,
    T,
    L,
    M: tl.constexpr,
    N: tl.constexpr,
    ALIGNED: tl.constexpr,
    HEADS: tl.constexpr,
    ENCODER: tl.constexpr,
):
    y = _attention_values(Q, K, V, Mask, Gate, T, L, M, N, ALIGNED, HEADS, ENCODER)
    m = tl.program_id(0) * M + tl.arange(0, M)
    offset = (tl.program_id(1) // HEADS * T + m) * HEADS * 64
    d = tl.program_id(1) % HEADS * 64 + tl.arange(0, 64)
    tl.store(Y + offset[:, None] + d[None, :], y, m[:, None] < T)


def gated_attention(q, k, v, mask, gate, *, encoder=False, alternative=None):
    b, t, heads, size = q.shape
    y = q.new_empty(b, t, heads * size)
    launch_attention(_attention, q, k, v, mask, gate, y, encoder, alternative=alternative)
    return y


def launch_attention(kernel, q, k, v, mask, gate, y, encoder, *epilogue, alternative=None):
    """Gated attention with one key mask per row and optional packed encoder values."""
    b, t, heads, size = q.shape
    d = heads * size
    assert size == 64 and q.is_contiguous() and k.is_contiguous() and mask.is_contiguous()
    assert v.stride(-3) == 4 * d if encoder else v.is_contiguous()
    assert gate.stride(-2) == 4 * d and gate.stride(-1) == 1

    def run(config):
        if config == "cute":
            return alternative(y)
        m, warps, stages = config
        kernel[(triton.cdiv(t, m), b * heads)](
            q,
            k,
            v,
            mask,
            gate,
            y,
            t,
            k.size(1),
            m,
            32,
            k.size(1) % 32 == 0,
            heads,
            encoder,
            *epilogue,
            num_warps=warps,
            num_stages=stages,
        )

    dispatch(
        q,
        ("attention", b, t, k.size(1), heads, encoder, bool(epilogue)),
        ((32, 2, 2), (64, 4, 2), (64, 4, 3)) + (("cute",) if alternative is not None else ()),
        run,
    )


@triton.jit
def _guided_step(X, V, Y, Scales, Step, Size, Stride, Count: tl.constexpr, Block: tl.constexpr):
    batch = tl.program_id(1)
    col = tl.program_id(0) * Block + tl.arange(0, Block)
    valid = col < Size
    pos = batch * Size + col
    v = V + batch * Stride + col
    full = tl.load(v, valid, 0.0)
    velocity = full
    # Match the FP16 rounding after each branch of independent guidance.
    for j in tl.static_range(Count):
        dropped = tl.load(v + (j + 1) * tl.num_programs(1) * Stride, valid, 0.0)
        correction = ((full - dropped).to(tl.float32) * Scales[j]).to(tl.float16)
        velocity += correction
    x = tl.load(X + pos, valid, 0.0)
    delta = (velocity.to(tl.float32) * Step).to(tl.float16)
    tl.store(Y + pos, x + delta, valid)


def guided_step(x, velocities, scales, step):
    """Combine full-batch guidance branches and the Euler update."""
    x = x.contiguous()
    if velocities.stride(-1) != 1 or velocities.stride(-2) != x.size(-1):
        velocities = velocities.contiguous()
    y = torch.empty_like(x)
    size = x.size(1) * x.size(2)
    _guided_step[(triton.cdiv(size, 512), x.size(0))](
        x,
        velocities,
        y,
        scales,
        step,
        size,
        velocities.stride(0),
        len(scales),
        512,
        enable_fp_fusion=False,
    )
    return y


@triton.jit
def _snake(X, A, Bias, Skip, Y, N, C: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X + i, i < N, 0.0)
    if Bias is not None:
        x = x + tl.load(Bias + i % C)
    if Skip is not None:
        y = x + tl.load(Skip + i, i < N, 0.0)
    else:
        a = tl.load(A + i % C).to(tl.float32)
        x = x.to(tl.float32)
        z = tl.sin(a * x)
        y = x + z * z / (a + 1.0e-9)
    tl.store(Y + i, y, i < N)


def snake(x, alpha, bias=None, skip=None):
    x = x.transpose(1, 2).contiguous()
    if skip is not None:
        skip = skip.transpose(1, 2).contiguous()
        assert skip.shape == x.shape
    y = torch.empty_like(x)
    _snake[(triton.cdiv(x.numel(), 1024),)](x, alpha, bias, skip, y, x.numel(), x.shape[-1], 1024)
    return y.transpose(1, 2)


@triton.jit
def _upsample(
    X,
    W,
    B,
    Y,
    T,
    C: tl.constexpr,
    S: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    WIDE: tl.constexpr,
):
    # With kernel width 2*S, each group of S output positions combines
    # the first S taps for frame r and the last S taps for frame r-1.
    pid = tl.program_id(0)
    batch = tl.program_id(1)
    rows = pid // (S * C // N) * M + tl.arange(0, M)
    col = pid % (S * C // N) * N + tl.arange(0, N)
    k = tl.arange(0, K)
    acc = tl.full((M, N), 0, tl.float32 if WIDE else tl.float16)
    for i in range(0, 4 * C, K):
        r = rows - i // (2 * C)
        idx = (batch * T + r[:, None]) * (2 * C) + i % (2 * C) + k[None, :]
        a = tl.load(X + idx, (r[:, None] >= 0) & (r[:, None] < T), 0.0)
        b = tl.load(
            W + (i % (2 * C) + k[:, None]) * (2 * S * C) + (i // (2 * C)) * S * C + col[None, :]
        )
        acc = tl.dot(a, b, acc, out_dtype=tl.float32 if WIDE else tl.float16)
    bias = tl.load(B + col % C)
    y = acc.to(tl.float16) + bias[None, :]
    pos = rows[:, None] * (S * C) + col[None, :] - (S // 2) * C
    tl.store(Y + batch * T * (S * C) + pos, y, (pos >= 0) & (pos < T * S * C))


def upsample(x, weight, bias, wide):
    b, _, t = x.shape
    c = weight.size(1)
    s = weight.size(-1) // 2
    y = x.new_empty(b, t * s, c)

    def run(tile):
        m, n = tile
        _upsample[(triton.cdiv(t + 1, m) * (s * c // n), b)](
            x, weight, bias, y, t, c, s, m, n, 32, wide, num_warps=4, num_stages=3
        )

    dispatch(
        x,
        ("upsample", b, t, c, s, wide),
        ((64, 64), (128, 64))
        + (((256, 64),) if c == 192 and not wide else ())
        + (((128, 128),) if c >= 384 and not wide else ()),
        run,
    )
    return y.transpose(1, 2)


@triton.jit
def _decoder_conv(
    X,
    W,
    Bias,
    Alpha,
    Skip,
    Y,
    T,
    C: tl.constexpr,
    D: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    WIDE: tl.constexpr,
):
    # NHWC with singleton height gives [batch, time, channels] and [out, tap, in].
    pid = tl.program_id(0)
    batch = tl.program_id(1)
    row = pid // (C // N) * M + tl.arange(0, M)
    col = pid % (C // N) * N + tl.arange(0, N)
    kk = tl.arange(0, K)
    xbase = X + batch * T * C
    if Skip is not None:
        # The pointwise projection is bandwidth limited and can afford wide accumulators.
        acc = tl.full((M, N), 0, tl.float32)
        for k in range(0, C, K):
            x = tl.load(xbase + row[:, None] * C + k + kk[None, :], row[:, None] < T, 0.0)
            w = tl.load(W + col[None, :] * C + k + kk[:, None])
            acc = tl.dot(x, w, acc)
    else:
        # Implicit GEMM with zero padding at each individual clip boundary.
        # At 48 kHz, wider accumulator registers reduce periodic rounding
        # errors in quiet passages without widening the activation buffers.
        acc = tl.full((M, N), 0, tl.float32 if WIDE else tl.float16)
        for k in range(0, 7 * C, K):
            index = row + (k // C - 3) * D
            x = tl.load(
                xbase + index[:, None] * C + (k % C) + kk[None, :],
                (index[:, None] < T) & (index[:, None] >= 0),
                0.0,
            )
            w = tl.load(W + col[None, :] * (7 * C) + k + kk[:, None])
            acc = tl.dot(x, w, acc, out_dtype=tl.float32 if WIDE else tl.float16)
    offset = (batch * T + row[:, None]) * C + col[None, :]
    valid = row[:, None] < T
    y = acc.to(tl.float16) + tl.load(Bias + col)[None, :]
    if Skip is not None:
        y = y + tl.load(Skip + offset, valid, 0.0)
    else:
        a = tl.load(Alpha + col).to(tl.float32)[None, :]
        z = tl.sin(a * y.to(tl.float32))
        y = y.to(tl.float32) + z * z / (a + 1.0e-9)
    tl.store(Y + offset, y, valid)


def decoder_conv(x, weight, bias, *, alpha=None, dilation=1, skip=None, wide=False):
    """Fuse the 7-tap Snake or 1-tap residual epilogue for DACVAE decoder blocks."""
    b, c, t = x.shape
    y = torch.empty_like(x)

    def run(tile):
        m, n, k = tile
        _decoder_conv[(triton.cdiv(t, m) * (c // n), b)](
            x,
            weight,
            bias,
            alpha,
            skip,
            y,
            t,
            c,
            dilation,
            m,
            n,
            k,
            wide,
            num_warps=4,
            num_stages=3,
        )

    dispatch(
        x,
        ("conv", b, t, c, dilation, skip is not None, wide),
        ((64, 32, 32), (128, 32, 32))
        + (((256, 32, 32),) if c == 96 else ((128, 64, 32),))
        + (((128, 32, 64),) if c == 192 and skip is not None else ()),
        run,
    )
    return y


@triton.jit
def _phase(P, C, S, N, BASE: tl.constexpr):
    i = tl.program_id(0) * 256 + tl.arange(0, 256)
    pos = tl.load(P + i // 32, i < N, 0)
    angle = pos.to(tl.float32) * tl.exp2(BASE * (i % 32))
    tl.store(C + i, tl.cos(angle), i < N)
    tl.store(S + i, tl.sin(angle), i < N)


def phase(positions, base=10000.0):
    import math

    positions = positions.contiguous()
    c = positions.new_empty((*positions.shape, 32), dtype=torch.half)
    s = torch.empty_like(c)
    _phase[(triton.cdiv(c.numel(), 256),)](positions, c, s, c.numel(), -math.log2(base) / 32)
    return c.unsqueeze(-2), s.unsqueeze(-2)


def rotate(x, factors):
    a, b = x[..., ::2], x[..., 1::2]
    c, s = factors
    return torch.stack((a * c - b * s, a * s + b * c), -1).flatten(-2)
