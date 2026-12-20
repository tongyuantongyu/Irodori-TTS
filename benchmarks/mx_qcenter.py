"""Dynamic query centering for the SM12x scaled MXFP8 attention path."""

import torch
import triton
import triton.language as tl

from irodori_tts.opt_inference.kernels.sm12x.mx_attention import _quantize
from irodori_tts.opt_inference.kernels.sm12x.mxfp8 import (
    _mx_buffers,
    _smoothing,
    _store_mx,
    _transformed,
)


@triton.jit
def _rotary(X, W, Start, T, row, batch, head, B: tl.constexpr, EPS: tl.constexpr):
    d = tl.arange(0, 64)
    pair = tl.arange(0, 32)
    src = (batch * T + row[:, None]) * 5120 + head * 64 + d[None, :]
    x = tl.load(X + src, (row < T)[:, None], 0.0).to(tl.float32)
    a, b = tl.split(tl.reshape(x, (B, 32, 2)))
    inv = tl.rsqrt(tl.sum(a * a + b * b, 1) / 64.0 + EPS)
    wa, wb = tl.split(tl.reshape(tl.load(W + head * 64 + d), (32, 2)))
    a = a * inv[:, None] * wa[None, :]
    b = b * inv[:, None] * wb[None, :]
    if head >= 10:
        return tl.reshape(tl.join(a, b), (B, 64)).to(tl.float16)
    angle = (tl.load(Start + batch) + row).to(tl.float32)[:, None] * tl.exp2(-0.41524101186 * pair)[
        None, :
    ]
    c = tl.cos(angle)
    s = tl.sin(angle)
    return tl.reshape(tl.join(a * c - b * s, a * s + b * c), (B, 64)).to(tl.float16)


@triton.jit
def _query(X, WQ, Start, Q, SQ, Mean, T, G, EPS: tl.constexpr):
    i = tl.program_id(0)
    pid = tl.program_id(1)
    m = i * 64 + tl.arange(0, 64)
    d = tl.arange(0, 64)
    rot = _rotary(X, WQ, Start, T, m, pid // 20, pid % 20, 64, EPS)
    # Masked loads pad the last tile with zero. Count only the real queries.
    center = (tl.sum(rot.to(tl.float32), 0) / tl.minimum(T - i * 64, 64)).to(tl.float16)
    tl.store(Mean + (pid * G + i) * 64 + d, center)
    q, sq = _quantize(tl.reshape(rot - center[None, :], (128, 32)))
    tl.store(Q + (pid * T + m[:, None]) * 64 + d[None, :], tl.reshape(q, (64, 64)), m[:, None] < T)
    tl.store(
        SQ + (pid * 2 + tl.arange(0, 2)[None, :]) * T + m[:, None],
        tl.reshape(sq, (64, 2)),
        m[:, None] < T,
    )


@triton.jit
def _kv(
    X,
    CK,
    CV,
    Mask,
    WK,
    Start,
    Mean,
    Bias,
    K,
    V,
    SK,
    SV,
    T,
    L,
    Width,
    G,
    EPS: tl.constexpr,
    B: tl.constexpr,
    H: tl.constexpr,
):
    tile = tl.program_id(0)
    pid = tl.program_id(1)
    batch = pid // 20
    head = pid % 20
    m = tile * B + tl.arange(0, B)
    d = tl.arange(0, 64)
    target = m < T
    context = (m >= T) & (m < T + Width)
    src = (batch * T + m[:, None]) * 5120 + head * 64 + d[None, :]
    ctx = (batch * Width + m[:, None] - T) * 1280 + head * 64 + d[None, :]
    # A mixed tile bridges target and context. Only the target keys need RoPE.
    if (tile + 1) * B <= T:
        k = _rotary(X + 1280, WK, Start, T, m, batch, head, B, EPS)
        v = tl.load(X + src + 2560)
    else:
        k = tl.load(CK + ctx, context[:, None], 0.0)
        v = tl.load(CV + ctx, context[:, None], 0.0)
        if tile * B < T:
            rot = _rotary(X + 1280, WK, Start, T, m, batch, head, B, EPS)
            k = tl.where(target[:, None], rot, k)
            v = tl.where(target[:, None], tl.load(X + src + 2560, target[:, None], 0.0), v)
    keep = tl.load(Mask + batch * (T + Width) + m, m < T + Width, 0)
    k = tl.where(keep[:, None], k, 0.0).to(tl.float16)
    # Each FP16 correction is shared by 64 queries. Reuse the normalized K
    # before quantizing it, and encode invalid keys in the correction itself.
    for begin in tl.static_range(0, H, 16):
        g = begin + tl.arange(0, 16)
        cm = tl.load(Mean + (pid * G + g[:, None]) * 64 + d[None, :], g[:, None] < G, 0.0)
        correction = tl.dot(cm, tl.trans(k))
        tl.store(
            Bias + (pid * G + g[:, None]) * L + m[None, :],
            tl.where(keep[None, :], correction, -float("inf")),
            g[:, None] < G,
        )
    k8, sk = _quantize(tl.reshape(k, (B * 2, 32)))
    tl.store(K + (pid * L + m[:, None]) * 64 + d[None, :], tl.reshape(k8, (B, 64)))
    tl.store(SK + (pid * 2 + tl.arange(0, 2)[None, :]) * L + m[:, None], tl.reshape(sk, (B, 2)))
    v8, sv = _quantize(
        tl.reshape(tl.trans(tl.where(keep[:, None], v, 0.0).to(tl.float16)), (64 * (B // 32), 32))
    )
    tl.store(V + (pid * 64 + d[:, None]) * L + m[None, :], tl.reshape(v8, (64, B)))
    tl.store(
        SV
        + (pid * (L // 32) + tile * (B // 32) + tl.arange(0, B // 32)[None, :]) * 64
        + d[:, None],
        tl.reshape(sv, (64, B // 32)),
    )


@triton.jit
def _attention(
    Q,
    K,
    V,
    SQ,
    SK,
    SV,
    Bias,
    Gate,
    Y,
    S,
    Smooth,
    T,
    L,
    G,
    M: tl.constexpr,
    N: tl.constexpr,
):
    pid = tl.program_id(1)
    batch = pid // 20
    d = tl.arange(0, 64)
    m = tl.program_id(0) * M + tl.arange(0, M)
    q = tl.load(Q + (pid * T + m[:, None]) * 64 + d[None, :], m[:, None] < T, 0.0)
    sq = tl.load(SQ + (pid * 2 + tl.arange(0, 2)[None, :]) * T + m[:, None], m[:, None] < T, 127)
    top = tl.full((M,), -1.0e30, tl.float32)
    denom = tl.zeros((M,), tl.float32)
    acc = tl.zeros((M, 64), tl.float32)
    for start in range(0, L, N):
        n = start + tl.arange(0, N)
        k = tl.load(K + (pid * L + n[:, None]) * 64 + d[None, :])
        sk = tl.load(SK + (pid * 2 + tl.arange(0, 2)[None, :]) * L + n[:, None])
        v = tl.load(V + (pid * 64 + d[None, :]) * L + n[:, None])
        sv = tl.load(
            SV + (pid * (L // 32) + start // 32 + tl.arange(0, N // 32)[None, :]) * 64 + d[:, None]
        )
        correction = tl.load(Bias + (pid * G + tl.program_id(0)) * L + n).to(tl.float32)
        # (Q - mean) @ K.T + mean @ K.T restores the uncentered logits.
        init = tl.broadcast_to(correction[None, :], (M, N))
        score = tl.dot_scaled(q, sq, "e4m3", tl.trans(k), sk, "e4m3", init)
        mx = tl.maximum(top, tl.max(score, 1))
        scale: tl.constexpr = 0.18033688011112042  # log2(e) / sqrt(64)
        ratio = tl.exp2((top - mx) * scale)
        p = tl.exp2(score * scale - (mx * scale)[:, None])
        denom = denom * ratio + tl.sum(p, 1)
        # Probabilities lie in [0, 1]. E8M0 exponent 119 represents 2**-8.
        sp = tl.full((M, N // 32), 119, tl.uint8)
        pf = (p * 256.0).to(tl.float8e4nv)
        acc = tl.dot_scaled(pf, sp, "e4m3", v, sv, "e4m3", acc * ratio[:, None])
        top = mx
    row = batch * T + m
    col = pid % 20 * 64 + d
    gate = tl.load(Gate + row[:, None] * 5120 + col[None, :], m[:, None] < T, 0.0)
    y = (acc / tl.maximum(denom, 1.0)[:, None]).to(tl.float16)
    y *= tl.sigmoid(gate.to(tl.float32)).to(tl.float16)
    if S is None:
        tl.store(Y + row[:, None] * 1280 + col[None, :], y, m[:, None] < T)
    else:
        y = y.to(tl.float32)
        if Smooth is not None:
            y /= tl.load(Smooth + col)[None, :].to(tl.float32)
        group = tl.arange(0, M * 2)
        pos = tl.program_id(0) * M + group // 2
        block = pid % 20 * 2 + group % 2
        _store_mx(tl.reshape(y, (M * 2, 32)), Y, S, batch * T + pos, block, pos < T, 40)


def attention(x, attn, start, mask, kv, mx_weight=None):
    """Pack projected targets and context, then return gated values or MXFP8 blocks."""
    b, t, d = x.shape
    length = mask.size(1)
    width = length - t
    assert 0 < t <= length and mask.dtype == torch.bool
    assert d == 5120 and x.is_contiguous() and x.dtype == torch.float16
    assert mask.shape == (b, length) and mask.is_contiguous() and start.numel() == b
    if len(kv) == 2:
        ck, cv = kv
    else:
        ck, cv = torch.cat(kv[::2], 1), torch.cat(kv[1::2], 1)
    assert ck.shape == cv.shape == (b, width, 20, 64)
    padded = triton.cdiv(length, 64) * 64
    q = x.new_empty((b, 20, t, 64), dtype=torch.float8_e4m3fn)
    k = x.new_empty((b, 20, padded, 64), dtype=q.dtype)
    v = x.new_empty((b, 20, 64, padded), dtype=q.dtype)
    sq = x.new_empty((b, 20, 2, t), dtype=torch.uint8)
    sk = x.new_empty((b, 20, 2, padded), dtype=torch.uint8)
    sv = x.new_empty((b, 20, padded // 32, 64), dtype=torch.uint8)
    groups = triton.cdiv(t, 64)
    B = 32
    h = triton.cdiv(groups, 16) * 16
    mean = x.new_empty((b, 20, groups, 64))
    bias = x.new_empty((b, 20, groups, padded))
    _query[(groups, b * 20)](
        x,
        attn.q_norm.weight,
        start.contiguous(),
        q,
        sq,
        mean,
        t,
        groups,
        attn.q_norm.eps,
        num_warps=4,
    )
    _kv[(padded // B, b * 20)](
        x,
        ck.contiguous(),
        cv.contiguous(),
        mask,
        attn.k_norm.weight,
        start.contiguous(),
        mean,
        bias,
        k,
        v,
        sk,
        sv,
        t,
        padded,
        width,
        groups,
        attn.q_norm.eps,
        B,
        h,
        num_warps=4,
    )
    if mx_weight is None or _transformed(mx_weight):
        y, scales, smooth = x.new_empty((b, t, 1280)), None, None
    else:
        y, scales = _mx_buffers(x, 1280)
        smooth = _smoothing(mx_weight, 1280)

    _attention[(groups, b * 20)](
        q,
        k,
        v,
        sq,
        sk,
        sv,
        bias,
        x[..., 3840:],
        y,
        scales,
        smooth,
        t,
        padded,
        groups,
        64,
        64,
        num_warps=4,
        num_stages=3,
        maxnreg=160,
    )
    if scales is None:
        return y
    return y, scales.view(torch.float8_e8m0fnu), torch.Size((b, t, 1280))
