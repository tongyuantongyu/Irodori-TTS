"""INT8 or MXFP8 Q/K with block-scaled MXFP8 P/V for the v5 Small transformer."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from ....devices import QK_PRECISIONS
from ...tuning import dispatch
from .mxfp8 import _mx_buffers, _smoothing, _store_mx, _transformed


@triton.jit
def _quantize(x):
    peak = tl.max(tl.abs(x), 1).to(tl.float32)
    # Round the scale up to a power of two. E8M0 and FP32 share the same bias.
    bits = (tl.maximum(peak, 2.0**-24) / 448.0).to(tl.uint32, bitcast=True)
    exponent = (bits + 0x7FFFFF) >> 23
    inv = ((254 - exponent) << 23).to(tl.float32, bitcast=True)
    q = x.to(tl.float32) * inv[:, None]
    return q.to(tl.float8e4nv), exponent.to(tl.uint8)


@triton.jit
def _i8(x):
    peak = tl.maximum(tl.max(tl.abs(x), 1), 1.0e-6)
    q = libdevice.rint(x * (127.0 / peak)[:, None]).to(tl.int8)
    return q, peak / 127.0


@triton.jit
def _prepare(
    X,
    CK,
    CV,
    Mask,
    WQ,
    WK,
    Start,
    Frames,
    Q,
    K,
    V,
    SQ,
    SK,
    SV,
    T,
    L,
    Width,
    EPS: tl.constexpr,
    INT8: tl.constexpr,
):
    tile = tl.program_id(0)
    pid = tl.program_id(1)
    batch = pid // 20
    head = pid % 20
    m = tile * 32 + tl.arange(0, 32)
    d = tl.arange(0, 64)
    pair = tl.arange(0, 32)
    # Padded queries have storage but their keys are occupied by context.
    limit = T if Frames is None else tl.load(Frames).to(tl.int32)
    query = m < T
    target = m < limit
    context = (m >= limit) & (m < limit + Width)
    src = (batch * T + m[:, None]) * 5120 + head * 64 + d[None, :]
    ctx = (batch * Width + m[:, None] - limit) * 1280 + head * 64 + d[None, :]
    k = tl.load(CK + ctx, context[:, None], 0.0)
    v = tl.load(CV + ctx, context[:, None], 0.0)
    # A tile can straddle the last target and the first context key.
    # Context keys already include normalization and positional encoding.
    if tile * 32 < T:
        angle = (tl.load(Start + batch) + m).to(tl.float32)[:, None] * tl.exp2(
            -0.41524101186 * pair
        )[None, :]
        c = tl.where(head < 10, tl.cos(angle), 1.0)
        s = tl.where(head < 10, tl.sin(angle), 0.0)
        for i in tl.static_range(2):
            x = tl.load(X + src + i * 1280, target[:, None], 0.0).to(tl.float32)
            a, b = tl.split(tl.reshape(x, (32, 32, 2)))
            inv = tl.rsqrt(tl.sum(a * a + b * b, 1) / 64.0 + EPS)
            weight = WQ if i == 0 else WK
            wa, wb = tl.split(tl.reshape(tl.load(weight + head * 64 + d), (32, 2)))
            a = a * inv[:, None] * wa[None, :]
            b = b * inv[:, None] * wb[None, :]
            rot = tl.reshape(tl.join(a * c - b * s, a * s + b * c), (32, 64)).to(tl.float16)
            if i == 0:
                if INT8:
                    q, sq = _i8(rot.to(tl.float32))
                    tl.store(Q + (pid * T + m[:, None]) * 64 + d[None, :], q, query[:, None])
                    tl.store(SQ + pid * T + m, sq, query)
                else:
                    q, sq = _quantize(tl.reshape(rot, (64, 32)))
                    tl.store(
                        Q + (pid * T + m[:, None]) * 64 + d[None, :],
                        tl.reshape(q, (32, 64)),
                        query[:, None],
                    )
                    tl.store(
                        SQ + (pid * 2 + tl.arange(0, 2)[None, :]) * T + m[:, None],
                        tl.reshape(sq, (32, 2)),
                        query[:, None],
                    )
            else:
                k = tl.where(target[:, None], rot, k)
        v = tl.where(target[:, None], tl.load(X + src + 2560, target[:, None], 0.0), v)

    if INT8:
        k8, sk = _i8(k.to(tl.float32))
        tl.store(K + (pid * L + m[:, None]) * 64 + d[None, :], k8)
        tl.store(SK + pid * L + m, sk)
    else:
        k8, sk = _quantize(tl.reshape(k, (64, 32)))
        tl.store(K + (pid * L + m[:, None]) * 64 + d[None, :], tl.reshape(k8, (32, 64)))
        tl.store(
            SK + (pid * 2 + tl.arange(0, 2)[None, :]) * L + m[:, None], tl.reshape(sk, (32, 2))
        )
    # V is the right operand of P @ V. Group its scales across key positions,
    # excluding masked context so its values cannot affect the block maxima.
    keep = tl.load(Mask + batch * (T + Width) + m, m < T + Width, 0)
    v8, sv = _quantize(tl.trans(tl.where(keep[:, None], v, 0.0).to(tl.float16)))
    tl.store(V + (pid * 64 + d[:, None]) * L + m[None, :], v8)
    tl.store(SV + (pid * (L // 32) + tile) * 64 + d, sv)


@triton.jit
def _attention(
    Q,
    K,
    V,
    SQ,
    SK,
    SV,
    Mask,
    Gate,
    Y,
    S,
    Smooth,
    T,
    L,
    Length,
    M: tl.constexpr,
    N: tl.constexpr,
    Aligned: tl.constexpr,
    INT8: tl.constexpr,
):
    pid = tl.program_id(1)
    batch = pid // 20
    d = tl.arange(0, 64)
    m = tl.program_id(0) * M + tl.arange(0, M)
    q = tl.load(Q + (pid * T + m[:, None]) * 64 + d[None, :], m[:, None] < T, 0.0)
    if INT8:
        sq = tl.load(SQ + pid * T + m, m < T, 0.0).to(tl.float32)
    else:
        sq = tl.load(
            SQ + (pid * 2 + tl.arange(0, 2)[None, :]) * T + m[:, None], m[:, None] < T, 127
        )
    top = tl.full((M,), -1.0e30, tl.float32)
    denom = tl.zeros((M,), tl.float32)
    acc = tl.zeros((M, 64), tl.float32)
    for start in range(0, L, N):
        n = start + tl.arange(0, N)
        k = tl.load(K + (pid * L + n[:, None]) * 64 + d[None, :])
        if INT8:
            sk = tl.load(SK + pid * L + n).to(tl.float32)
        else:
            sk = tl.load(SK + (pid * 2 + tl.arange(0, 2)[None, :]) * L + n[:, None])
        v = tl.load(V + (pid * 64 + d[None, :]) * L + n[:, None])
        sv = tl.load(
            SV + (pid * (L // 32) + start // 32 + tl.arange(0, N // 32)[None, :]) * 64 + d[:, None]
        )
        if Aligned:
            keep = tl.load(Mask + batch * Length + n)
        else:
            keep = tl.load(Mask + batch * Length + n, n < Length, 0)
        if INT8:
            score = (
                tl.dot(q, tl.trans(k), out_dtype=tl.int32).to(tl.float32)
                * sq[:, None]
                * sk[None, :]
            )
        else:
            score = tl.dot_scaled(q, sq, "e4m3", tl.trans(k), sk, "e4m3")
        score = tl.where(keep[None, :], score, -float("inf"))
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


def attention(x, attn, start, mask, kv, mx_weight=None, *, qk_precision="int8", frames=None):
    """Pack projected targets and context, then return gated values or MXFP8 blocks."""
    if qk_precision not in QK_PRECISIONS:
        raise ValueError(f"qk_precision must be one of {QK_PRECISIONS}")
    int8 = qk_precision == "int8"
    b, t, d = x.shape
    length = mask.size(1)
    width = length - t
    assert d == 5120 and x.is_contiguous() and x.dtype == torch.float16
    assert mask.shape == (b, length) and mask.is_contiguous() and start.numel() == b
    if len(kv) == 2:
        ck, cv = kv
    else:
        ck, cv = torch.cat(kv[::2], 1), torch.cat(kv[1::2], 1)
    assert ck.shape == cv.shape == (b, width, 20, 64)
    padded = triton.cdiv(length, 64) * 64
    q = x.new_empty((b, 20, t, 64), dtype=torch.int8 if int8 else torch.float8_e4m3fn)
    k = x.new_empty((b, 20, padded, 64), dtype=q.dtype)
    v = x.new_empty((b, 20, 64, padded), dtype=torch.float8_e4m3fn)
    # Each token and head needs one FP16 INT8 scale or two E8M0 block scales.
    if int8:
        sq = x.new_empty((b, 20, t))
        sk = x.new_empty((b, 20, padded))
    else:
        sq = x.new_empty((b, 20, 2, t), dtype=torch.uint8)
        sk = x.new_empty((b, 20, 2, padded), dtype=torch.uint8)
    sv = x.new_empty((b, 20, padded // 32, 64), dtype=torch.uint8)
    _prepare[(padded // 32, b * 20)](
        x,
        ck.contiguous(),
        cv.contiguous(),
        mask,
        attn.q_norm.weight,
        attn.k_norm.weight,
        start.contiguous(),
        frames,
        q,
        k,
        v,
        sq,
        sk,
        sv,
        t,
        padded,
        width,
        attn.q_norm.eps,
        int8,
        num_warps=4,
    )
    if mx_weight is None or _transformed(mx_weight):
        y, scales, smooth = x.new_empty((b, t, 1280)), None, None
    else:
        y, scales = _mx_buffers(x, 1280)
        smooth = _smoothing(mx_weight, 1280)

    def run(config):
        m, warps, stages = config
        _attention[(triton.cdiv(t, m), b * 20)](
            q,
            k,
            v,
            sq,
            sk,
            sv,
            mask,
            x[..., 3840:],
            y,
            scales,
            smooth,
            t,
            padded,
            length,
            m,
            64,
            padded == length,
            int8,
            num_warps=warps,
            num_stages=stages,
        )

    dispatch(
        x,
        ("int8_attention" if int8 else "mx_attention", b, t, length, scales is not None),
        ((64, 4, 2), (64, 4, 3)),
        run,
    )
    if scales is None:
        return y
    return y, scales.view(torch.float8_e8m0fnu), torch.Size((b, t, 1280))
