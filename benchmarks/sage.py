"""Masked Sage-style INT8 QK with FP16 or block-scaled FP8 PV for v5 Small."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from irodori_tts.opt_inference.kernels import core
from irodori_tts.opt_inference.kernels.sm12x.mx_attention import _quantize
from irodori_tts.opt_inference.kernels.sm12x.mxfp8 import (
    _mx_buffers,
    _smoothing,
    _store_mx,
    _transformed,
)


@triton.jit
def _mean(K, Mask, Mean, L, B: tl.constexpr):
    pid = tl.program_id(0)
    batch = pid // 20
    n = tl.arange(0, B)
    col = (pid % 20) * 64 + tl.program_id(1) * 8 + tl.arange(0, 8)
    keep = tl.load(Mask + batch * L + n, n < L, 0).to(tl.int1)
    vals = tl.load(K + ((batch * L + n) * 1280)[:, None] + col[None, :], keep[:, None], 0.0).to(
        tl.float32
    )
    count = tl.maximum(tl.sum(keep.to(tl.int32), 0), 1)
    tl.store(Mean + batch * 1280 + col, tl.sum(vals, 0) / count)


@triton.jit
def _i8(x):
    peak = tl.maximum(tl.max(tl.abs(x), 1), 1.0e-6)
    q = libdevice.rint(x * (127.0 / peak)[:, None]).to(tl.int8)
    return q, peak / 127.0


@triton.jit
def _convert(Q0, K0, V0, Mask, Mean, Q, K, V, SQ, SK, SV, T, L, Padded):
    tile = tl.program_id(0)
    pid = tl.program_id(1)
    batch = pid // 20
    n = tile * 32 + tl.arange(0, 32)
    d = tl.arange(0, 64)
    col = pid % 20 * 64 + d
    row = pid * Padded + n
    qidx = (batch * T + n)[:, None] * 1280 + col[None, :]
    idx = (batch * L + n)[:, None] * 1280 + col[None, :]
    if tile * 32 < T:
        q = tl.load(Q0 + qidx, n[:, None] < T, 0.0).to(tl.float32)
        q8, sq = _i8(q)
        tl.store(Q + (pid * T + n)[:, None] * 64 + d[None, :], q8, n[:, None] < T)
        tl.store(SQ + pid * T + n, sq, n < T)
    keep = tl.load(Mask + batch * L + n, n < L, 0).to(tl.int1)
    k = tl.load(K0 + idx, keep[:, None], 0.0).to(tl.float32)
    k -= tl.load(Mean + batch * 1280 + col)[None, :].to(tl.float32)
    k8, sk = _i8(k)
    tl.store(K + row[:, None] * 64 + d[None, :], k8)
    tl.store(SK + row, sk)
    v = tl.load(V0 + idx, keep[:, None], 0.0)
    if SV is not None:
        v8, sv = _quantize(tl.trans(v))
        tl.store(V + (pid * 64 + d[:, None]) * Padded + n[None, :], v8)
        tl.store(SV + (pid * (Padded // 32) + tile) * 64 + d, sv)
    else:
        tl.store(V + row[:, None] * 64 + d[None, :], v)


@triton.jit
def _prepare(
    X,
    CK,
    CV,
    Mask,
    WQ,
    WK,
    Start,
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
):
    tile = tl.program_id(0)
    pid = tl.program_id(1)
    batch = pid // 20
    head = pid % 20
    m = tile * 32 + tl.arange(0, 32)
    d = tl.arange(0, 64)
    pair = tl.arange(0, 32)
    target = m < T
    context = (m >= T) & (m < T + Width)
    src = (batch * T + m[:, None]) * 5120 + head * 64 + d[None, :]
    ctx = (batch * Width + m[:, None] - T) * 1280 + head * 64 + d[None, :]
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
                q, sq = _i8(rot.to(tl.float32))
                tl.store(Q + (pid * T + m[:, None]) * 64 + d[None, :], q, target[:, None])
                tl.store(SQ + pid * T + m, sq, target)
            else:
                k = tl.where(target[:, None], rot, k)
        v = tl.where(target[:, None], tl.load(X + src + 2560, target[:, None], 0.0), v)

    k8, sk = _i8(k.to(tl.float32))
    tl.store(K + (pid * L + m[:, None]) * 64 + d[None, :], k8)
    tl.store(SK + pid * L + m, sk)
    # V is the right operand of P @ V. Group its scales across key positions,
    # excluding masked context so its values cannot affect the block maxima.
    keep = tl.load(Mask + batch * (T + Width) + m, m < T + Width, 0)
    if SV is None:
        tl.store(V + (pid * L + m[:, None]) * 64 + d[None, :], tl.where(keep[:, None], v, 0.0))
    else:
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
):
    pid = tl.program_id(1)
    batch = pid // 20
    d = tl.arange(0, 64)
    m = tl.program_id(0) * M + tl.arange(0, M)
    q = tl.load(Q + (pid * T + m[:, None]) * 64 + d[None, :], m[:, None] < T, 0.0)
    sq = tl.load(SQ + pid * T + m, m < T, 0.0).to(tl.float32)
    top = tl.full((M,), -1.0e30, tl.float32)
    denom = tl.zeros((M,), tl.float32)
    acc = tl.zeros((M, 64), tl.float32)
    for start in range(0, L, N):
        n = start + tl.arange(0, N)
        k = tl.load(K + (pid * L + n[:, None]) * 64 + d[None, :])
        sk = tl.load(SK + pid * L + n).to(tl.float32)
        if SV is not None:
            v = tl.load(V + (pid * 64 + d[None, :]) * L + n[:, None])
            sv = tl.load(
                SV
                + (pid * (L // 32) + start // 32 + tl.arange(0, N // 32)[None, :]) * 64
                + d[:, None]
            )
        else:
            v = tl.load(V + (pid * L + n[:, None]) * 64 + d[None, :])
        if Aligned:
            keep = tl.load(Mask + batch * Length + n)
        else:
            keep = tl.load(Mask + batch * Length + n, n < Length, 0)
        score = (
            tl.dot(q, tl.trans(k), out_dtype=tl.int32).to(tl.float32) * sq[:, None] * sk[None, :]
        )
        score = tl.where(keep[None, :], score, -float("inf"))
        mx = tl.maximum(top, tl.max(score, 1))
        scale: tl.constexpr = 0.18033688011112042  # log2(e) / sqrt(64)
        ratio = tl.exp2((top - mx) * scale)
        p = tl.exp2(score * scale - (mx * scale)[:, None])
        denom = denom * ratio + tl.sum(p, 1)
        if SV is not None:
            sp = tl.full((M, N // 32), 119, tl.uint8)
            pf = (p * 256.0).to(tl.float8e4nv)
            acc = tl.dot_scaled(pf, sp, "e4m3", v, sv, "e4m3", acc * ratio[:, None])
        else:
            acc = tl.dot(p.to(tl.float16), v, acc * ratio[:, None])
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


def attention(x, attn, start, mask, kv, mx_weight=None, *, center=False, fp8=True, m=64, stages=3):
    b, t, _ = x.shape
    length = mask.size(1)
    padded = triton.cdiv(length, 64) * 64
    q = x.new_empty((b, 20, t, 64), dtype=torch.int8)
    k = x.new_empty((b, 20, padded, 64), dtype=torch.int8)
    sq = x.new_empty((b, 20, t))
    sk = x.new_empty((b, 20, padded))
    v = x.new_empty(k.shape, dtype=torch.float8_e4m3fn if fp8 else x.dtype)
    sv = x.new_empty((b, 20, padded // 32, 64), dtype=torch.uint8) if fp8 else None
    if center:
        q0, k0 = core.qk(x, attn, start)
        k0 = torch.cat((k0, *kv[::2]), 1)
        v0 = torch.cat((x[..., 2560:3840].view_as(q0), *kv[1::2]), 1)
        mean = x.new_empty((b, 1280))
        _mean[(b * 20, 8)](k0, mask, mean, length, triton.next_power_of_2(length))
        _convert[(padded // 32, b * 20)](
            q0, k0, v0, mask, mean, q, k, v, sq, sk, sv, t, length, padded
        )
    else:
        ck, cv = kv if len(kv) == 2 else (torch.cat(kv[::2], 1), torch.cat(kv[1::2], 1))
        _prepare[(padded // 32, b * 20)](
            x,
            ck.contiguous(),
            cv.contiguous(),
            mask,
            attn.q_norm.weight,
            attn.k_norm.weight,
            start.contiguous(),
            q,
            k,
            v,
            sq,
            sk,
            sv,
            t,
            padded,
            length - t,
            attn.q_norm.eps,
        )
    if mx_weight is None or _transformed(mx_weight):
        y, scales, smooth = x.new_empty((b, t, 1280)), None, None
    else:
        y, scales = _mx_buffers(x, 1280)
        smooth = _smoothing(mx_weight, 1280)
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
        num_warps=4,
        num_stages=stages,
    )
    if scales is None:
        return y
    return y, scales.view(torch.float8_e8m0fnu), torch.Size((b, t, 1280))
