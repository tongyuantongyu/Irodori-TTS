"""Vectorized FP16 DiT and DACVAE kernels for v5 Small using the current CUDA stream."""

from functools import cache

import cutlass as c
import cutlass.cute as cute
import torch
from cutlass.memory import SmemAllocator


@cute.jit
def read(x, index):
    reg = cute.make_rmem_tensor((8,), c.Float16)
    cute.autovec_copy(cute.local_tile(x, (8,), (index,)), reg)
    return reg.load()


@cute.jit
def write(y, index, value):
    reg = cute.make_rmem_tensor((8,), y.element_type)
    reg.store(value.to(y.element_type))
    cute.autovec_copy(reg, cute.local_tile(y, (8,), (index,)))


@cute.jit
def reciprocal(v):
    tmp = cute.make_rmem_tensor((8,), c.Float32)
    tmp.store(v)
    for j in c.range_constexpr(8):
        tmp[j] = cute.arch.rcp_approx(tmp[j])
    return tmp.load()


@cute.jit
def sigmoid(a):
    return reciprocal(1.0 + cute.math.exp2(-1.4426950408889634 * a, fastmath=True))


def fake(dtype=c.Float16, align=16):
    return cute.runtime.make_fake_compact_tensor(dtype, (cute.sym_int(),), assumed_align=align)


def build_swiglu(threads):
    @cute.kernel
    def kernel(x: cute.Tensor, y: cute.Tensor, count: c.Int32):
        tid, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        i = bid * threads + tid
        if i < count:
            # Each half of a row contains 460 vectors of eight FP16 values.
            left = i + (i // 460) * 460
            a = read(x, left).to(c.Float32)
            b = read(x, left + 460)
            z = (a / (1.0 + cute.math.exp(-a, fastmath=False))).to(c.Float16) * b
            write(y, i, z)

    @cute.jit
    def launch(x: cute.Tensor, y: cute.Tensor, count: c.Int32, stream):
        kernel(x, y, count).launch(
            grid=[cute.ceil_div(count, threads), 1, 1], block=[threads, 1, 1], stream=stream
        )

    return launch


@cache
def compile_swiglu(device, threads):
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    with torch.cuda.device(device):
        return cute.compile(
            build_swiglu(threads), fake(), fake(), c.Int32(0), stream, options="--enable-tvm-ffi"
        )


def swiglu(x, threads):
    y = x.new_empty((*x.shape[:-1], 3680))
    compile_swiglu(x.device, threads)(x.view(-1), y.view(-1), y.numel() // 8)
    return y


def build_qk(threads, bucketed):
    @cute.kernel
    def kernel(
        x: cute.Tensor,
        k: cute.Tensor,
        v: cute.Tensor,
        q: cute.Tensor,
        wq: cute.Tensor,
        wk: cute.Tensor,
        start: cute.Tensor,
        frames: cute.Tensor,
        b: c.Int32,
        t: c.Int32,
        length: c.Int32,
        eps: c.Float32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        idx = bid * threads + tid
        row = idx // 160
        col = idx % 160
        if row < b * t:
            batch = row // t
            dst = (batch * length + row % t) * 160 + col
            pos = c.Float32(c.Int32(start[batch]) + row % t)
            src = row * 640 + col
            a = read(x, src).to(c.Float32)
            h = read(x, src + 160).to(c.Float32)
            limit = t
            if c.const_expr(bucketed):
                limit = c.Int32(frames[0])
            if row % t < limit:
                write(v, dst, read(x, src + 320))
            u = (a * a).reduce(cute.ReductionOp.ADD, c.Float32(0.0), 0)
            z = (h * h).reduce(cute.ReductionOp.ADD, c.Float32(0.0), 0)
            ai = cute.math.rsqrt(
                cute.arch.warp_reduction_sum(u, threads_in_group=8) / 64.0 + eps, fastmath=True
            )
            hi = cute.math.rsqrt(
                cute.arch.warp_reduction_sum(z, threads_in_group=8) / 64.0 + eps, fastmath=True
            )
            aa = cute.make_rmem_tensor((8,), c.Float32)
            hh = cute.make_rmem_tensor((8,), c.Float32)
            aa.store(a * ai * read(wq, col).to(c.Float32))
            hh.store(h * hi * read(wk, col).to(c.Float32))
            # Only the first ten of the twenty heads use RoPE.
            if col < 80:
                for j in c.range_constexpr(4):
                    angle = pos * cute.math.exp2(
                        -0.41524101186 * c.Float32(col % 8 * 4 + j), fastmath=True
                    )
                    cs = cute.math.cos(angle, fastmath=False)
                    sn = cute.math.sin(angle, fastmath=False)
                    ar = aa[j * 2]
                    av = aa[j * 2 + 1]
                    hr = hh[j * 2]
                    hv = hh[j * 2 + 1]
                    aa[j * 2] = ar * cs - av * sn
                    aa[j * 2 + 1] = ar * sn + av * cs
                    hh[j * 2] = hr * cs - hv * sn
                    hh[j * 2 + 1] = hr * sn + hv * cs
            write(q, idx, aa.load())
            if row % t < limit:
                write(k, dst, hh.load())

    @cute.jit
    def launch(
        x: cute.Tensor,
        k: cute.Tensor,
        v: cute.Tensor,
        q: cute.Tensor,
        wq: cute.Tensor,
        wk: cute.Tensor,
        start: cute.Tensor,
        frames: cute.Tensor,
        b: c.Int32,
        t: c.Int32,
        length: c.Int32,
        eps: c.Float32,
        stream,
    ):
        kernel(x, k, v, q, wq, wk, start, frames, b, t, length, eps).launch(
            grid=[cute.ceil_div(b * t * 160, threads), 1, 1], block=[threads, 1, 1], stream=stream
        )

    return launch


@cache
def compile_qk(device, threads, bucketed):
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    with torch.cuda.device(device):
        return cute.compile(
            build_qk(threads, bucketed),
            *[fake() for _ in range(6)],
            fake(c.Int64, 8),
            fake(c.Int64, 8),
            c.Int32(0),
            c.Int32(0),
            c.Int32(0),
            c.Float32(0.0),
            stream,
            options="--enable-tvm-ffi",
        )


def qk(x, attn, start, kv, threads=128, *, frames=None):
    b, t, _ = x.shape
    k, v = kv
    q = x.new_empty(b, t, 20, 64)
    compile_qk(x.device, threads, frames is not None)(
        x.view(-1),
        k.view(-1),
        v.view(-1),
        q.view(-1),
        attn.q_norm.weight.view(-1),
        attn.k_norm.weight.view(-1),
        start.contiguous().view(-1),
        (start if frames is None else frames).contiguous().view(-1),
        b,
        t,
        k.size(1),
        attn.q_norm.eps,
    )
    return q, k


def build_norm(threads):
    # One row holds 160 aligned vectors. Five warps expose more parallelism
    # for short inputs, while one warp needs no shared reduction.
    lanes = 160 if threads in (160, 320) else 32
    vectors = 160 // lanes
    assert threads % lanes == 0

    @cute.kernel
    def kernel(
        x: cute.Tensor,
        r: cute.Tensor,
        gate: cute.Tensor,
        w: cute.Tensor,
        y: cute.Tensor,
        rows: c.Int32,
        eps: c.Float32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        row = bid * (threads // lanes) + tid // lanes
        lane = tid % lanes
        values = cute.make_rmem_tensor((8, vectors), c.Float32)
        total = c.Float32(0.0)
        if row < rows:
            for j in c.range_constexpr(vectors):
                col = lane + lanes * j
                i = row * 160 + col
                a = read(x, i).to(c.Float32) * read(gate, col).to(c.Float32) + read(r, i).to(
                    c.Float32
                )
                short = a.to(c.Float16)
                write(r, i, short)
                h = short.to(c.Float32)
                values[None, j].store(h)
                total += (h * h).reduce(cute.ReductionOp.ADD, c.Float32(0.0), 0)
        total = cute.arch.warp_reduction_sum(total)
        if c.const_expr(lanes > 32):
            partial = SmemAllocator().allocate_tensor(
                c.Float32, cute.make_layout((threads // 32,)), byte_alignment=16
            )
            if tid % 32 == 0:
                partial[tid // 32] = total
            cute.arch.sync_threads()
            total = c.Float32(0.0)
            for j in c.range_constexpr(5):
                total += partial[tid // 160 * 5 + j]
        if row < rows:
            inv = cute.math.rsqrt(total / 1280.0 + eps, fastmath=True)
            for j in c.range_constexpr(vectors):
                col = lane + lanes * j
                h = values[None, j].load()
                scale = read(w, col + 160).to(c.Float32)
                shift = read(w, col).to(c.Float32)
                write(y, row * 160 + col, h * inv * scale + shift)

    @cute.jit
    def launch(
        x: cute.Tensor,
        r: cute.Tensor,
        gate: cute.Tensor,
        w: cute.Tensor,
        y: cute.Tensor,
        rows: c.Int32,
        eps: c.Float32,
        stream,
    ):
        kernel(x, r, gate, w, y, rows, eps).launch(
            grid=[cute.ceil_div(rows, threads // lanes), 1, 1], block=[threads, 1, 1], stream=stream
        )

    return launch


@cache
def compile_norm(device, threads):
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    with torch.cuda.device(device):
        return cute.compile(
            build_norm(threads),
            *[fake() for _ in range(5)],
            c.Int32(0),
            c.Float32(0.0),
            stream,
            options="--enable-tvm-ffi",
        )


def norm(x, res, gate, w, threads, eps):
    assert x.is_contiguous() and x.shape[-1] == 1280
    y = torch.empty_like(x)
    compile_norm(x.device, threads)(
        x.view(-1), res.view(-1), gate.view(-1), w.view(-1), y.view(-1), x.numel() // 1280, eps
    )
    return y


def build_snake(width, threads, biased):
    cols = width // 8

    @cute.kernel
    def kernel(
        x: cute.Tensor, alpha: cute.Tensor, bias: cute.Tensor, y: cute.Tensor, count: c.Int32
    ):
        tid, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        i = bid * threads + tid
        if i < count:
            col = i % cols
            h = read(x, i)
            if c.const_expr(biased):
                h = h + read(bias, col)
            a = read(alpha, col).to(c.Float32)
            z = h.to(c.Float32)
            wave = cute.math.sin(z * a, fastmath=False)
            write(y, i, z + wave * wave * reciprocal(a + 1.0e-9))

    @cute.jit
    def launch(
        x: cute.Tensor,
        alpha: cute.Tensor,
        bias: cute.Tensor,
        y: cute.Tensor,
        count: c.Int32,
        stream,
    ):
        kernel(x, alpha, bias, y, count).launch(
            grid=[cute.ceil_div(count, threads), 1, 1], block=[threads, 1, 1], stream=stream
        )

    return launch


@cache
def compile_snake(device, width, threads, biased):
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    with torch.cuda.device(device):
        return cute.compile(
            build_snake(width, threads, biased),
            fake(),
            fake(),
            fake(),
            fake(),
            c.Int32(0),
            stream,
            options="--enable-tvm-ffi",
        )


def snake(x, alpha, bias=None, *, threads=64):
    y = torch.empty_like(x)
    compile_snake(x.device, x.size(-1), threads, bias is not None)(
        x.view(-1),
        alpha.view(-1),
        (alpha if bias is None else bias).view(-1),
        y.view(-1),
        x.numel() // 8,
    )
    return y
