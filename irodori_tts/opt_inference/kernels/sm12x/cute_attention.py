"""SM12x warp-level FP16 attention with a per-key mask and fused output gate."""

from functools import cache

import cutlass as c
import cutlass.cute as cute
import torch
from cutlass.memory import SmemAllocator


def build(warps, n):
    @cute.jit
    def prefetch(k, v, sk, sv, tid, batch, head, length, start):
        op = cute.make_copy_atom(cute.nvgpu.cpasync.CopyG2SOp(), c.Float16, num_bits_per_copy=128)
        for j in c.range_constexpr(n * 8 // (warps * 32)):
            vec = tid + j * warps * 32
            row = vec // 8
            col = (vec % 8) ^ (row % 8)
            src = (batch * length + start + row) * 160 + head * 8 + vec % 8
            dst = (row * 8 + col) * 8
            cute.copy(
                op,
                cute.local_tile(k, (8,), (src,)),
                cute.make_tensor((sk.iterator + dst).align(16), cute.make_layout((8,))),
            )
            cute.copy(
                op,
                cute.local_tile(v, (8,), (src,)),
                cute.make_tensor((sv.iterator + dst).align(16), cute.make_layout((8,))),
            )
        cute.arch.cp_async_commit_group()

    @cute.kernel
    def kernel(
        q: cute.Tensor,
        k: cute.Tensor,
        v: cute.Tensor,
        mask: cute.Tensor,
        gate: cute.Tensor,
        y: cute.Tensor,
        t: c.Int32,
        length: c.Int32,
        mma: cute.TiledMma,
    ):
        tid, _, _ = cute.arch.thread_idx()
        bid, pid, _ = cute.arch.block_idx()
        batch = pid // 20
        head = pid % 20
        lane = tid % 32
        warp = tid // 32
        group = lane // 4
        pair = (lane % 4) * 2
        base = (bid * warps + warp) * 16
        if bid * warps * 16 < t:
            thr = mma.get_slice(lane)
            qa = thr.make_fragment_A(thr.partition_shape_A((16, 64)))
            kb = thr.make_fragment_B(thr.partition_shape_B((n, 64)))
            vb = thr.make_fragment_B(thr.partition_shape_B((64, n)))
            scores = thr.make_fragment_C(thr.partition_shape_C((16, n)))
            probs = thr.make_fragment_A(thr.partition_shape_A((16, n)))
            pv = thr.make_fragment_C(thr.partition_shape_C((16, 64)))
            acc = cute.make_rmem_tensor_like(pv, c.Float32)
            acc.fill(0.0)
            mx = cute.make_rmem_tensor((2,), c.Float32)
            mx.fill(-1.0e30)
            denom = cute.make_rmem_tensor((2,), c.Float32)
            denom.fill(0.0)
            shared = SmemAllocator()
            # Reuse one swizzled tile per warp for Q and the output. Global
            # accesses span eight halves, MMA fragments own adjacent pairs.
            scratch = shared.allocate_tensor(
                c.Float16, cute.make_layout((warps * 1024,)), byte_alignment=128
            )
            layout = cute.make_layout((n, 64), stride=(64, 1))
            swizzle = cute.make_swizzle(3, 3, 3)
            sk = shared.allocate_tensor(
                c.Float16, cute.make_layout((2 * n, 64), stride=(64, 1)), byte_alignment=128
            )
            sv = shared.allocate_tensor(
                c.Float16, cute.make_layout((2 * n, 64), stride=(64, 1)), byte_alignment=128
            )
            ks = cute.make_tensor(sk.iterator, cute.make_composed_layout(swizzle, 0, layout))
            vs = cute.make_tensor(
                sv.iterator,
                cute.make_composed_layout(swizzle, 0, cute.make_layout((64, n), stride=(1, 64))),
            )
            kcopy = cute.make_tiled_copy_B(
                cute.make_copy_atom(cute.nvgpu.warp.LdMatrix8x8x16bOp(False, 2), c.Float16), mma
            )
            vcopy = cute.make_tiled_copy_B(
                cute.make_copy_atom(cute.nvgpu.warp.LdMatrix8x8x16bOp(True, 2), c.Float16), mma
            )
            kt = kcopy.get_slice(lane)
            vt = vcopy.get_slice(lane)
            kregs = kt.retile(kb)
            vregs = vt.retile(vb)
            # Overlap the first K/V copy with Q staging.
            prefetch(k, v, sk, sv, tid, batch, head, length, 0)
            for j in c.range_constexpr(4):
                r = j * 4 + lane // 8
                row = base + r
                frag = cute.make_rmem_tensor((8,), c.Float16)
                frag.fill(0.0)
                if row < t:
                    i = (batch * t + row) * 160 + head * 8 + lane % 8
                    cute.autovec_copy(cute.local_tile(q, (8,), (i,)), frag)
                dst = warp * 128 + r * 8 + ((lane % 8) ^ (r % 8))
                cute.autovec_copy(frag, cute.local_tile(scratch, (8,), (dst,)))
            cute.arch.sync_warp()
            for r in c.range_constexpr(2):
                for j in c.range_constexpr(8):
                    idx = (warp * 128 + (group + r * 8) * 8 + (j ^ group)) * 4 + lane % 4
                    vec = cute.make_rmem_tensor((2,), c.Float16)
                    cute.autovec_copy(cute.local_tile(scratch, (2,), (idx,)), vec)
                    for i in c.range_constexpr(2):
                        qa[i + r * 2 + (j % 2) * 4, 0, j // 2] = vec[i]
            for block in range(length // n):
                start = block * n
                # The barrier publishes this tile and releases the other buffer
                # for prefetch. Leave V in shared memory until the PV product.
                offset = (block % 2) * n * 64
                dk = cute.make_tensor((sk.iterator + offset).align(128), ks.layout)
                dv = cute.make_tensor((sv.iterator + offset).align(128), vs.layout)
                cute.arch.cp_async_wait_group(0)
                cute.arch.sync_threads()
                if start + n < length:
                    next_k = cute.make_tensor((sk.iterator + (n * 64 - offset)).align(128), layout)
                    next_v = cute.make_tensor((sv.iterator + (n * 64 - offset)).align(128), layout)
                    prefetch(k, v, next_k, next_v, tid, batch, head, length, start + n)
                cute.copy(kcopy, kt.partition_S(dk), kregs)
                scores.fill(0.0)
                cute.gemm(mma, scores, qa, kb, scores)
                masks = cute.make_rmem_tensor((n // 4,), c.Uint8)
                for j in c.range_constexpr(n // 8):
                    pairmask = cute.make_rmem_tensor((2,), c.Uint8)
                    cute.autovec_copy(
                        cute.local_tile(
                            mask, (2,), ((batch * length + start + j * 8 + pair) // 2,)
                        ),
                        pairmask,
                    )
                    for i in c.range_constexpr(2):
                        masks[j * 2 + i] = pairmask[i]
                for r in c.range_constexpr(2):
                    values = cute.make_rmem_tensor((n // 4,), c.Float32)
                    for j in c.range_constexpr(n // 8):
                        for i in c.range_constexpr(2):
                            score = c.Float32(scores[i + 2 * r, 0, j])
                            score = score if masks[j * 2 + i] != 0 else -float("inf")
                            values[j * 2 + i] = score
                    best = values.load().reduce(cute.ReductionOp.MAX, mx[r], 0)
                    best = cute.arch.warp_reduction_max(best, threads_in_group=4)
                    rescale = cute.math.exp2((mx[r] - best) * 0.18033688011112042, fastmath=True)
                    mx[r] = best
                    sums = cute.make_rmem_tensor((n // 4,), c.Float32)
                    for j in c.range_constexpr(n // 8):
                        for i in c.range_constexpr(2):
                            p = cute.math.exp2(
                                values[j * 2 + i] * 0.18033688011112042
                                - best * 0.18033688011112042,
                                fastmath=True,
                            )
                            probs[i + r * 2 + (j % 2) * 4, 0, j // 2] = c.Float16(p)
                            sums[j * 2 + i] = p
                    partial = sums.load().reduce(cute.ReductionOp.ADD, c.Float32(0.0), 0)
                    denom[r] = denom[r] * rescale + partial
                    for j in c.range_constexpr(8):
                        for i in c.range_constexpr(2):
                            acc[i + 2 * r, 0, j] *= rescale
                cute.copy(vcopy, vt.partition_S(dv), vregs)
                pv.fill(0.0)
                cute.gemm(mma, pv, probs, vb, pv)
                acc.store(acc.load() + pv.load().to(c.Float32))
            for r in c.range_constexpr(2):
                total = cute.arch.warp_reduction_sum(denom[r], threads_in_group=4)
                inv = cute.arch.rcp_approx(cute.arch.fmax(total, 1.0))
                for j in c.range_constexpr(8):
                    idx = (warp * 128 + (group + r * 8) * 8 + (j ^ group)) * 4 + lane % 4
                    vec = cute.make_rmem_tensor((2,), c.Float16)
                    for i in c.range_constexpr(2):
                        vec[i] = c.Float16(acc[i + 2 * r, 0, j] * inv)
                    cute.autovec_copy(vec, cute.local_tile(scratch, (2,), (idx,)))
            cute.arch.sync_warp()
            for j in c.range_constexpr(4):
                r = j * 4 + lane // 8
                row = base + r
                if row < t:
                    dst = (batch * t + row) * 160 + head * 8 + lane % 8
                    src = (batch * t + row) * 640 + 480 + head * 8 + lane % 8
                    off = warp * 128 + r * 8 + ((lane % 8) ^ (r % 8))
                    vec_out = cute.make_rmem_tensor((8,), c.Float16)
                    gate_vec = cute.make_rmem_tensor((8,), c.Float16)
                    cute.autovec_copy(cute.local_tile(scratch, (8,), (off,)), vec_out)
                    cute.autovec_copy(cute.local_tile(gate, (8,), (src,)), gate_vec)
                    for i in c.range_constexpr(8):
                        g = c.Float32(gate_vec[i])
                        vec_out[i] = vec_out[i] * c.Float16(
                            cute.arch.rcp_approx(1.0 + cute.math.exp(-g, fastmath=True))
                        )
                    cute.autovec_copy(vec_out, cute.local_tile(y, (8,), (dst,)))

    @cute.jit
    def launch(
        q: cute.Tensor,
        k: cute.Tensor,
        v: cute.Tensor,
        mask: cute.Tensor,
        gate: cute.Tensor,
        y: cute.Tensor,
        b: c.Int32,
        t: c.Int32,
        length: c.Int32,
        stream,
    ):
        op = cute.nvgpu.warp.MmaF16BF16Op(c.Float16, c.Float16, (16, 8, 16))
        mma = cute.make_tiled_mma(op)
        kernel(q, k, v, mask, gate, y, t, length, mma).launch(
            grid=[cute.ceil_div(t, 16 * warps), b * 20, 1], block=[warps * 32, 1, 1], stream=stream
        )

    return launch


@cache
def compiled(device, warps, n):
    def fake(dtype=c.Float16):
        return cute.runtime.make_fake_compact_tensor(dtype, (cute.sym_int(),), assumed_align=16)

    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    with torch.cuda.device(device):
        return cute.compile(
            build(warps, n),
            fake(),
            fake(),
            fake(),
            fake(c.Uint8),
            fake(),
            fake(),
            c.Int32(0),
            c.Int32(0),
            c.Int32(0),
            stream,
            options="--enable-tvm-ffi",
        )


def attention(q, k, v, mask, x, warps=4, n=32, *, y=None):
    b, t, heads, d = q.shape
    length = k.size(1)
    assert warps in (1, 2, 4) and n in (16, 32) and length > 0
    assert (heads, d) == (20, 64) and length % n == 0 and x.shape == (b, t, 5120)
    if y is None:
        y = x.new_empty(b, t, 1280)
    compiled(x.device, warps, n)(
        q.view(-1),
        k.view(-1),
        v.view(-1),
        mask.view(torch.uint8).view(-1),
        x.view(-1),
        y.view(-1),
        b,
        t,
        length,
    )
    return y
