"""Fused SwiGLU, channel smoothing and MXFP8 packing for v5 Small."""

from functools import cache

import cutlass as c
import cutlass.cute as cute
import torch

from ..cute_fusions import fake, read, reciprocal, sigmoid, write


def build_pack(threads):
    @cute.kernel
    def kernel(x: cute.Tensor, smooth: cute.Tensor, y: cute.Tensor, s: cute.Tensor, rows: c.Int32):
        tid, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        i = bid * threads + tid
        # Four adjacent lanes own a 32-channel group. Each half of the
        # projection has 460 vectors, so groups never cross a row boundary.
        row = i // 460
        col = i % 460
        if row < rows:
            a = read(x, row * 920 + col).to(c.Float32)
            b = read(x, row * 920 + col + 460).to(c.Float32)
            h = a * sigmoid(a) * b * reciprocal(read(smooth, col).to(c.Float32))
            peak = cute.math.abs(h).reduce(cute.ReductionOp.MAX, c.Float32(4.48e-18), 0)
            peak = cute.arch.warp_reduction_max(peak, threads_in_group=4)
            # For positive normal peaks, ceil(log2(peak / 448)) changes
            # exponent just above 1.75 * 2**e. Add a carry for that range.
            sf = ((peak.bitcast(c.Int32) + 0x1FFFFF) >> 23) - 8
            inv = ((254 - sf) << 23).bitcast(c.Float32)
            write(y, i, h * inv)
            if tid % 4 == 0:
                g = col // 4
                tile = (row // 128) * 29 + g // 4
                slot = tile * 512 + row % 32 * 16 + row % 128 // 32 * 4 + g % 4
                s[slot] = c.Uint8(sf)
                # TMA fills the final 32 channels with zero. Give them a finite scale.
                if g == 114:
                    s[slot + 1] = c.Uint8(127)

    @cute.jit
    def launch(
        x: cute.Tensor, smooth: cute.Tensor, y: cute.Tensor, s: cute.Tensor, rows: c.Int32, stream
    ):
        kernel(x, smooth, y, s, rows).launch(
            grid=[cute.ceil_div(rows * 460, threads), 1, 1], block=[threads, 1, 1], stream=stream
        )

    return launch


@cache
def compile_pack(device, threads):
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    with torch.cuda.device(device):
        return cute.compile(
            build_pack(threads),
            fake(c.Float16),
            fake(c.Float16),
            fake(c.Float8E4M3FN),
            fake(c.Uint8),
            c.Int32(0),
            stream,
            options="--enable-tvm-ffi",
        )


def pack(x, smooth, threads):
    from .mxfp8 import _mx_buffers

    assert x.shape[-1] == 7360 and smooth.shape == (3680,)
    y, s = _mx_buffers(x, 3680)
    compile_pack(x.device, threads)(x.view(-1), smooth, y.view(-1), s, x.numel() // 7360)
    return y, s.view(torch.float8_e8m0fnu)
