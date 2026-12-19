"""Vectorized CuTe DSL candidates for v5 Small and DACVAE."""

from functools import cache

import cutlass as c
import cutlass.cute as cute
import torch

from irodori_tts.opt_inference.kernels.cute_fusions import read, sigmoid, write


def build(op, width, threads):
    cols = width // 8

    @cute.kernel
    def kernel(x: cute.Tensor, arg: cute.Tensor, aux: cute.Tensor, y: cute.Tensor, count: c.Int32):
        tid, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        i = bid * threads + tid
        col = i % cols
        row = i // cols
        if i < count:
            if c.const_expr(op == "gate"):
                a = read(arg, row * (4 * cols) + 3 * cols + col).to(c.Float32)
                z = sigmoid(a).to(c.Float16) * read(x, i)
            else:
                z = (read(x, i) + read(arg, col)) + read(aux, i)
            write(y, i, z)

    @cute.jit
    def launch(
        x: cute.Tensor, arg: cute.Tensor, aux: cute.Tensor, y: cute.Tensor, count: c.Int32, stream
    ):
        kernel(x, arg, aux, y, count).launch(
            grid=[cute.ceil_div(count, threads), 1, 1], block=[threads, 1, 1], stream=stream
        )

    return launch


@cache
def compile_op(device, op, width, threads):
    def fake():
        return cute.runtime.make_fake_compact_tensor(c.Float16, (cute.sym_int(),), assumed_align=16)

    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    with torch.cuda.device(device):
        return cute.compile(
            build(op, width, threads),
            fake(),
            fake(),
            fake(),
            fake(),
            c.Int32(0),
            stream,
            options="--enable-tvm-ffi",
        )


def apply(op, x, width, arg=None, aux=None, threads=128):
    assert op in ("gate", "skip")
    assert arg is not None
    assert op != "skip" or aux is not None
    assert x.is_contiguous() and x.dtype == torch.float16 and width % 8 == 0
    y = x.new_empty((x.numel() // width, width))
    vectors = y.numel() // 8
    f = compile_op(x.device, op, width, threads)
    f(
        x.view(-1),
        (arg if arg is not None else x).view(-1),
        (aux if aux is not None else x).view(-1),
        y.view(-1),
        vectors,
    )
    return y
