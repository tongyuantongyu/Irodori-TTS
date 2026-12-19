"""Choose between Triton and optional CuTe DSL kernels for FP16 DiT operations."""

from functools import cache
from importlib.util import find_spec

import torch

from ..tuning import dispatch
from . import core


@cache
def _cute():
    if find_spec("cutlass") is None or find_spec("tvm_ffi") is None:
        return None
    from . import cute_fusions

    return cute_fusions


def _vectorizable(*tensors):
    return all(
        t.dtype == torch.float16 and t.is_contiguous() and t.data_ptr() % 16 == 0 for t in tensors
    )


def project(x, weight, glu=False, gate=None, half_accum=False):
    if glu and half_accum and gate is None and x.size(-1) == 7360 and _vectorizable(x):
        cute = _cute()
        if cute is not None:

            def run(threads):
                return cute.swiglu(x, threads) if threads else core.gated(x)

            x = dispatch(x, ("swiglu", x.numel() // 7360), (0, 64, 128), run)
            return core.half_linear(x, weight)
    return core.project(x, weight, glu, gate, half_accum)


def qk(x, attn, start, kv=None, *, frames=None):
    # The fused candidate stages V into the preallocated graph cache.
    if (
        kv is None
        or start.dtype != torch.long
        or not _vectorizable(x, *kv, attn.q_norm.weight, attn.k_norm.weight)
    ):
        return core.qk(x, attn, start, kv, frames=frames)
    cute = _cute()
    if cute is None:
        return core.qk(x, attn, start, kv, frames=frames)

    def run(threads):
        return (
            cute.qk(x, attn, start, kv, threads, frames=frames)
            if threads
            else core.qk(x, attn, start, kv, frames=frames)
        )

    return dispatch(x, ("qk", x.numel() // 5120), (0, 64, 128), run)


def norm(x, w, eps, *, mod=False, residual=None, gate=None):
    if (
        not mod
        or residual is None
        or gate is None
        or x.size(-1) != 1280
        or not _vectorizable(x, residual, gate, w)
    ):
        return core.norm(x, w, eps, mod=mod, residual=residual, gate=gate)
    cute = _cute()
    options = (0, 2, 8)
    if cute is not None:
        options += (64, 128, 160, 320)

    def run(threads, target=residual):
        if threads >= 32:
            return cute.norm(x, target, gate, w, threads, eps)
        return core.norm(x, w, eps, mod=True, residual=target, gate=gate, warps=threads)

    # Each timed launch updates the residual. Only the winning launch
    # may update the tensor used by the next transformer block.
    scratch = None

    def trial(threads):
        nonlocal scratch
        if scratch is None:
            scratch = residual.clone()
        return run(threads, scratch)

    return dispatch(x, ("mod_norm", x.numel() // 1280), options, run, trial=trial)


def attention(q, k, v, mask, combined):
    b, t, heads, dim = q.shape
    length = k.size(1)
    alternative = None
    if (
        (heads, dim) == (20, 64)
        and combined.shape == (b, t, 5120)
        and length > 0
        and length % 32 == 0
        and mask.dtype == torch.bool
        and mask.shape == (b, length)
        and mask.data_ptr() % 16 == 0
        and _vectorizable(q, k, v, combined)
        and torch.cuda.get_device_capability(q.device)[0] == 12
        and _cute() is not None
    ):
        from .sm12x import cute_attention

        def alternative(y):
            return cute_attention.attention(q, k, v, mask, combined, y=y)

    return core.gated_attention(q, k, v, mask, combined[..., 3840:], alternative=alternative)


def snake(x, alpha, bias=None, skip=None):
    h = x.transpose(1, 2)
    if (
        skip is not None
        or h.size(-1) != 768
        or not _vectorizable(h, alpha)
        or (bias is not None and not _vectorizable(bias))
        or h.numel() >= 2**31
    ):
        return core.snake(x, alpha, bias, skip)
    cute = _cute()
    if cute is None:
        return core.snake(x, alpha, bias)

    def run(threads):
        if threads:
            return cute.snake(h, alpha, bias, threads=threads).transpose(1, 2)
        return core.snake(x, alpha, bias)

    return dispatch(x, ("snake", h.numel() // 768, 768, bias is not None), (0, 64, 128), run)
