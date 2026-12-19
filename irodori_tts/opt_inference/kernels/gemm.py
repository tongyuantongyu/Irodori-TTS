"""FP16 cuBLASLt projections selected from GPU profiles on Windows."""

import ctypes as ct
import weakref
from contextlib import ExitStack
from functools import cache, lru_cache

import torch

from ..profile import lookup

# CUDA 13 cublasLt.h. Algorithm numbers and custom options are library-specific.
_HALF = 2
_COMPUTE_16F = 64
_ALGO_TILE, _ALGO_CUSTOM, _ALGO_STAGES = 1, 5, 6
_TRANS_A = 3
_P = ct.c_void_p
_ONE = ct.c_uint16(0x3C00)
_ZERO = ct.c_uint16(0)


class _Result(ct.Structure):
    _fields_ = [
        ("algorithm", ct.c_uint64 * 8),
        ("workspace", ct.c_size_t),
        ("state", ct.c_int),
        ("waves", ct.c_float),
        ("reserved", ct.c_int * 4),
    ]


@cache
def _library():
    if not torch.version.cuda or torch.version.cuda.split(".")[0] != "13":
        return None
    try:
        dll = ct.WinDLL("cublasLt64_13.dll")
        dll.cublasLtGetVersion.restype = ct.c_size_t
        dll.cublasLtMatmul.argtypes = [_P] * 14 + [ct.c_size_t, _P]
        return dll
    except (OSError, AttributeError):
        return None


def _create(stack, dll, kind, *args):
    ptr = _P()
    if getattr(dll, "cublasLt" + kind + "Create")(ct.byref(ptr), *args):
        raise RuntimeError(f"cuBLASLt failed to create {kind or 'handle'}")
    stack.callback(getattr(dll, "cublasLt" + kind + "Destroy"), _P(ptr.value))
    return ptr


@cache
def _handle(device):
    dll = _library()
    if dll is None:
        return None
    with ExitStack() as stack:
        handle = _create(stack, dll, "")
        weakref.finalize(handle, stack.pop_all().close)
        return handle


@lru_cache(64)
def _plan(device, m, n, k):
    dll = _library()
    if dll is None:
        return None
    config = lookup(device, ("cublaslt", m, n, k, dll.cublasLtGetVersion()))
    if config is None:
        return None
    handle = _handle(device)
    if handle is None:
        return None
    algorithm, tile, custom, stages = config
    with ExitStack() as stack:

        def layout(rows, cols):
            return _create(
                stack,
                dll,
                "MatrixLayout",
                _HALF,
                ct.c_uint64(rows),
                ct.c_uint64(cols),
                ct.c_int64(rows),
            )

        desc = _create(stack, dll, "MatmulDesc", _COMPUTE_16F, _HALF)
        if dll.cublasLtMatmulDescSetAttribute(desc, _TRANS_A, ct.byref(ct.c_int(1)), 4):
            return None
        a, b, d = layout(k, n), layout(k, m), layout(n, m)
        algo = (ct.c_uint64 * 8)()
        if dll.cublasLtMatmulAlgoInit(handle, _COMPUTE_16F, *([_HALF] * 5), algorithm, algo):
            return None
        for key, value in ((_ALGO_TILE, tile), (_ALGO_CUSTOM, custom), (_ALGO_STAGES, stages)):
            if dll.cublasLtMatmulAlgoConfigSetAttribute(algo, key, ct.byref(ct.c_int(value)), 4):
                return None
        result = _Result()
        status = dll.cublasLtMatmulAlgoCheck(handle, desc, a, b, d, d, algo, ct.byref(result))
        if status or result.state or result.workspace:
            return None

        def launch(x, weight, y):
            return dll.cublasLtMatmul(
                handle,
                desc,
                ct.byref(_ONE),
                weight,
                a,
                x,
                b,
                ct.byref(_ZERO),
                y,
                d,
                y,
                d,
                algo,
                None,
                0,
                torch.cuda.current_stream().cuda_stream,
            )

        weakref.finalize(launch, stack.pop_all().close)
        return launch


def try_matmul(x, weight, y):
    """Dispatch contiguous FP16 tensors on the current CUDA device."""
    n, k = weight.shape
    if (
        not x.is_cuda
        or x.device.index != torch.cuda.current_device()
        or x.size(-1) != k
        or y.shape != (*x.shape[:-1], n)
        or any(
            t.device != x.device or t.dtype != torch.float16 or not t.is_contiguous()
            for t in (x, weight, y)
        )
    ):
        return False
    launch = _plan(x.device, x.numel() // k, n, k)
    if launch is None:
        return False
    ptrs = x.data_ptr(), weight.data_ptr(), y.data_ptr()
    if any(p % 256 for p in ptrs):
        return False
    status = launch(*ptrs)
    if status == 15:  # CUBLAS_STATUS_NOT_SUPPORTED
        return False
    if status:
        raise RuntimeError(f"cuBLASLt FP16 projection failed with status {status}")
    return True
