"""Replay captured attention calls with their original key masks."""

import argparse
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import torch

from irodori_tts.opt_inference.kernels import core, cute_fusions
from irodori_tts.opt_inference.kernels.sm12x import cute_attention, mx_attention

from . import mx_qcenter, sage
from .bench_fusions import replay


def inputs(path):
    data = torch.load(path, map_location="cuda", weights_only=True)
    attn = SimpleNamespace(
        q_norm=SimpleNamespace(weight=data["wq"], eps=data["eps"]),
        k_norm=SimpleNamespace(weight=data["wk"]),
    )
    x = data["x"]
    t = x.shape[1]
    length = (data["mask"].size(1) + 31) // 32 * 32
    pad = length - data["mask"].size(1)
    mask = torch.nn.functional.pad(data["mask"], (0, pad))
    kv = tuple(torch.nn.functional.pad(data[key], (0, 0, 0, 0, 0, pad)) for key in ("k", "v"))
    assert kv[0].size(1) == length - t
    return x, attn, data["start"], mask, kv


def fp16(x, attn, start, mask, kv):
    q, k = core.qk(x, attn, start, kv)
    return core.gated_attention(q, k, kv[1], mask, x[..., 3840:])


def variants(data):
    x, attn, start, mask, kv = data
    buffers = tuple(torch.nn.functional.pad(v, (0, 0, 0, 0, x.shape[1], 0)) for v in kv)
    ops = {
        "fp16": partial(fp16, x, attn, start, mask, buffers),
        "mx": partial(mx_attention.attention, *data, qk_precision="mxfp8"),
        "qcenter": partial(mx_qcenter.attention, *data),
    }
    for centered in (False, True):
        for low in (True, False):
            name = ("i8mx" if low else "i8half") + ("_center" if centered else "")
            if low and not centered:
                ops[name] = partial(mx_attention.attention, *data, qk_precision="int8")
            else:
                ops[name] = partial(sage.attention, *data, fp8=low, center=centered)
    return ops


def compare_cute(data, *, timing=True):
    x, attn, start, mask, kv = data
    buffers = tuple(torch.nn.functional.pad(v, (0, 0, 0, 0, x.shape[1], 0)) for v in kv)
    q, k = core.qk(x, attn, start, buffers)
    ref = core.gated_attention(q, k, buffers[1], mask, x[..., 3840:])
    out = cute_attention.attention(q, k, buffers[1], mask, x)
    error = (ref - out).float().norm() / ref.float().norm()
    assert error < 0.005, error
    assert torch.equal(out, cute_attention.attention(q, k, buffers[1], mask, x))
    if not timing:
        return error
    qops = {"triton": partial(core.qk, x, attn, start, buffers)}
    for threads in (64, 128, 256):
        alt = tuple(v.clone() for v in buffers)
        fn = partial(cute_fusions.qk, x, attn, start, alt, threads)
        alt[0][:, : x.size(1)].fill_(0)
        alt[1][:, : x.size(1)].fill_(0)
        aq, ak = fn()
        for val, reference in zip((aq, ak, alt[1]), (q, k, buffers[1]), strict=True):
            assert (val - reference).float().norm() / reference.float().norm() < 0.001
        qops[f"cute{threads}"] = fn
    print("qk", x.shape[:2], replay(qops), flush=True)
    ops = {"triton": partial(core.gated_attention, q, k, buffers[1], mask, x[..., 3840:])}
    default_error = error
    for warps, n in ((4, 32), (2, 32), (4, 16), (1, 32)):
        fn = partial(cute_attention.attention, q, k, buffers[1], mask, x, warps, n)
        out = fn()
        error = (ref - out).float().norm() / ref.float().norm()
        assert error < 0.005, error
        ops[f"cute{warps}x{n}"] = fn
    print("attention", x.shape[:2], replay(ops, repeats=16, rounds=9), flush=True)
    return default_error


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("samples", type=Path)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--cute", action="store_true")
    args = parser.parse_args()
    with torch.cuda.stream(torch.cuda.Stream()):
        captured = []
        for seconds in (15, 30):
            for step in (0, 19, 39):
                if args.cute:
                    layers = (3,) if args.quick else range(10)
                    errors = [
                        compare_cute(
                            inputs(args.samples / f"{seconds}_{step:02d}_{layer:02d}.pt"),
                            timing=layer == 3,
                        )
                        for layer in layers
                    ]
                    print(
                        "CuTe attention max relative L2",
                        seconds,
                        step,
                        torch.stack(errors).max().item(),
                        flush=True,
                    )
                    continue
                errors = []
                for layer in range(1 if args.quick else 10):
                    data = inputs(args.samples / f"{seconds}_{step:02d}_{layer:02d}.pt")
                    ops = variants(data)
                    ref = ops["fp16"]()
                    outputs = torch.stack([fn() for fn in ops.values()])
                    assert torch.isfinite(outputs).all()
                    error = (outputs - ref).float().flatten(1).norm(dim=1) / ref.float().norm()
                    errors.append(error)
                    if layer == 0:
                        print("us", seconds, step, replay(ops), flush=True)
                captured.extend(errors)
                print(
                    "err",
                    seconds,
                    step,
                    dict(zip(ops, torch.stack(errors).mean(0).tolist(), strict=True)),
                    flush=True,
                )
        if captured:
            values = torch.stack(captured)
            names = list(ops)
            baseline = values[:, names.index("mx")]
            for key, col in zip(names, values.T, strict=True):
                print(
                    key,
                    "mean relative L2",
                    col.mean().item(),
                    "lower error than MXFP8",
                    (col < baseline).sum().item(),
                    "of",
                    len(captured),
                )


if __name__ == "__main__":
    main()
