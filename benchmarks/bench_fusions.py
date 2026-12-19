"""Measure interleaved CUDA graph replays in microseconds per invocation."""

import argparse
from statistics import median

import torch

from irodori_tts.opt_inference.kernels import core, cute_fusions

from . import cute_fusions as candidates

THREADS = (64, 128, 256)
OPS = ("norm", "silu", "gate", "snake", "biased_snake", "skip")


def replay(ops, repeats=32, rounds=13):
    graphs = {}
    outputs = []
    for name, fn in ops.items():
        for _ in range(3):
            fn()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
            for _ in range(repeats):
                y = fn()
        outputs.append(y)
        graphs[name] = g
        g.replay()
    torch.cuda.synchronize()
    samples = {k: [] for k in graphs}
    keys = list(graphs)
    pairs = [
        (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for k in keys
    ]
    for i in range(rounds + 2):
        keys = keys[1:] + keys[:1]
        for k, (a, b) in zip(keys, pairs, strict=True):
            a.record()
            graphs[k].replay()
            b.record()
        torch.cuda.synchronize()
        if i >= 2:
            for k, (a, b) in zip(keys, pairs, strict=True):
                samples[k].append(a.elapsed_time(b) * 1000 / repeats)
    return {k: round(median(values), 3) for k, values in samples.items()}


def rand(*shape):
    return torch.randn(*shape, device="cuda", dtype=torch.half)


def trial(op, rows, width):
    x = rand(rows, width * (2 if op == "silu" else 1))
    threads = THREADS
    if op == "norm":
        threads = (2, 8, 64, 128, 160, 320)
        w = rand(3, width)
        gate = rand(width) * 0.01
        r = rand(rows, width)
        res = {n: r.clone() for n in threads}

        def base():
            return core.norm(x, w, 1.0e-5, mod=True, residual=r, gate=gate)

        def alt(t):
            if t < 32:
                return core.norm(x, w, 1.0e-5, mod=True, residual=res[t], gate=gate, warps=t)
            return cute_fusions.norm(x, res[t], gate, w, t, 1.0e-5)
    else:
        arg = rand(rows, 4 * width) if op == "gate" else rand(width)
        aux = rand(rows, width)
        bias = rand(width) if op == "biased_snake" else None

        def base():
            if op == "silu":
                return core.gated(x)
            if op == "gate":
                return core.gated(x, arg[:, 3 * width :])
            if op == "skip":
                return core.snake(x.T[None], None, arg, aux.T[None]).transpose(1, 2).view_as(x)
            return core.snake(x.T[None], arg, bias).transpose(1, 2).view_as(x)

        def alt(t):
            if op == "silu":
                return cute_fusions.swiglu(x, t)
            if op in ("snake", "biased_snake"):
                return cute_fusions.snake(x, arg, bias, threads=t)
            return candidates.apply(op, x, width, arg, aux, t)

    ops = {"triton": base}
    for n in threads:
        ops[f"triton{n}" if n < 32 else f"cute{n}"] = lambda n=n: alt(n)
    ref = base()
    err = 0.0
    for n in threads:
        other = alt(n)
        diff = ref.float() - other.float()
        assert torch.isfinite(other).all()
        err = max(err, (diff.norm() / ref.float().norm()).item())
        if op == "norm":
            torch.testing.assert_close(res[n], r, atol=0.002, rtol=0.002)
    assert err < 0.002, err
    print(
        op, rows, width, round(err, 7), replay(ops, repeats=12 if rows > 10000 else 32), flush=True
    )


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ops", nargs="+", choices=OPS, default=OPS)
    args = parser.parse_args()
    torch.manual_seed(42)
    with torch.cuda.stream(torch.cuda.Stream()):
        for op in args.ops:
            for seconds in (15, 30):
                if op in ("snake", "biased_snake", "skip"):
                    for width, stride in ((768, 12), (384, 120), (192, 960), (96, 1920)):
                        trial(op, seconds * 25 * stride, width)
                else:
                    for batch in (1, 2, 3):
                        trial(op, seconds * 25 * batch, 3680 if op == "silu" else 1280)


if __name__ == "__main__":
    main()
