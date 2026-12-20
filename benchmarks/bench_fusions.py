"""Measure interleaved CUDA graph replays in microseconds per invocation."""

import argparse
from statistics import median

import torch

from irodori_tts.opt_inference.kernels import core, cute_fusions

from . import cute_fusions as candidates

THREADS = (64, 128, 256)
OPS = ("norm", "silu", "mx_silu", "gate", "snake", "biased_snake", "skip", "mx_snake")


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


def pack_trial(rows):
    from irodori_tts.opt_inference.kernels.sm12x import cute_swiglu
    from irodori_tts.opt_inference.kernels.sm12x.mxfp8 import pack

    x = rand(rows, 7360)
    smooth = rand(3680).abs() + 1
    ops = {
        "triton": lambda: pack(x, glu=True, smooth=smooth),
        **{f"cute{n}": lambda n=n: cute_swiglu.pack(x, smooth, n) for n in THREADS},
    }

    def dequant(pair):
        y, s = pair
        scale = s.view(torch.uint8).view(-1, 29, 32, 4, 4).permute(0, 3, 2, 1, 4).reshape(-1, 116)
        return (
            y[:rows].float().view(rows, 115, 32) * (scale[:rows, :115, None].float() - 127).exp2()
        )

    ref = dequant(ops["triton"]())
    err = max(((ref - dequant(ops[f"cute{n}"]())).norm() / ref.norm()).item() for n in THREADS)
    print("mx_silu", rows, 3680, round(err, 7), replay(ops), flush=True)
    assert err < 0.002


def decoder_trial(rows, width):
    from irodori_tts.opt_inference.kernels.sm12x import cute_decoder
    from irodori_tts.opt_inference.kernels.sm12x.mx_decoder import WINDOW, _centered_mx

    x = rand(rows, width)
    alpha = rand(width).abs() + 0.05
    smooth = rand(width).abs() + 1
    block = WINDOW[width]
    windows = (rows + block - 1) // block

    q = torch.empty_like(x, dtype=torch.float8_e4m3fn)
    scales = x.new_empty((width // 32, rows), dtype=torch.uint8)
    means = x.new_empty((windows, width))

    def pack(groups, warps):
        if groups:
            _centered_mx[(windows * (width // 32 // groups), 1)](
                x, smooth, q, rows, width, block, scales, means, alpha, groups, num_warps=warps
            )
        else:
            cute_decoder.pack(x[None], alpha, smooth, q, scales, means, warps)
        return q, scales, means

    def dequant(outputs):
        q, scales, means = outputs
        scale = (scales.T.float() - 127).exp2()
        h = q.float().view(rows, -1, 32) * scale[..., None]
        return h.view_as(x) + means.repeat_interleave(block, 0)[:rows].float()

    groups, warps = {768: (4, 1), 384: (2, 1), 192: (1, 4), 96: (1, 4)}[width]
    ops = {
        "triton": lambda: pack(1, 8 if block == 64 else 1),
        "tiled": lambda: pack(groups, warps),
        **{f"cute{w}": lambda w=w: pack(0, w) for w in (1, 2, 4)},
    }
    ref = dequant(ops["triton"]())
    errors = [((ref - dequant(fn())).norm() / ref.norm()).item() for fn in list(ops.values())[1:]]
    assert all(err < 0.005 for err in errors), errors
    del ref
    print("mx_snake", rows, width, round(max(errors), 7), replay(ops, repeats=12), flush=True)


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
                if op in ("snake", "biased_snake", "skip", "mx_snake"):
                    for width, stride in ((768, 12), (384, 120), (192, 960), (96, 1920)):
                        if op == "mx_snake":
                            decoder_trial(seconds * 25 * stride, width)
                        else:
                            trial(op, seconds * 25 * stride, width)
                else:
                    for batch in (1, 2, 3):
                        if op == "mx_silu":
                            pack_trial(seconds * 25 * batch)
                        else:
                            trial(op, seconds * 25 * batch, 3680 if op == "silu" else 1280)


if __name__ == "__main__":
    main()
