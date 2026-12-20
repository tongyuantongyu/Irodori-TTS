"""Fit and evaluate low-bit diffusion projections with FP16 calibration activations."""

import argparse
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from irodori_tts.inference_runtime import SamplingRequest
from irodori_tts.opt_inference import plan as execution
from irodori_tts.opt_inference.kernels.sm12x.mxfp8 import pack
from irodori_tts.opt_inference.plan import project

from .calibration import calibration_output, calibration_runtime, fingerprint


def mx(x):
    blocks = x.reshape(-1, 32)
    # Scale before dividing to preserve subnormal weight blocks.
    peak = blocks.abs().amax(1, True).clamp_min(2**-14)
    scale = (peak.log2() - 8.807354922).ceil().exp2()
    return ((blocks / scale).clamp(-448, 448).to(torch.float8_e4m3fn).half() * scale).reshape_as(x)


def e2m1(x):
    a = x.abs()
    return x.sign() * torch.where(
        a < 2,
        (2 * a).round() * 0.5,
        torch.where(a <= 4, a.round(), (a * 0.5).round().clamp(max=3) * 2),
    )


def nvfp4(w, importance=None):
    # Fit an E4M3 scale per 16 weights, with one normalization factor per matrix.
    x = w.view(-1, 16)
    peak = x.abs().amax(1, True)
    unit = peak.max().clamp_min(0.01) / (448 * 6)
    scale = (peak / 6 / unit).clamp_min(1.0)
    best = None
    for ratio in [1.0] if importance is None else [1.0, 0.8, 0.9, 1.1, 1.2, 1.35, 1.5]:
        s = (scale * ratio).clamp(max=448).to(torch.float8_e4m3fn).half() * unit
        q = e2m1(x / s) * s
        if importance is None:
            return q.view_as(w), s
        loss = ((x - q).view_as(w) * importance * 128).view(-1, 16).square().sum(1, True)
        if best is None:
            best, chosen, scales = loss, q, s
        else:
            use = loss < best
            best = torch.minimum(loss, best)
            chosen = torch.where(use, q, chosen)
            scales = torch.where(use, s, scales)
    return chosen.view_as(w), scales


def inputs(x, glu=False, gate=None):
    if glu:
        a, b = x.chunk(2, -1)
        return F.silu(a) * b
    return x if gate is None else x * gate.sigmoid()


def collect(rt, requests):
    samples = {id(w): [] for layer in rt.model.inference_plan.weights for w in layer}

    def observe(x, w, glu=False, gate=None, half_accum=False, b12x=False):
        if id(w) not in samples:
            return project(x, w, glu, gate, half_accum, b12x)
        h = inputs(x, glu, gate)
        rows = h.reshape(-1, h.size(-1))
        indices = torch.arange(48, device=x.device) * len(rows) // 48
        samples[id(w)].append(rows[indices])
        return project(x, w, glu, gate, half_accum, b12x)

    with patch.object(execution, "project", observe):
        for req in requests:
            rt.synthesize(req)
    return {key: torch.cat(rows) for key, rows in samples.items()}


def smooth_mx(w, x):
    # E8M0 block scales can only shift the exponent. A fractional channel
    # scale changes which mantissas are rounded on both sides of the dot product.
    scores = []
    for i in range(12):
        scale = 2 ** (i / 12)
        err_w = (mx(w * scale) / scale - w).norm(dim=0) / w.norm(dim=0).clamp_min(1.0e-5)
        err_x = (mx(x / scale) * scale - x).norm(dim=0) / x.norm(dim=0).clamp_min(1.0e-5)
        scores.append(err_w.square() + err_x.square())
    smooth = (torch.stack(scores).argmin(0).half() / 12).exp2()
    return w * smooth, smooth


def fit(w, x, bits):
    if bits == 8:
        return smooth_mx(w, x)
    # Groupwise coordinate descent on squared linear output error. Normalize
    # columns so a single damping coefficient applies across different layers.
    rms = (x / 32).norm(dim=0)
    rms = (rms / rms.mean().clamp_min(1e-4)).clamp(0.05, 16)
    smooth = rms.sqrt()
    w = w * smooth
    x = x / smooth
    rms = rms / smooth
    q, scales = nvfp4(w, rms)
    scales = scales.view(len(w), -1, 1)
    z = x / rms
    z = z / ((z / 32).norm(dim=0).mean().clamp_min(1e-4) * 32)
    gram = z.T @ z
    gram.diagonal().add_(0.75)
    diff = (q - w) * rms
    for start in range(0, w.size(1), 32):
        j = slice(start, start + 32)
        grad = diff @ gram[:, j].contiguous()
        candidate = q[:, j] - 0.75 * grad / (gram.diagonal()[j] * rms[j])
        s = scales[:, start // 16 : start // 16 + 2]
        update = (e2m1(candidate.view(-1, 2, 16) / s) * s).flatten(1)
        delta = (update - q[:, j]) * rms[j]
        change = ((2 * grad + delta @ gram[j, j]) * delta).sum(1, True)
        q[:, j] = torch.where(change < 0, update, q[:, j])
        diff[:, j] = (q[:, j] - w[:, j]) * rms[j]
    return q, smooth


def simulated(x, w, glu=False, gate=None, half_accum=False, b12x=False):
    if isinstance(w, torch.Tensor):
        return project(x, w, glu, gate, half_accum, b12x)
    values, smooth = w
    x = inputs(x, glu, gate)
    if smooth is not None:
        x = x / smooth
    return F.linear(mx(x), values)


def prompts(texts, seed):
    return [
        SamplingRequest(
            text=t,
            seed=seed + i,
            seconds=5,
            style_caption="明るく元気に話す" if i % 2 == 0 else None,
            num_steps=40,
            trim_tail=False,
        )
        for i, t in enumerate(texts)
    ]


def error(actual, expected):
    return (actual - expected).norm() / expected.norm().clamp_min(0.001)


def codec_trial(codec, train_wav, test_wav):
    """Isolate encoder and decoder errors at a fixed waveform and fixed latent."""
    samples = {}

    def observe(layer, args):
        x = args[0].transpose(1, 2).flatten(0, 1)
        samples[layer] = x[:: max(1, len(x) // 1024)][:1024].contiguous().clone()

    with ExitStack() as stack:
        for layer in codec.model.modules():
            if (
                isinstance(layer, execution.ChannelsLastConv)
                and not layer.transpose
                and layer.weight.size(1) % 32 == 0
            ):
                stack.enter_context(layer.register_forward_pre_hook(observe))
        codec.decode_latent(codec.encode_file(train_wav))

    latent = codec.encode_file(test_wav)
    audio = codec.decode_latent(latent)
    for bits in (4, 8):
        for calibrated in (False, True):
            with ExitStack() as stack:
                for layer, rows in samples.items():
                    # Each kernel tap shares the same input-channel statistics.
                    w = layer.weight.transpose(1, 3).contiguous()
                    matrix = w.view(-1, w.size(-1))
                    if calibrated:
                        q, s = fit(matrix, rows, bits)
                    else:
                        q, s = (mx(matrix) if bits == 8 else nvfp4(matrix)[0]), 1
                    param = torch.nn.Parameter(q.view_as(w).transpose(1, 3), requires_grad=False)
                    stack.enter_context(patch.object(layer, "weight", param))

                    def quantize(module, args, scale=s):
                        return (mx(args[0].transpose(1, 2) / scale).transpose(1, 2),)

                    stack.enter_context(layer.register_forward_pre_hook(quantize))
                print(
                    f"Simulated W{bits}A8 on {len(samples)} codec convolutions, calibrated={calibrated}",
                    "encoder",
                    error(codec.encode_file(test_wav), latent).item(),
                    "decoder",
                    error(codec.decode_latent(latent), audio).item(),
                    flush=True,
                )


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="../Irodori-TTS-v5-Small/model.safetensors")
    parser.add_argument("--codec-repo", default="../Semantic-DACVAE-Japanese-32dim/weights.pth")
    parser.add_argument("--output", type=Path, help="Destination for the calibration file")
    parser.add_argument(
        "--codec-audio",
        nargs=2,
        metavar=("TRAIN_WAV", "TEST_WAV"),
        help="Also measure simulated W4A8 and W8A8 on DACVAE convolutions.",
    )
    args = parser.parse_args()
    rt = calibration_runtime(args.checkpoint, args.codec_repo)
    if args.codec_audio:
        codec_trial(rt.codec, *args.codec_audio)
    calibration = prompts(
        [
            "[calm, measured narration]その夜、町には雪が降りはじめた。[pause]誰も、まだ気づいていなかった。",
            "[soft breathy giggle][playful, teasing]もう、また寝坊したの?",
            "[cheerful and enthusiastic]見て見て、<emphasis>ついに</emphasis>完成したんだよ!",
        ],
        123,
    )
    heldout = prompts(
        [
            "こんにちは。今日はとてもいい天気ですね。",
            "[calm, matter-of-fact]明日の会議は、十時からに変更になりました。",
            "[gentle, reassuring]大丈夫だよ。[soft inhalation]ゆっくりでいいから、話してみて。",
            "<soft>[tender, breathy]おかえりなさい。[soft breathy sigh]今日も一日、お疲れさま。</soft>",
        ],
        42,
    )
    plan = rt.model.inference_plan
    original = plan.weights
    train = collect(rt, calibration)
    test = collect(rt, heldout[:2])
    latents = []

    def decode(plan, x):
        latents.append(x)
        return x.new_zeros((len(x), 1, plan.target_samples))

    def run():
        latents.clear()
        with patch.object(rt, "_decode", decode):
            for request in heldout:
                rt.synthesize(request)
        return list(latents)

    reference = run()
    for bits in (8, 4):
        for calibrated in (False, True):
            weights = []
            errors = []
            print("fitting", bits, calibrated, flush=True)
            for layer in original:
                fitted = []
                for w in layer:
                    if calibrated:
                        q, s = fit(w, train[id(w)], bits)
                    else:
                        q, s = (w if bits == 8 else nvfp4(w)[0]), None
                    qw = (*pack(q), s) if bits == 8 else (q, s)
                    x = test[id(w)][:1024]
                    actual = (project if bits == 8 else simulated)(x, qw)
                    errors.append(error(actual, F.linear(x, w)))
                    fitted.append(qw)
                weights.append(tuple(fitted))
            plan.weights = weights
            with patch.object(execution, "project", project if bits == 8 else simulated):
                generated = run()
            print(
                "mean relative projection error",
                torch.stack(errors).mean().item(),
                "latent errors",
                [round(error(a, b).item(), 4) for a, b in zip(generated, reference, strict=True)],
                flush=True,
            )
            if calibrated and bits == 8:
                save_file(
                    {
                        f"{i}.{j}": item[2].cpu()
                        for i, layer in enumerate(weights)
                        for j, item in enumerate(layer)
                    },
                    calibration_output("model", "mxfp8", args.output),
                    metadata={"checkpoint": fingerprint(args.checkpoint)},
                )


if __name__ == "__main__":
    main()
