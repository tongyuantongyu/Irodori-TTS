"""Alternate captured graph variants for timing and save paired listening samples."""

import argparse
from collections import OrderedDict
from dataclasses import replace
from functools import partial
from pathlib import Path
from statistics import median
from unittest.mock import patch

import soundfile as sf
import torch

from irodori_tts.opt_inference import plan as execution
from irodori_tts.opt_inference.kernels import core, cute_fusions
from irodori_tts.opt_inference.kernels.sm12x import mx_attention
from profile_sm120 import MORE, TEXT, InferenceRuntime, RuntimeKey, SamplingRequest

from . import mx_qcenter, sage


def triton_attention(q, k, v, mask, combined):
    return core.gated_attention(q, k, v, mask, combined[..., 3840:])


def compare(rt, req, mode, output, runs, seeds, qcenter, paired=False):
    plan = rt.model.inference_plan
    # Experimental attention implementations expect context at the query width.
    plan.bucket_velocity = False
    original = core.gated

    def gated(x, gate=None):
        if gate is not None or x.size(-1) != 7360:
            return original(x, gate)
        return cute_fusions.swiglu(x, 64)

    variants = (
        ("fp16", "cute", "qk", "both") if mode == "fp16" else ("fp16", "mx", "i8mx", "i8half")
    )
    if qcenter:
        variants = ("fp16", "mx", "qcenter", "i8mx")
    if paired:
        variants = ("triton", "tuned")
    graphs = {key: OrderedDict() for key in variants}

    def run(key, request=req):
        plan.graphs = graphs[key]
        plan.mx_attention_layers = 0 if mode == "fp16" or key == "fp16" else 10
        plan.attention_precision = "int8" if key.startswith("i8") else "mxfp8"
        if paired:
            with patch.object(
                execution,
                "fp16_attention",
                triton_attention if key == "triton" else execution.fp16_attention,
            ):
                return rt.synthesize(request)
        attn = mx_attention.attention
        if key in ("qcenter", "i8half"):
            candidate = (
                mx_qcenter.attention if key == "qcenter" else partial(sage.attention, fp8=False)
            )

            def attn(*args, qk_precision):
                return candidate(*args)

        with (
            patch.object(execution, "fp16_attention", triton_attention),
            patch.object(execution, "fp16_project", core.project),
            patch.object(execution, "fp16_norm", core.norm),
            patch.object(core, "gated", gated if key in ("cute", "both") else original),
            patch.object(mx_attention, "attention", attn),
            patch.object(execution, "qk", cute_fusions.qk if key in ("qk", "both") else core.qk),
        ):
            return rt.synthesize(request)

    def capture(key, request):
        with patch.object(rt, "_decode", wraps=rt._decode) as decode:
            result = run(key, request)
            return result, decode.call_args.args[1].clone()

    def relative(latent, ref):
        return ((latent.float() - ref.float()).norm() / ref.float().norm()).item()

    drift = {key: [] for key in variants}

    audio = {}
    baseline = {}
    for key in variants:
        for _ in range(2):
            run(key)
        result, latent = capture(key, req)
        wav = result.audio.cpu().flatten()
        audio[key] = wav.clone()
        assert torch.isfinite(wav).all() and wav.std() > 1.0e-5
        if not baseline:
            baseline = {"latent": latent, "audio": wav}
        drift[key].append(relative(latent, baseline["latent"]))
        print(
            req.seconds,
            key,
            "latent_rel",
            drift[key][0],
            "same_audio",
            torch.equal(wav, baseline["audio"]),
            flush=True,
        )
        sf.write(
            output / f"{mode}_{req.seconds}s_{key}.wav",
            wav.float().numpy(),
            result.sample_rate,
            subtype="FLOAT",
        )
    times = {k: [] for k in variants}
    stages = {k: [] for k in variants}
    for i in range(runs):
        order = variants[i % len(variants) :] + variants[: i % len(variants)]
        for key in order:
            result = run(key)
            if paired:
                assert torch.equal(result.audio.cpu().flatten(), audio[key])
            times[key].append(result.total_to_decode * 1000.0)
            stages[key].append(dict(result.stage_timings)["sample_rf"] * 1000.0)
    for key in variants:
        print(
            req.seconds,
            mode,
            key,
            "RF ms",
            round(median(stages[key]), 3),
            "total ms",
            round(median(times[key]), 3),
            flush=True,
        )
    for seed in dict.fromkeys(seeds):
        if seed == req.seed:
            continue
        request = replace(req, seed=seed)
        for key in variants:
            _, latent = capture(key, request)
            if key == variants[0]:
                ref = latent
            drift[key].append(relative(latent, ref))
    for key, values in drift.items():
        print(req.seconds, mode, key, "median drift", median(values), "samples", values, flush=True)
    plan.graphs = OrderedDict()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=Path("../opt_weights"))
    parser.add_argument("--precision", choices=("fp16", "mxfp8", "w4a8"), required=True)
    parser.add_argument("--runs", type=int, default=12)
    parser.add_argument("--quality-seeds", nargs="+", type=int, default=[])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--qcenter",
        action="store_true",
        help="Compare fused MXFP8 query centering with FP16, MXFP8 and INT8 Q/K",
    )
    parser.add_argument(
        "--paired-attention",
        action="store_true",
        help="Compare FP16 Triton attention with device-tuned attention, keeping other kernels fixed",
    )
    args = parser.parse_args()
    if args.paired_attention and args.precision != "fp16":
        parser.error("--paired-attention requires fp16")
    if args.qcenter and args.precision == "fp16":
        parser.error("--qcenter requires mxfp8 or w4a8")
    args.output.mkdir(parents=True, exist_ok=True)
    mode = args.precision
    path = args.weights / mode
    rt = InferenceRuntime.from_key(
        RuntimeKey(
            str(path / "model.safetensors"),
            "cuda",
            str(path / "codec.safetensors"),
            mode,
            "cuda",
            mode,
        )
    )
    for seconds in (15, 30):
        req = SamplingRequest(
            text=TEXT + (MORE if seconds == 30 else ""),
            seconds=seconds,
            style_caption="明るく元気に話す",
            seed=42,
            num_steps=40,
            rf_cuda_graph=True,
            trim_tail=False,
        )
        compare(
            rt,
            req,
            mode,
            args.output,
            args.runs,
            args.quality_seeds,
            args.qcenter,
            args.paired_attention,
        )


if __name__ == "__main__":
    main()
