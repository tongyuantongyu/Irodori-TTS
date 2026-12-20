"""Compare warmed single-request latency with identical v5 Small RF sampling settings."""

import argparse
from itertools import product
from pathlib import Path
from statistics import median

import torch

from irodori_tts.inference_runtime import InferenceRuntime, RuntimeKey, SamplingRequest, save_wav


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="../Irodori-TTS-v5-Small/model.safetensors")
    parser.add_argument("--codec-repo", default="../Semantic-DACVAE-Japanese-32dim/weights.pth")
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--seconds", type=float, default=5)
    parser.add_argument("--text", default="こんにちは。今日はとてもいい天気ですね。")
    parser.add_argument("--ref-wav")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--compare-precisions",
        action="store_true",
        help="Run all six model/codec pairs with CUDA Graph replay.",
    )
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be positive")
    print(torch.cuda.get_device_name(), torch.__version__)
    print("model codec graph first_ms median_ms sample_ms decode_ms peak_alloc_MiB")
    modes = ("fp32", "fp16", "mxfp8")
    pairs = (
        product(modes, ("fp32", "fp16"))
        if args.compare_precisions
        else (("fp32", "fp32"), ("fp16", "fp16"), ("mxfp8", "fp16"))
    )
    for precision, codec_precision in pairs:
        key = RuntimeKey(
            checkpoint=args.checkpoint,
            model_device="cuda",
            codec_repo=args.codec_repo,
            model_precision=precision,
            codec_device="cuda",
            codec_precision=codec_precision,
        )
        rt = InferenceRuntime.from_key(key)
        for graph in (
            (False, True) if precision == "fp32" and not args.compare_precisions else (True,)
        ):
            req = SamplingRequest(
                text=args.text,
                ref_wav=args.ref_wav,
                style_caption="明るく元気に話す",
                seed=42,
                num_steps=40,
                seconds=args.seconds,
                trim_tail=False,
                rf_cuda_graph=graph,
            )
            torch.cuda.reset_peak_memory_stats()
            warmup = rt.synthesize(req)
            results = [rt.synthesize(req) for _ in range(args.runs)]
            for r in results:
                if not torch.isfinite(r.audio).all() or r.audio.float().std() < 1e-5:
                    raise RuntimeError(
                        f"Invalid waveform for model={precision}, codec={codec_precision}"
                    )
            ms = median(r.total_to_decode for r in results) * 1000
            stages = [dict(r.stage_timings) for r in results]
            sample_ms = median(s["sample_rf"] for s in stages) * 1000
            decode_ms = median(s["decode_latent"] for s in stages) * 1000
            peak = torch.cuda.max_memory_allocated() / 2**20
            print(
                f"{precision} {codec_precision} {graph} {warmup.total_to_decode * 1000:.1f} {ms:.1f} {sample_ms:.1f} {decode_ms:.1f} {peak:.0f}",
                flush=True,
            )
            if args.output_dir and graph:
                name = (
                    f"model_{precision}_codec_{codec_precision}"
                    if args.compare_precisions
                    else precision
                )
                save_wav(args.output_dir / f"{name}.wav", r.audio, r.sample_rate)
        rt.unload()


if __name__ == "__main__":
    main()
