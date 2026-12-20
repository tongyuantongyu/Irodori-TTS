"""Time warmed CUDA synthesis and capture a single request with nsys -c cudaProfilerApi."""

import argparse
import inspect
from pathlib import Path
from statistics import median

import torch

from irodori_tts.devices import ATTENTION_PRECISIONS, OPT_PRECISIONS
from irodori_tts.inference_runtime import InferenceRuntime, RuntimeKey, SamplingRequest

TEXT = (
    "朝、窓を開けると、庭の木に小さな鳥がとまっていました。"
    "今日はとてもいい天気です。お弁当を持って、家族みんなで川沿いの道を歩いてみようと思います。"
)
MORE = (
    "橋を渡った先には、春になると一面に花が咲く広い公園があります。"
    "子どもたちはそこで遊ぶのが大好きで、昨日の夜から、何を持っていこうか相談していました。"
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=int, choices=(15, 30), nargs="+", default=[15, 30])
    parser.add_argument("--runs", type=int, default=9)
    modes = ("fp32", "bf16", "fp16", "mxfp8", "w4a8")
    parser.add_argument("--model-precision", choices=modes, default="fp16")
    parser.add_argument(
        "--attention-precision",
        choices=ATTENTION_PRECISIONS,
        default="int8",
        help="Attention precision for MXFP8 and W4A8 models.",
    )
    parser.add_argument("--codec-precision", choices=modes, default="fp16")
    parser.add_argument(
        "--packed-dir",
        type=Path,
        default=Path("../opt_weights"),
        help="Root directory produced by quantization.export",
    )
    parser.add_argument("--capture", action="store_true")
    parser.add_argument("--decoder-fp32-accum", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--ref-wav")
    parser.add_argument(
        "--save", type=Path, help="Save raw waveform tensors for regression checks."
    )
    args = parser.parse_args()
    if args.runs < 1 or (args.capture and len(args.seconds) != 1):
        parser.error("Use positive --runs and select one duration per --capture.")
    key = RuntimeKey(
        str(args.packed_dir / args.model_precision / "model.safetensors")
        if args.model_precision in OPT_PRECISIONS
        else "../Irodori-TTS-v5-Small/model.safetensors",
        "cuda",
        str(args.packed_dir / args.codec_precision / "codec.safetensors")
        if args.codec_precision in OPT_PRECISIONS
        else "../Semantic-DACVAE-Japanese-32dim/weights.pth",
        args.model_precision,
        "cuda",
        args.codec_precision,
        attention_precision=args.attention_precision,
        decoder_fp32_accum=args.decoder_fp32_accum,
    )
    print(
        torch.cuda.get_device_name(),
        torch.__version__,
        "decoder_fp32_accum",
        args.decoder_fp32_accum,
        "attention_precision",
        args.attention_precision,
    )
    print("model", args.model_precision, "codec", args.codec_precision)
    rt = InferenceRuntime.from_key(key)
    plan = getattr(rt.model, "inference_plan", None)
    if plan and plan.mx_attention_layers:
        print("Q/K", plan.attention_precision, "P/V mxfp8", plan.mx_attention_layers, "layers")
    print(
        "runtime",
        inspect.getfile(InferenceRuntime),
        "model",
        next(rt.model.parameters()).dtype,
        "decoder",
        next(rt.codec.model.decoder.parameters()).dtype,
        "optimized",
        hasattr(rt.model, "inference_plan"),
    )
    for seconds in args.seconds:
        request = SamplingRequest(
            text=TEXT + (MORE if seconds == 30 else ""),
            seconds=seconds,
            ref_wav=args.ref_wav,
            style_caption="明るく元気に話す",
            num_steps=40,
            rf_cuda_graph=True,
            seed=42,
            trim_tail=False,
        )
        for _ in range(3):
            result = rt.synthesize(request)
        if result.audio.shape[-1] != seconds * result.sample_rate:
            raise RuntimeError(
                f"Unexpected audio length {result.audio.shape} at {result.sample_rate}"
            )
        torch.cuda.reset_peak_memory_stats()
        results = [rt.synthesize(request) for _ in range(args.runs)]
        stages = [dict(r.stage_timings) for r in results]
        print(f"{seconds}s ms", [round(r.total_to_decode * 1000, 2) for r in results])
        print(
            "median_ms",
            round(median(r.total_to_decode for r in results) * 1000, 2),
            {k: round(median(s[k] for s in stages) * 1000, 2) for k in stages[0]},
            "peak_MiB",
            round(torch.cuda.max_memory_allocated() / 2**20),
            flush=True,
        )
        if args.capture:
            rt._generate = torch.cuda.nvtx.range("sample_rf")(rt._generate)
            rt._decode_candidates = torch.cuda.nvtx.range("decode_latent")(rt._decode_candidates)
            with torch.cuda.profiler.profile(), torch.cuda.nvtx.range(f"synthesize_{seconds}s"):
                result = rt.synthesize(request)
                torch.cuda.synchronize()
        for r in [result, *results]:
            if not torch.isfinite(r.audio).all() or r.audio.float().std() < 1e-5:
                raise RuntimeError("Invalid waveform")
        if args.save:
            args.save.mkdir(exist_ok=True, parents=True)
            torch.save(result.audio.cpu(), args.save / f"{seconds}s.pt")


if __name__ == "__main__":
    main()
