"""Collect real v5 Small DiT attention inputs at three points in the trajectory."""

import argparse
from pathlib import Path
from unittest.mock import patch

import torch

from irodori_tts.opt_inference.kernels.sm12x import mx_attention
from profile_sm120 import MORE, TEXT, InferenceRuntime, RuntimeKey, SamplingRequest


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=Path("../opt_weights"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--precision", choices=("mxfp8", "w4a8"), default="w4a8")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.weights / args.precision
    rt = InferenceRuntime.from_key(
        RuntimeKey(
            str(path / "model.safetensors"),
            "cuda",
            str(path / "codec.safetensors"),
            args.precision,
            "cuda",
            args.precision,
            attention_precision="mxfp8",
        )
    )
    plan = rt.model.inference_plan
    plan.mx_attention_layers = 10
    baseline = mx_attention.attention
    for seconds in (15, 30):
        calls = 0

        def observe(x, attn, start, mask, kv, out, *, qk_precision, seconds=seconds):
            nonlocal calls
            step, layer = divmod(calls, 10)
            calls += 1
            if step in (0, 19, 39):
                k = torch.cat(kv[::2], 1)
                v = torch.cat(kv[1::2], 1)
                data = {
                    "x": x,
                    "start": start,
                    "mask": mask,
                    "k": k,
                    "v": v,
                    "wq": attn.q_norm.weight,
                    "wk": attn.k_norm.weight,
                    "eps": attn.q_norm.eps,
                }
                tensors = {
                    key: t.detach().to("cpu", copy=True).contiguous() if torch.is_tensor(t) else t
                    for key, t in data.items()
                }
                torch.save(tensors, args.output / f"{seconds}_{step:02d}_{layer:02d}.pt")
                if layer == 0:
                    print(seconds, step, x.shape, mask.shape, mask.sum(1).tolist(), flush=True)
            return baseline(x, attn, start, mask, kv, out, qk_precision=qk_precision)

        req = SamplingRequest(
            text=TEXT + (MORE if seconds == 30 else ""),
            seconds=seconds,
            style_caption="明るく元気に話す",
            seed=42,
            num_steps=40,
            rf_cuda_graph=False,
            trim_tail=False,
        )
        with patch.object(mx_attention, "attention", observe):
            rt.synthesize(req)
        print("calls", calls)
        assert calls == 400


if __name__ == "__main__":
    main()
