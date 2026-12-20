"""Fit the ModernBERT projections on transcript and caption activations separately."""

import argparse
import json
from contextlib import ExitStack
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from irodori_tts.checkpoint import load_tokenizer
from irodori_tts.opt_inference.kernels.sm12x.mxfp8 import pack
from irodori_tts.opt_inference.plan import modernbert
from irodori_tts.opt_inference.weights import backbone_precision
from irodori_tts.tokenizer import encode_strict

from .calibrate_mxfp4 import quant, refine
from .calibrate_mxfp8 import smooth_mx
from .calibration import calibration_output, fingerprint, load, source_model
from .emulation import mx
from .packing import pack_weight, runtime_tensors


def collect(backbone, tokenizer, samples, device):
    ids, mask = encode_strict(tokenizer, samples, 512, "calibration")
    ids, mask = ids.to(device), mask.to(device)
    valid = mask.flatten().nonzero().flatten()
    inputs = {}

    def record(layer, args):
        x = args[0].flatten(0, 1)
        inputs[layer] = x.index_select(0, valid)

    with ExitStack() as hooks:
        for layer in backbone.modules():
            if isinstance(layer, torch.nn.Linear):
                hooks.enter_context(layer.register_forward_pre_hook(record))
        modernbert(backbone, ids, mask)
    return inputs


def weight_only_scales(w, x, q, smooth):
    """Fit inverse channel scales for fixed E2M1 codes by damped least squares."""
    length = x.float().norm(dim=0).clamp_min(1e-4)
    z = (x / length).half()
    gram = (z.T @ z).float()
    gram.diagonal().add_(0.12)
    codes = q.float() * length
    target = w.float() * length
    inverse = smooth.float().reciprocal()
    diagonal = (codes.square().sum(0) * gram.diagonal()).clamp_min(1e-10)
    for _ in range(4):
        residual = target - codes * inverse
        gradient = ((residual @ gram) * codes).sum(0)
        direction = gradient / diagonal
        step = codes * direction
        curvature = ((step @ gram) * step).sum().clamp_min(1e-10)
        inverse = (inverse + direction * ((direction * gradient).sum() / curvature)).clamp(
            1 / 16, 16
        )
    return inverse.reciprocal().half()


def fit(w, x, valid, precision):
    # Compare each transform with plain rounding on unseen token sequences.
    target = F.linear(valid, w)
    one = w.new_ones(w.size(1))

    def loss(q, smooth):
        activations = valid / smooth if precision == "w4a16" else mx(valid, smooth)
        return (F.linear(activations, q) - target).float().norm()

    if precision == "mxfp8":
        q = mx(w)
        best = baseline = loss(q, one)
        scale = one
        adjusted, smooth = smooth_mx(w, x)
        score = loss(mx(adjusted), smooth)
        if score < best:
            best, scale = score, smooth
        codes, scales = pack(w * scale, for_export=True)
        result = {
            "codes": codes.view(torch.uint8),
            "scales": scales.view(torch.uint8),
            "smooth": scale,
        }
    else:
        q = quant(w)
        best = baseline = loss(q, one)
        scale = one
        wn = w.float().norm(dim=0).clamp_min(1e-5)
        xn = x.float().norm(dim=0).clamp_min(1e-5)
        smooth = ((xn / xn.mean()) / (wn / wn.mean())).clamp(0.125, 8.0).sqrt().half()
        weight_only = precision == "w4a16"
        candidates = (one, smooth, smooth.sqrt(), smooth.square()) if weight_only else (one, smooth)
        for s in candidates:
            proposals = refine(w, x, s, polish=True, fp16_inputs=weight_only)
            for proposal in proposals:
                score = loss(proposal, s)
                if score < best:
                    best, scale, q = score, s, proposal
            if weight_only:
                adjusted = weight_only_scales(w, x, proposals[-1], s)
                score = loss(proposals[-1], adjusted)
                if score < best:
                    best, scale, q = score, adjusted, proposals[-1]
        if precision == "w4a16":
            codes, scales = pack_weight(q)
            result = {"codes": codes, "w4a16_scales": scales.T.contiguous(), "smooth": scale}
        else:
            result = runtime_tensors(q, scale)
    denominator = target.float().norm().clamp_min(1e-5)
    return result, torch.stack((baseline, best)) / denominator


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint", type=Path, default=Path("../Irodori-TTS-v5-Small/model.safetensors")
    )
    parser.add_argument(
        "--samples", type=Path, default=Path(__file__).with_name("backbone_samples.json")
    )
    parser.add_argument("--precision", choices=("mxfp8", "w4a8"), required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--caption-reference",
        type=Path,
        help="Keep this backbone calibration's caption weights if voice or style error increases",
    )
    args = parser.parse_args()
    path = calibration_output("backbones", args.precision, args.output)
    if args.caption_reference is not None and path.resolve() == args.caption_reference.resolve():
        parser.error("Choose an --output different from --caption-reference")
    samples = json.loads(args.samples.read_text(encoding="utf-8"))
    for field in ("text", "voice", "style"):
        rows = samples[field]
        if (
            not isinstance(rows, list)
            or len(rows) < 5
            or not all(isinstance(t, str) and t.strip() for t in rows)
        ):
            raise ValueError(f"Expected at least five nonempty {field} strings")
    captions = [f"{kind.title()}: {t}" for kind in ("voice", "style") for t in samples[kind]]
    reference = (
        load("backbones", args.checkpoint, args.precision, args.caption_reference)
        if args.caption_reference is not None
        else None
    )
    device = torch.device("cuda")
    model, _ = source_model(args.checkpoint, device)
    tokenizer = load_tokenizer(args.checkpoint, model.cfg)
    state = {}
    for kind, rows in (("text", samples["text"]), ("caption", captions)):
        prefix = f"pretrained_{kind}_backbone.backbone"
        backbone = model.get_submodule(prefix)
        train = collect(backbone, tokenizer, [t for i, t in enumerate(rows) if i % 5], device)
        valid = collect(backbone, tokenizer, rows[::5], device)
        scores = []
        for name, layer in backbone.named_modules():
            if not isinstance(layer, torch.nn.Linear):
                continue
            mode = backbone_precision(kind, name, args.precision)
            result, score = fit(layer.weight, train[layer], valid[layer], mode)
            if not score.isfinite().all():
                raise ArithmeticError(f"Nonfinite projection error in {prefix}.{name}")
            scores.append(score)
            for key, value in result.items():
                state[f"{prefix}.{name}.{key}"] = value.cpu().contiguous()
        print(
            kind,
            len(scores),
            "projections, mean validation relative L2 (plain, fitted)",
            torch.stack(scores).mean(0).tolist(),
            flush=True,
        )
        del train, valid
    if reference is not None:
        from .caption_validation import select_caption

        select_caption(model, tokenizer, captions, args.precision, state, reference)
    save_file(
        state,
        path,
        metadata={
            "checkpoint": fingerprint(args.checkpoint),
            "format": f"{args.precision}-backbones-v1",
        },
    )
    print("Saved", path, flush=True)


if __name__ == "__main__":
    main()
