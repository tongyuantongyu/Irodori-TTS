"""Compare packed caption backbones through the voice and style projectors."""

from copy import deepcopy

import torch

from irodori_tts.opt_inference.model import InferenceRMSNorm, InferenceTextBackbone
from irodori_tts.opt_inference.weights import _load_backbones, backbone_layers
from irodori_tts.tokenizer import encode_strict

from .packing import pack_embedding

PREFIX = "pretrained_caption_backbone.backbone."


def validation_rows(captions):
    """Preserve the calibrator's split across the concatenated caption pool."""
    rows = {"caption": [], "style": []}
    for line in captions[::5]:
        rows["caption" if line.startswith("Voice: ") else "style"].append(line)
    return rows


def _features(backbone, projector, norm, ids, mask, batch):
    outputs = []
    for x, m in zip(ids.split(batch), mask.split(batch), strict=True):
        outputs.append(norm(projector(backbone, x, m))[m].float())
    return torch.cat(outputs)


def _packed(model, state, embedding, mode, device):
    holder = torch.nn.Module()
    holder.pretrained_caption_backbone = deepcopy(model.pretrained_caption_backbone)
    tensors = {k: v for k, v in state.items() if k.startswith(PREFIX)}
    tensors.update(embedding)
    _load_backbones(holder, tensors, mode, {"text_backbone_checkpoint": "fp16"}, device)
    if tensors:
        raise ValueError(f"Unexpected caption calibration tensor {next(iter(tensors))}")
    return holder.pretrained_caption_backbone


def select_caption(model, tokenizer, captions, mode, fitted, reference):
    """Use a new shared backbone only if both caption tasks pass validation."""
    device = next(model.parameters()).device
    stream = torch.cuda.Stream(device=device)
    embedding = {}
    for name, layer in backbone_layers(model, "caption"):
        if isinstance(layer, torch.nn.Embedding):
            codes, scales = pack_embedding(layer.weight, mode)
            embedding[name + ".codes"] = codes
            embedding[name + ".scales"] = scales

    inputs = {}
    for role, rows in validation_rows(captions).items():
        projector = deepcopy(getattr(model, role + "_encoder"))
        projector.residual_norm = InferenceRMSNorm(projector.residual_norm)
        norm = InferenceRMSNorm(getattr(model, role + "_norm"))
        ids, mask = encode_strict(tokenizer, rows, 512, role)
        ids, mask = ids.to(device), mask.to(device)
        for batch in sorted({1, min(8, len(rows))}):
            inputs[role, batch] = projector, norm, ids, mask, batch

    targets = {}
    errors = {}
    for variant, state in (("fp16", None), ("reference", reference), ("fitted", fitted)):
        source = (
            model.pretrained_caption_backbone
            if state is None
            else _packed(model, state, embedding, mode, device)
        )
        backbone = InferenceTextBackbone(source, stream)
        backbone.capture_tokens = True
        scores = []
        for key, args in inputs.items():
            y = _features(backbone, *args)
            if state is None:
                targets[key] = y
            else:
                target = targets[key]
                scores.append((y - target).norm() / target.norm().clamp_min(1e-6))
        if scores:
            errors[variant] = torch.stack(scores)
        del backbone, source

    apply_reference(fitted, reference, inputs, errors["reference"], errors["fitted"])


def apply_reference(fitted, reference, inputs, prior, current):
    """Keep the text fit independent of any caption regression."""
    if not (prior.isfinite().all() and current.isfinite().all()):
        raise ArithmeticError("Nonfinite caption conditioning error")
    for (role, batch), old, new in zip(inputs, prior.tolist(), current.tolist(), strict=True):
        label = "voice" if role == "caption" else role
        print(
            f"{label} batch {batch} validation relative L2 (reference, fitted) {old:.6f} {new:.6f}"
        )
    if (current <= prior).all():
        print("Selected fitted caption backbone")
    else:
        print("Retained reference caption backbone")
        fitted.update({k: v for k, v in reference.items() if k.startswith(PREFIX)})
