"""Prepare FP16 model and codec weights for export."""

import torch

from irodori_tts.checkpoint import build_model, load_checkpoint
from irodori_tts.codec import DACVAECodec
from irodori_tts.devices import move_module
from irodori_tts.opt_inference.model import OptimizedModel
from irodori_tts.opt_inference.plan import prepare_codec, validate_model
from irodori_tts.opt_inference.weights import decoder_layers


def source_model(source, device):
    checkpoint = load_checkpoint(source)
    model = build_model(checkpoint, model_type=OptimizedModel)
    validate_model(model)
    return move_module(model, device=device, dtype=torch.half).eval(), checkpoint.train_config


def source_codec(source, device):
    codec = DACVAECodec.load(repo_id=str(source), device=str(device))
    prepare_codec(codec.model)
    if next(decoder_layers(codec.model.decoder), None) is None:
        raise ValueError("Export requires the full DACVAE decoder")
    codec.model.half()
    codec.dtype = torch.half
    return codec


def pack_projections(model):
    result = []
    for block in model.blocks:
        a, m = block.attention, block.mlp
        qkv = torch.cat([layer.weight for layer in (a.wq, a.wk, a.wv, a.gate)])
        up = torch.cat((m.w1.weight, m.w3.weight))
        result.append((qkv, a.wo.weight, up, m.w2.weight))
    return result
