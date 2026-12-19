"""Direct loading of complete, versioned model and codec safetensors."""

import json

import torch
from safetensors import safe_open

from ..checkpoint import read_v5_model_config
from ..devices import move_module

FORMAT = "irodori-optimized-v2"
PREFIX = "_packed."
PROJECTIONS = (
    "attention.wq",
    "attention.wk",
    "attention.wv",
    "attention.gate",
    "attention.wo",
    "mlp.w1",
    "mlp.w3",
    "mlp.w2",
)


def check_header(metadata, component, precision):
    if metadata.get("irodori_format") != FORMAT or metadata.get("component") != component:
        raise ValueError(
            f"Optimized {component} inference requires an exported {component}.safetensors file. "
            "Run python -m quantization.export first."
        )
    if metadata.get("precision") != precision:
        raise ValueError(
            f"Packed {component} requires {metadata.get('precision')} precision, got {precision}"
        )


def _take(state, key, shape, dtype, device, optional=False):
    value = state.pop(key, None)
    if value is None and optional:
        return None
    storage = dtype
    if value is None or value.shape != shape or value.dtype != storage or not value.is_contiguous():
        raise ValueError(f"Invalid or missing packed tensor {key}, expected {shape} {storage}")
    return value.view(dtype).to(device)


def load_projections(model, state, precision):
    device = model.device
    weights = []
    for i, block in enumerate(model.blocks):
        dim, hidden = block.attention.wq.in_features, block.mlp.w1.out_features
        layer = []
        for j, (n, k) in enumerate(((4 * dim, dim), (dim, dim), (2 * hidden, dim), (dim, hidden))):
            key = f"{PREFIX}{i}.{j}."
            layer.append(_take(state, key + "weight", (n, k), torch.half, device))
        weights.append(tuple(layer))
    if state:
        raise ValueError(f"Unexpected projection {next(iter(state))}")
    return weights


def load_model(checkpoint, precision, device):
    from .model import OptimizedModel

    packed = {k: v for k, v in checkpoint.state.items() if k.startswith(PREFIX)}
    state = {k: v for k, v in checkpoint.state.items() if k not in packed}
    model = OptimizedModel(
        read_v5_model_config(checkpoint.model_config),
        pretrained_backbone_config=checkpoint.text_encoder_config,
        load_pretrained_backbone_weights=False,
    )
    for block in model.blocks:
        for name in PROJECTIONS:
            block.get_submodule(name).register_parameter("weight", None)
    model.load_state_dict(state, assign=True)
    model = move_module(model, device=device, dtype=torch.half).eval()
    with torch.cuda.device(device):
        model.prepare(load_projections(model, packed, precision))
    return model


def decoder_layers(decoder):
    from .plan import SnakeResidual

    for name, layer in decoder.named_modules():
        if isinstance(layer, SnakeResidual):
            for idx in (1, 3):
                yield f"{name}.{idx}", layer.block[idx]


def load_codec(cls, path, precision, device, *, decoder_fp32_accum=True):
    from .plan import prepare_codec

    with safe_open(path, framework="pt") as f:
        metadata = f.metadata() or {}
        check_header(metadata, "codec", precision)
        model = cls(**json.loads(metadata["kwargs"])).eval()
        prepare_codec(model, decoder_fp32_accum=decoder_fp32_accum)
        model.half()
        state = {key: f.get_tensor(key) for key in f.keys()}
    if metadata.get("decoder_output") == "mono":
        # DACVAE's forward_no_conv uses pre[:-1] for the Irodori output head.
        wm = model.decoder.wm_model
        wm.encoder_block.pre[-1] = torch.nn.Identity()
        wm.encoder_block.post = torch.nn.Identity()
        wm.msg_processor = None
        wm.decoder_block = torch.nn.Identity()
    # Copy into the channels-last layouts installed by prepare_codec.
    model.load_state_dict(state)
    return model.to(device)
