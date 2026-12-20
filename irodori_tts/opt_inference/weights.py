"""Direct loading of complete, versioned model and codec safetensors."""

import json
from math import ceil

import torch
from safetensors import safe_open

from ..checkpoint import read_export_header, read_v5_model_config, split_export_config
from ..devices import OPT_PRECISIONS, move_module, resolve_runtime_dtype

FORMAT = "irodori-optimized-v2"
PREFIX = "_packed."
BACKBONES = ("text", "caption")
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
    storage = torch.uint8 if dtype in (torch.float8_e4m3fn, torch.float8_e8m0fnu) else dtype
    if value is None or value.shape != shape or value.dtype != storage or not value.is_contiguous():
        raise ValueError(f"Invalid or missing packed tensor {key}, expected {shape} {storage}")
    return value.view(dtype).to(device)


def _basis(state, key, channels, device):
    smooth = _take(state, key + "smooth", (channels,), torch.half, device, True)
    perm = _take(state, key + "perm", (channels,), torch.int32, "cpu", True)
    if perm is not None:
        if not torch.equal(perm.sort().values, torch.arange(channels)):
            raise ValueError(f"Invalid permutation for {key}")
        perm = perm.to(device)
    rotation = _take(state, key + "rotation", (channels // 32, 32, 32), torch.half, device, True)
    if smooth is not None and rotation is not None:
        raise ValueError(f"Rotation already includes channel smoothing for {key}")
    return smooth, perm, rotation


def load_projections(model, state, precision):
    if precision == "w4a8":
        from .kernels.sm12x.mxfp4 import MXFP4

    device = model.device
    weights = []
    for i, block in enumerate(model.blocks):
        dim, hidden = block.attention.wq.in_features, block.mlp.w1.out_features
        layer = []
        for j, (n, k) in enumerate(((4 * dim, dim), (dim, dim), (2 * hidden, dim), (dim, hidden))):
            key = f"{PREFIX}{i}.{j}."
            if precision == "fp16":
                layer.append(_take(state, key + "weight", (n, k), torch.half, device))
                continue
            scales = _take(
                state,
                key + "scales",
                (ceil(n / 128) * ceil(k / 128) * 512,),
                torch.float8_e8m0fnu,
                device,
            )
            if precision == "mxfp8":
                codes = _take(state, key + "codes", (n, k), torch.float8_e4m3fn, device)
                smooth = _take(state, key + "smooth", (k,), torch.half, device, True)
                layer.append((codes, scales) if smooth is None else (codes, scales, smooth))
            else:
                codes = _take(state, key + "codes", (n, ceil(k / 128) * 64), torch.uint8, device)
                smooth, perm, rotation = _basis(state, key, k, device)
                width = 1
                if perm is not None:
                    for size in (8, 4):
                        groups = perm.cpu().view(-1, size)
                        if torch.equal(groups, (groups[:, :1] // size) * size + torch.arange(size)):
                            width = size
                            break
                layer.append(MXFP4(codes, scales, smooth, perm, rotation, width))
        weights.append(tuple(layer))
    if state:
        raise ValueError(f"Unexpected projection {next(iter(state))}")
    return weights


def backbone_layers(model, kind):
    prefix = f"pretrained_{kind}_backbone.backbone"
    for name, layer in model.get_submodule(prefix).named_modules():
        if isinstance(layer, (torch.nn.Linear, torch.nn.Embedding)):
            yield f"{prefix}.{name}", layer


def backbone_precision(kind, name, precision):
    # Keeping the caption MLP output in MXFP8 reduces error in both the voice
    # and style projections and speeds up the 3072-channel reduction.
    if precision == "w4a8" and kind == "caption" and name.endswith(".mlp.Wo"):
        return "mxfp8"
    return precision


def _load_backbones(model, state, precision, overrides, device):
    for kind in BACKBONES:
        mode = overrides.get(f"{kind}_backbone_checkpoint", precision)
        if mode == "fp16":
            continue
        resolve_runtime_dtype(precision=mode, device=device)
        from .backbone import PackedEmbedding, PackedLinear, WeightOnlyLinear

        layers = list(backbone_layers(model, kind))
        if kind == "text" and mode == "w4a8":
            # A W4A8 denoiser can carry either text format. The token table fixes
            # the packing width for every projection, including component overrides.
            for name, layer in layers:
                if isinstance(layer, torch.nn.Embedding):
                    codes = state.get(name + ".codes")
                    if codes is not None and codes.shape == layer.weight.shape:
                        mode = "mxfp8"
                    break
        for name, layer in layers:
            n, k = layer.weight.shape
            mx4 = backbone_precision(kind, name, mode) == "w4a8"
            dtype = torch.uint8 if mx4 else torch.float8_e4m3fn
            codes = _take(state, name + ".codes", (n, k // 2 if mx4 else k), dtype, device)
            if isinstance(layer, torch.nn.Embedding):
                scales = _take(state, name + ".scales", (n, k // 32), torch.uint8, device)
                packed = PackedEmbedding(codes, scales)
            elif mx4 and kind == "text" and name + ".w4a16_scales" in state:
                scales = _take(state, name + ".w4a16_scales", (n, k // 32), torch.uint8, device)
                smooth = _take(state, name + ".smooth", (k,), torch.half, device)
                packed = WeightOnlyLinear(codes, scales, smooth)
            else:
                scales = _take(
                    state,
                    name + ".scales",
                    (ceil(n / 128) * ceil(k / 128) * 512,),
                    torch.float8_e8m0fnu,
                    device,
                )
                smooth = _take(state, name + ".smooth", (k,), torch.half, device)
                packed = PackedLinear(codes, scales, smooth)
            model.set_submodule(name, packed)


def _packed_linear(state, key, n, k, device, mode):
    from .backbone import PackedLinear

    data = state.get(key + ".codes")
    mx4 = mode == "w4a8" and data is not None and data.shape == (n, k // 2)
    dtype = torch.uint8 if mx4 else torch.float8_e4m3fn
    codes = _take(state, key + ".codes", (n, k // 2 if mx4 else k), dtype, device)
    scales = _take(
        state, key + ".scales", (ceil(n / 128) * ceil(k / 128) * 512,), torch.float8_e8m0fnu, device
    )
    smooth = _take(state, key + ".smooth", (k,), torch.half, device)
    return PackedLinear(codes, scales, smooth)


def _load_conditioning(model, state, precision, modes, device):
    from ..conditions import CONDITION_NAMES

    def mode_for(key):
        mode = modes.get(key + "_checkpoint", precision)
        if mode not in ("mxfp8", "w4a8"):
            raise ValueError(f"Unexpected packed {key} for {mode}")
        resolve_runtime_dtype(precision=mode, device=device)
        return mode

    if "context_kv.text.codes" in state:
        mode = mode_for("context_kv")
        model.context_kv = torch.nn.ModuleDict()
        for name in (*CONDITION_NAMES, "latent"):
            layer = getattr(model.blocks[0].attention, "wk_" + name)
            n, k = layer.weight.shape
            model.context_kv[name] = _packed_linear(
                state, "context_kv." + name, 2 * len(model.blocks) * n, k, device, mode
            )
            for block in model.blocks:
                for op in ("wk_", "wv_"):
                    getattr(block.attention, op + name).register_parameter("weight", None)

    for name in ("speaker_encoder", "prefix_encoder"):
        for i, block in enumerate(getattr(model, name).blocks):
            if f"{name}.blocks.{i}.qkv.codes" not in state:
                continue
            mode = mode_for(name)
            d, hidden = block.mlp.w2.weight.shape
            padded = ceil(hidden / 128) * 128
            shapes = {"qkv": (4 * d, d), "out": (d, d), "up": (2 * padded, d), "down": (d, padded)}
            block.packed = torch.nn.ModuleDict(
                {
                    op: _packed_linear(state, f"{name}.blocks.{i}.{op}", n, k, device, mode)
                    for op, (n, k) in shapes.items()
                }
            )
            for op in PROJECTIONS:
                block.get_submodule(op).register_parameter("weight", None)


def _part(key):
    module = key.partition(".")[0]
    if module == "blocks" and (".attention.wk_" in key or ".attention.wv_" in key):
        return "context_kv_checkpoint"
    if module == "encoder" or key.startswith("quantizer.in_proj."):
        return "codec_encoder_checkpoint"
    if module.startswith("pretrained_"):
        module = module.removeprefix("pretrained_")
    return module + "_checkpoint"


def _replace_parts(state, path, parts, component):
    """Map only the requested tensors from a complete compatible export."""
    expected = {k for k in state if _part(k) in parts}
    absent = set(parts) - {_part(k) for k in expected}
    if absent:
        raise ValueError(f"Missing base components {sorted(absent)}")
    with safe_open(path, framework="pt") as f:
        metadata = f.metadata() or {}
        precision = metadata.get("precision")
        if precision not in OPT_PRECISIONS:
            raise ValueError(f"Component overrides require an optimized {component} export")
        check_header(metadata, component, precision)
        # Dense and packed layouts are checked against the selected modules at load.
        changing = {f"{kind}_backbone_checkpoint" for kind in BACKBONES}
        changing.update(
            ("context_kv_checkpoint", "prefix_encoder_checkpoint", "speaker_encoder_checkpoint")
        )
        donor = {k for k in f.keys() if _part(k) in parts}
        if {_part(k) for k in donor} != parts or any(
            _part(k) not in changing for k in expected ^ donor
        ):
            raise ValueError(f"Incompatible {component} tensor names in {path}")
        for key in expected - donor:
            del state[key]
        for key in donor:
            tensor = f.get_tensor(key)
            if key in expected and (
                tensor.dtype != state[key].dtype
                or (tensor.shape != state[key].shape and not key.endswith(".codes"))
            ):
                raise ValueError(f"Incompatible {key} in {path}")
            state[key] = tensor
        return precision


def replace_model_parts(checkpoint, overrides):
    by_file = {}
    precisions = {}
    for field, path in overrides.items():
        by_file.setdefault(path, set()).add(field)
    for path, parts in by_file.items():
        _, config, backbone = read_export_header(path)
        model_config, _ = split_export_config(config)
        if model_config != checkpoint.model_config or backbone != checkpoint.text_encoder_config:
            raise ValueError(f"Incompatible model or backbone configuration in {path}")
        precision = _replace_parts(checkpoint.state, path, parts, "model")
        precisions.update(dict.fromkeys(parts, precision))
    return precisions


def load_model(checkpoint, precision, device, *, attention_precision="int8", overrides=None):
    from .model import OptimizedModel

    modes = replace_model_parts(checkpoint, overrides or {})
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
    _load_backbones(model, state, precision, modes, device)
    _load_conditioning(model, state, precision, modes, device)
    model.load_state_dict(state, assign=True)
    model = move_module(model, device=device, dtype=torch.half).eval()
    with torch.cuda.device(device):
        model.prepare(
            precision,
            load_projections(model, packed, precision),
            attention_precision=attention_precision,
        )
    return model


def decoder_layers(decoder):
    from .plan import SnakeResidual

    for name, layer in decoder.named_modules():
        if isinstance(layer, SnakeResidual):
            for idx in (1, 3):
                yield f"{name}.{idx}", layer.block[idx]


def _load_synthesis(model, state, precision):
    for i in range(3):
        key = f"decoder.model.{i}" + (".block.1" if i else "")
        if key + ".codes" not in state:
            continue
        layer = model.get_submodule(key)
        n = layer.channels * layer.taps
        k = layer.weight.shape[0 if i else 1]
        if (i and not layer.fast_upsample) or (not i and (n, k) != (10752, 1024)):
            raise ValueError(f"Unsupported packed decoder filter {key}")
        packed = _packed_linear(state, key, n, k, "cpu", precision)
        layer.register_parameter("weight", None)
        layer.register_buffer("mx_data", packed.packed[0], persistent=False)
        layer.register_buffer("mx_scale", packed.packed[1], persistent=False)
        layer.smooth = packed.packed[2]
        layer.b12x = packed.b12x
        for name, size in (("center", k), ("restore", n)):
            tensor = _take(state, key + "." + name, (size,), torch.half, "cpu")
            layer.register_buffer(name, tensor, persistent=False)


def load_codec(cls, path, precision, device, *, decoder_fp32_accum=True, encoder_checkpoint=None):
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
    if encoder_checkpoint:
        from ..checkpoint import read_safetensors_metadata

        donor = read_safetensors_metadata(encoder_checkpoint)
        if json.loads(donor.get("kwargs", "null")) != json.loads(metadata["kwargs"]):
            raise ValueError(f"Incompatible codec configuration in {encoder_checkpoint}")
        _replace_parts(state, encoder_checkpoint, {"codec_encoder_checkpoint"}, "codec")
    if precision != "fp16":
        _load_synthesis(model, state, precision)
        for name, layer in decoder_layers(model.decoder):
            c, taps = layer.channels, layer.taps
            key = PREFIX + name + "."
            layer.register_parameter("weight", None)
            if precision == "mxfp8":
                layer.smooth = _take(state, key + "smooth", (c,), torch.half, "cpu")
                codes = _take(
                    state, key + "codes", (c, c * taps // 32, 32), torch.float8_e4m3fn, "cpu"
                )
                scales = _take(state, key + "scales", (c * taps // 32, c), torch.uint8, "cpu")
            else:
                layer.smooth, perm, rotation = _basis(state, key, c, "cpu")
                layer.register_buffer("mx_perm", perm, persistent=False)
                layer.register_buffer("mx_rotation", rotation, persistent=False)
                codes = _take(
                    state, key + "codes", (c, ceil(c * taps / 128) * 64), torch.uint8, "cpu"
                )
                scales = _take(
                    state,
                    key + "scales",
                    (ceil(c / 128) * ceil(c * taps / 128) * 512,),
                    torch.float8_e8m0fnu,
                    "cpu",
                )
            layer.register_buffer("mx_data", codes, persistent=False)
            layer.register_buffer("mx_scale", scales, persistent=False)
            layer.register_buffer(
                "mean_weight",
                _take(state, key + "mean", (taps * c, c), torch.half, "cpu"),
                persistent=False,
            )
    # Copy into the channels-last layouts installed by prepare_codec.
    model.load_state_dict(state)
    return model.to(device)
