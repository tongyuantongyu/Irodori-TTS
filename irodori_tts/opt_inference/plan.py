"""Inference-only execution plan for v5 Small on CUDA."""

import importlib.util
import math
from collections import OrderedDict
from dataclasses import replace

import torch
import torch.nn.functional as F

from ..config import SamplingConfig
from .kernels.core import (
    decoder_conv,
    latent_attention,
    phase,
    upsample,
)
from .kernels.fp16 import attention as fp16_attention
from .kernels.fp16 import norm as fp16_norm
from .kernels.fp16 import project as fp16_project
from .kernels.fp16 import qk, snake


def project(x, weight, glu=False, gate=None, half_accum=False, b12x=False):
    if isinstance(weight, torch.Tensor):
        return fp16_project(x, weight, glu, gate, half_accum)
    from .kernels.sm12x.mxfp8 import project as scaled_project

    return scaled_project(x, weight, glu, gate, b12x)


def norm(x, w, eps, *, mx_weight=None, **kwargs):
    if mx_weight is None:
        return fp16_norm(x, w, eps, **kwargs)
    from .kernels.sm12x.fused import norm as packed_norm

    return packed_norm(x, w, eps, mx_weight=mx_weight, **kwargs)


def gated_attention(q, k, v, mask, combined, *, mx_weight=None):
    if mx_weight is None:
        return fp16_attention(q, k, v, mask, combined)
    from .kernels.sm12x.fused import gated_attention as packed_attention

    return packed_attention(q, k, v, mask, combined[..., 3840:], mx_weight=mx_weight)


def capture(fn, args, stream, pool=None):
    """Capture on the plan's stream without flushing allocations of other live graphs."""
    current = torch.cuda.current_stream(stream.device)
    stream.wait_stream(current)
    with torch.cuda.stream(stream):
        fn(*args)
    current.wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    stream.synchronize()
    with torch.cuda.stream(stream):
        graph.capture_begin(pool=pool, check_input_liveness=True)
        try:
            output = fn(*args)
        finally:
            graph.capture_end()
    return graph, output


def encode_tokens(module, ids, mask):
    n = ids.size(1)
    width = math.ceil(n / 32) * 32
    if not module.capture_tokens:
        pad = (0, width - n)
        return modernbert(module.backbone, F.pad(ids, pad), F.pad(mask, pad))[:, :n]
    key = (ids.size(0), width)
    cached = module.token_graphs.pop(key, None)
    if cached is None:
        static_ids = ids.new_zeros(key)
        static_mask = mask.new_ones(key)
        graph, output = capture(
            modernbert,
            (module.backbone, static_ids, static_mask),
            module.capture_stream,
            module.graph_pool,
        )
    else:
        static_ids, static_mask, graph, output = cached
    module.token_graphs[key] = (static_ids, static_mask, graph, output)
    if len(module.token_graphs) > 2:
        module.token_graphs.popitem(last=False)
    static_ids[:, :n].copy_(ids)
    static_mask.zero_()
    static_mask[:, :n].copy_(mask)
    graph.replay()
    return output[:, :n].clone()


def modernbert(backbone, ids, mask):
    # Split-half RoPE here differs from the interleaved DiT convention.
    x = backbone.embeddings(input_ids=ids)
    positions = torch.arange(ids.size(1), device=ids.device)
    distance = (positions[:, None] - positions).abs()
    allowed = mask[:, None, None, :]
    masks = {
        "full_attention": allowed,
        "sliding_attention": allowed & (distance <= backbone.config.sliding_window),
    }
    factors = {
        kind: phase(positions, params["rope_theta"])
        for kind, params in backbone.config.rope_parameters.items()
    }

    def rope(t, c, s):
        lo, hi = t.chunk(2, -1)
        return torch.cat((lo * c - hi * s, lo * s + hi * c), -1).transpose(1, 2)

    for layer in backbone.layers:
        a = layer.attn
        q, k, v = a.Wqkv(layer.attn_norm(x)).view(*ids.shape, 3, -1, 64).unbind(2)
        c, s = factors[layer.attention_type]
        y = F.scaled_dot_product_attention(
            rope(q, c, s), rope(k, c, s), v.transpose(1, 2), attn_mask=masks[layer.attention_type]
        )
        x = x + a.Wo(y.transpose(1, 2).reshape_as(x))
        x = x + layer.mlp(layer.mlp_norm(x))
    return backbone.final_norm(x) * mask.unsqueeze(-1)


def schedule(steps, mode, sway, initial):
    mode = mode.strip().lower()
    if mode not in ("linear", "sway") or not math.isfinite(sway):
        raise ValueError("Invalid t_schedule_mode or sway_coeff")
    times = []
    for i in range(steps + 1):
        u = i / steps
        if mode == "sway":
            u += sway * (math.cos(math.pi * 0.5 * u) + u - 1)
        times.append(initial * (1 - min(1.0, max(0.0, u))))
    if any(x <= y for x, y in zip(times, times[1:], strict=False)):
        raise ValueError("t_schedule must be strictly decreasing; adjust num_steps or sway_coeff.")
    return times


def modulation(model, times):
    # Every CFG branch shares the same time. Batch all steps through each low-rank
    # projection once. Form phases from scalar times before rounding to half.
    freqs = [1000 * 10000 ** (-i / 256) for i in range(256)]
    embed = torch.tensor(
        [[func(t * f) for func in (math.cos, math.sin) for f in freqs] for t in times],
        dtype=torch.half,
        device=model.device,
    )
    cond = model.cond_module(embed)
    parts = cond.chunk(3, -1)
    inputs = F.silu(cond).chunk(3, -1)
    mods = []
    for block in model.blocks:
        for layer in (block.attention_adaln, block.mlp_adaln):
            shift = layer.shift_up(layer.shift_down(inputs[0])) + parts[0]
            scale = layer.scale_up(layer.scale_down(inputs[1])) + parts[1]
            gate = layer.gate_up(layer.gate_down(inputs[2])) + parts[2]
            mods.append(torch.stack((shift, 1 + scale, gate.tanh()), 1))
    return torch.stack(mods, 1)


class LatentPlan:
    """Fused projections and replay buffers for one immutable latent encoder."""

    def __init__(self, stream, pool=None):
        self.stream = stream
        self.graph_pool = pool
        self.graphs = OrderedDict()
        self.weights = None
        self.b12x = False
        self.use_graph = False

    @staticmethod
    def pack_block(block):
        if hasattr(block, "packed"):
            return tuple(block.packed[name].packed for name in ("qkv", "out", "up", "down"))
        a, mlp = block.attention, block.mlp
        qkv = torch.cat([layer.weight for layer in (a.wq, a.wk, a.wv, a.gate)])
        return qkv, a.wo.weight, torch.cat((mlp.w1.weight, mlp.w3.weight)), mlp.w2.weight

    def run(self, encoder, latent, mask):
        factors = phase(torch.arange(latent.size(1), device=latent.device))
        x = encoder.in_proj(latent.masked_fill(~mask[..., None], 0)) / 6.0
        residual = None
        for block, (qkv, out, up, down) in zip(encoder.blocks, self.weights, strict=True):
            packed = not isinstance(qkv, torch.Tensor)
            b12x = self.b12x
            ln = block.attention_norm
            h = norm(x, ln.weight, ln.eps, residual=residual, mx_weight=qkv if packed else None)
            if residual is None:
                residual = x
            combined = project(h, qkv, b12x=b12x)
            y = latent_attention(
                combined, block.attention, factors, mask, mx_weight=out if packed else None
            )
            ln = block.mlp_norm
            h = norm(
                project(y, out, b12x=b12x),
                ln.weight,
                ln.eps,
                residual=residual,
                mx_weight=up if packed else None,
            )
            x = project(project(h, up, b12x=b12x), down, glu=True, b12x=b12x)
        # Only attention mixes positions and it excludes masked keys at every layer.
        return (residual + x).masked_fill(~mask[..., None], 0)

    def __call__(self, encoder, latent, mask):
        if self.weights is None:
            self.weights = [self.pack_block(block) for block in encoder.blocks]
            self.b12x = any(hasattr(block, "packed") for block in encoder.blocks) and has_b12x()
        b, t, channels = latent.shape
        width = math.ceil(t / 32) * 32
        if not self.use_graph:
            # Match the graph's projection shapes and attention tile boundaries.
            if width > t:
                latent = F.pad(latent, (0, 0, 0, width - t))
                mask = F.pad(mask, (0, width - t))
            return self.run(encoder, latent, mask.contiguous())[:, :t].contiguous()
        key = (b, width)
        entry = self.graphs.pop(key, None)
        if entry is None:
            buf = latent.new_zeros(b, width, channels)
            valid = mask.new_ones(b, width)
            graph, output = capture(self.run, (encoder, buf, valid), self.stream, self.graph_pool)
            entry = buf, valid, graph, output
        self.graphs[key] = entry
        if len(self.graphs) > 2:
            self.graphs.popitem(last=False)
        buf, valid, graph, output = entry
        buf[:, :t].copy_(latent)
        valid[:, :t].copy_(mask)
        valid[:, t:].zero_()
        graph.replay()
        return output[:, :t].clone()


def validate_model(model):
    cfg = model.cfg
    if (
        cfg.model_dim,
        cfg.num_heads,
        cfg.timestep_embed_dim,
        cfg.flow_parameterization,
        cfg.text_tokenizer_repo,
    ) != (1280, 20, 512, "rf_velocity", "sbintuitions/modernbert-ja-310m") or (
        model.speaker_encoder.head_dim != 64
        or model.prefix_encoder.head_dim != 64
        or len(model.blocks) != 12
        or model.blocks[0].mlp.w1.out_features != 3680
    ):
        raise ValueError("The optimized backend requires Irodori-TTS-v5-Small RF weights")


def has_b12x():
    return (
        int(torch.version.cuda.split(".")[0]) >= 13
        and importlib.util.find_spec("cutlass") is not None
        and importlib.util.find_spec("tvm_ffi") is not None
    )


class Plan:
    """Packed projections and bounded replay caches for a single immutable model."""

    mx_attention_layers = 0
    bucket_velocity = True
    graph_limit = 16
    target_kv_limit = 384 * 2**20

    @torch.no_grad()
    def __init__(self, model, precision, weights, *, attention_precision="int8"):
        validate_model(model)
        quantize = precision in ("mxfp8", "w4a8")
        self.weights = weights
        self.mxfp8 = quantize
        self.b12x = precision == "mxfp8" and has_b12x()
        self.attention_precision = attention_precision
        if quantize and attention_precision != "fp16":
            # The final two blocks are sensitive to rounding of the attention scores.
            self.mx_attention_layers = len(model.blocks) - 2
        self.capture_stream = torch.cuda.Stream(device=model.device)
        # Replays are serialized. Consume or copy every output before another
        # graph reuses the intermediate allocations in this model's pool.
        self.graph_pool = torch.cuda.graph_pool_handle()
        self.graphs = OrderedDict()
        self.context_graphs = OrderedDict()
        self.times = None

    def modulation(self, model, times):
        if self.times != times:
            self.mods = modulation(model, times)
            self.times = times
        return self.mods

    def shared_context(self, model, cond):
        """Replay mask-independent projections, refreshing every state for this request."""
        fields = ("text", "speaker", "voice", "style", "prefix", "prefix_positions")
        inputs = [getattr(cond, field) for field in fields]
        lengths = [x.size(1) for x in inputs]
        widths = tuple(n if n <= 2 else math.ceil(n / 32) * 32 for n in lengths)
        entry = self.context_graphs.pop(widths, None)
        if entry is None:
            static = [x.new_zeros(1, w, *x.shape[2:]) for x, w in zip(inputs, widths, strict=True)]
            states = replace(cond, **dict(zip(fields, static, strict=True)))
            graph, output = capture(
                model.project_context, (states,), self.capture_stream, self.graph_pool
            )
            entry = static, graph, output
        self.context_graphs[widths] = entry
        if len(self.context_graphs) > 2:
            self.context_graphs.popitem(last=False)
        static, graph, output = entry
        for dst, src in zip(static, inputs, strict=True):
            dst[:, : src.size(1)].copy_(src)
        graph.replay()
        # Context projections are token-wise. Exclude padding before CFG broadcast.
        return [
            tuple(
                torch.cat([x[:, :n] for x, n in zip(layer[i::2], lengths[:-1], strict=True)], 1)
                for i in (0, 1)
            )
            for layer in output
        ]

    def velocity(self, model, x, mods, cond, mask, cache):
        if cache is None:
            cache = model.project_context(cond)
        allowed = self.allowed(cond, mask)
        padding = (-(allowed.size(1) - x.size(1))) % 64
        if padding:
            allowed = F.pad(allowed, (0, padding))
            zero = x.new_zeros(x.size(0), padding, 20, 64)
            cache = [(*layer, zero, zero) for layer in cache]
        return self.run(model, x, mods, cond.target_start, allowed, cache)

    @staticmethod
    def allowed(cond, mask):
        return torch.cat(
            (
                mask,
                cond.text_mask,
                cond.speaker_mask,
                cond.voice_mask,
                cond.style_mask,
                cond.prefix_mask,
            ),
            1,
        )

    def run(self, model, x, mods, start, allowed, cache, buffered=False, frames=None):
        """Fuse each gated residual into the following norm, updating residual in place."""
        mask = allowed[:, : x.size(1)]
        if self.mx_attention_layers:
            from .kernels.sm12x.mx_attention import attention as scaled_attention

        bounds = {} if frames is None else {"frames": frames}
        x = model.in_proj(x)
        eps = model.cfg.norm_eps
        residual = gate = None
        for i, (block, weights, kv) in enumerate(
            zip(model.blocks, self.weights, cache, strict=True)
        ):
            qkv, out, up, down = weights
            am, mm = mods[2 * i], mods[2 * i + 1]
            h = norm(
                x,
                am,
                eps,
                mod=True,
                residual=residual,
                gate=gate,
                mx_weight=qkv if self.mxfp8 else None,
            )
            if residual is None:
                residual = x
            combined = project(h, qkv, half_accum=True, b12x=self.b12x)
            if i < self.mx_attention_layers:
                y = scaled_attention(
                    combined,
                    block.attention,
                    start,
                    allowed,
                    kv,
                    out,
                    qk_precision=self.attention_precision,
                    **bounds,
                )
            else:
                q, k = qk(combined, block.attention, start, kv if buffered else None, **bounds)
                if buffered:
                    v = kv[1]
                else:
                    v = combined[..., 2560:3840].view_as(q)
                    k = torch.cat((k, *kv[::2]), 1)
                    v = torch.cat((v, *kv[1::2]), 1)
                y = gated_attention(
                    q,
                    k,
                    v,
                    allowed,
                    combined,
                    mx_weight=out if self.mxfp8 else None,
                )
            attention = project(y, out, half_accum=True, b12x=self.b12x)
            h = norm(
                attention,
                mm,
                eps,
                mod=True,
                residual=residual,
                gate=am[2],
                mx_weight=up if self.mxfp8 else None,
            )
            x = project(h, up, half_accum=True, b12x=self.b12x)
            x = project(x, down, glu=True, half_accum=True, b12x=self.b12x)
            gate = mm[2]
        h = norm(x, model.out_norm.weight, eps, residual=residual, gate=gate)
        return model.out_proj(h) * mask[:, :, None]

    def velocity_shape(self, model, x, context):
        """Round target and context independently for reusable K/V buffers."""
        b, t, _ = x.shape
        padded = math.ceil(t / 32) * 32 if self.bucket_velocity else t
        layers = len(model.blocks) - self.mx_attention_layers
        # Concatenated K/V must have the exact target width. Only in-place K/V
        # buffers support a context offset that changes between replays.
        buffered = 2 * layers * b * padded * 1280 * x.element_size() <= self.target_kv_limit
        if not buffered or not self.bucket_velocity:
            return t, math.ceil((t + context) / 32) * 32 - t, buffered
        return padded, math.ceil(context / 32) * 32, True

    def _velocity_buffers(self, slot, x, mods, target, width, lengths):
        # Only one shape per slot is active during a request. Cached captures
        # hold their backing storage alive until the last such graph is evicted.
        keys = [key for key in self.graphs if key[0] == slot]
        if keys:
            buffers = self.graphs[keys[0]].buffers
            if buffers.fits(x, mods, target, width, lengths):
                return buffers
            # A captured address cannot move. Release only the affected slot.
            for key in keys:
                del self.graphs[key]
            del buffers
        return VelocityBuffers(self, x, mods, target, width, lengths)

    def graph_evaluator(self, model, bundles, context, *, borrow_output=False):
        # InferenceRuntime serializes synthesis. Refresh all condition inputs once per
        # branch per request, including for a graph captured for a different prompt.
        active = {}

        def evaluate(name, x, mods, mask):
            if name not in active:
                cond = bundles[name]
                allowed = self.allowed(cond, mask)
                t = x.size(1)
                target, width, buffered = self.velocity_shape(model, x, allowed.size(1) - t)
                # Branches can alternate within a request. Give each a distinct
                # slot even when their masks and K/V have the same shape.
                slot = len(active)
                key = (slot, x.size(0), target, width, buffered, self.bucket_velocity)
                entry = self.graphs.pop(key, None)
                if entry is None:
                    entry = VelocityGraph(self, model, slot, x, mods, target, width, buffered)
                self.graphs[key] = active[name] = entry
                if len(self.graphs) > self.graph_limit:
                    self.graphs.popitem(last=False)
                entry.condition(cond.target_start, allowed, context[name], t)
            output = active[name].replay(self, model, x, mods)
            return output if borrow_output else output.clone()

        return evaluate


class VelocityBuffers:
    """Stable storage for the shapes used by one guidance branch at a time."""

    def __init__(self, plan, x, mods, t, width, lengths):
        b = x.size(0)
        # Reserve a minute of target positions when the FP16 buffer budget
        # permits. Larger batches and longer contexts can grow on demand.
        capacity = max(t, math.ceil(SamplingConfig.max_clip_frames / 32) * 32)
        context = max(width, 128)
        target_layers = sum(n > width for n in lengths)
        row_bytes = 2 * 1280 * x.element_size()
        rows = b * (len(lengths) * context + target_layers * capacity)
        required = b * sum(lengths)
        rows = max(required, min(rows, plan.target_kv_limit // row_bytes))
        self.kv = x.new_empty(2, rows, 20, 64)
        self.x = x.new_empty(b * capacity, x.size(2))
        self.mods = torch.empty_like(mods)
        self.start = x.new_empty(b, dtype=torch.long)
        self.frames = x.new_empty(1, dtype=torch.long)
        self.allowed = x.new_empty(b * (capacity + context), dtype=torch.bool)

    def fits(self, x, mods, t, width, lengths):
        b = x.size(0)
        return (
            self.start.numel() >= b
            and self.x.size(0) >= b * t
            and self.allowed.numel() >= b * (t + width)
            and self.kv.size(1) >= b * sum(lengths)
            and self.mods.shape == mods.shape
        )


class VelocityGraph:
    def __init__(self, plan, model, slot, x, mods, t, width, buffered):
        b = x.size(0)
        # MXFP8 packs target keys and values directly from the QKV projection.
        lengths = [
            t + width if buffered and i >= plan.mx_attention_layers else width
            for i in range(len(model.blocks))
        ]
        buf = plan._velocity_buffers(slot, x, mods, t, width, lengths)
        self.buffers = buf
        self.x = buf.x[: b * t].view(b, t, x.size(2))
        self.frames = buf.frames if buffered and plan.bucket_velocity else None
        self.mods = buf.mods
        self.start = buf.start[:b]
        self.allowed = buf.allowed[: b * (t + width)].view(b, t + width)
        self.buffered = buffered
        self.kv = []
        offset = 0
        for n in lengths:
            end = offset + b * n
            pair = buf.kv[:, offset:end].view(2, b, n, 20, 64)
            self.kv.append(pair.unbind(0))
            offset = end
        self.graph = None

    def condition(self, start, allowed, cache, t):
        # Keep [target, context, padding] contiguous so MXFP8 V blocks and
        # attention reductions retain their boundaries at the actual length.
        if self.frames is not None:
            self.frames.fill_(t)
        self.x[:, t:].zero_()
        self.start.copy_(start)
        self.allowed.zero_()
        self.allowed[:, : allowed.size(1)].copy_(allowed)
        width = allowed.size(1) - t
        for (k, v), layer in zip(self.kv, cache, strict=True):
            if k.size(1) == self.allowed.size(1):
                k, v = k[:, t:], v[:, t:]
            # Padded values may belong to a different request. Clear them even
            # though the corresponding positions have zero attention weight.
            k[:, width:].zero_()
            v[:, width:].zero_()
            if len(layer) == 2:
                k[:, :width].copy_(layer[0])
                v[:, :width].copy_(layer[1])
            else:
                torch.cat(layer[::2], 1, out=k[:, :width])
                torch.cat(layer[1::2], 1, out=v[:, :width])

    def replay(self, plan, model, x, mods):
        self.x[:, : x.size(1)].copy_(x)
        self.mods.copy_(mods)
        if self.graph is None:
            args = (
                model,
                self.x,
                self.mods,
                self.start,
                self.allowed,
                self.kv,
                self.buffered,
                self.frames,
            )
            self.graph, self.output = capture(plan.run, args, plan.capture_stream, plan.graph_pool)
        self.graph.replay()
        return self.output[:, : x.size(1)]


class ChannelsLastConv(torch.nn.Module):
    """Keep time-major DACVAE activations across cuDNN and Triton operations."""

    def __init__(self, layer, *, fast_decoder=False, decoder_fp32_accum=True):
        super().__init__()
        self.weight = torch.nn.Parameter(
            layer.weight.detach().unsqueeze(2).contiguous(memory_format=torch.channels_last),
            requires_grad=False,
        )
        self.bias = layer.bias
        self.register_buffer("smooth", None, persistent=False)
        self.transpose = isinstance(layer, torch.nn.ConvTranspose1d)
        self.channels = layer.out_channels
        self.taps = layer.kernel_size[0]
        self.kwargs = {
            "stride": (1, *layer.stride),
            "padding": (0, *layer.padding),
            "dilation": (1, *layer.dilation),
            "groups": layer.groups,
        }
        if self.transpose:
            self.kwargs["output_padding"] = (0, *layer.output_padding)
        stride = layer.stride[0]
        c = layer.out_channels
        self.fast_upsample = (
            fast_decoder
            and self.transpose
            and (c, stride) in ((768, 12), (384, 10), (192, 8), (96, 2))
            and layer.in_channels == 2 * c
            and layer.groups == 1
            and layer.kernel_size == (2 * stride,)
            and layer.padding == (stride // 2,)
            and layer.output_padding == (0,)
            and layer.dilation == (1,)
            and self.bias is not None
            and self.bias.is_contiguous()
        )
        self.wide_upsample = c == 96 or decoder_fp32_accum

    def forward(self, x, *, bias=True):
        if hasattr(self, "restore"):
            from .kernels.sm12x.mx_synthesis import synthesis

            return synthesis(x, self, bias=bias)
        if (
            self.fast_upsample
            and bias
            and x.is_cuda
            and x.dtype == self.weight.dtype == self.bias.dtype == torch.half
            and x.device == self.weight.device == self.bias.device
            and x.size(1) == self.weight.size(0)
            and x.transpose(1, 2).is_contiguous()
            and self.weight.is_contiguous(memory_format=torch.channels_last)
            and 0 < x.numel() * (self.kwargs["stride"][1] // 2) < 2**31
            and x.size(0) <= 65535
        ):
            return upsample(x, self.weight, self.bias, self.wide_upsample)
        fn = F.conv_transpose2d if self.transpose else F.conv2d
        return fn(x.unsqueeze(2), self.weight, self.bias if bias else None, **self.kwargs).squeeze(
            2
        )


class Snake(torch.nn.Module):
    def __init__(self, layer):
        super().__init__()
        self.alpha = layer.alpha

    def forward(self, x):
        return snake(x, self.alpha)


class SnakeResidual(torch.nn.Module):
    """Fold each convolution bias into the next activation or shortcut addition."""

    def __init__(self, block, *, fast_decoder=False, decoder_fp32_accum=True):
        super().__init__()
        self.block = block
        _, conv, second, out = block
        c = conv.weight.shape[0]
        self.dilation = conv.kwargs["dilation"][1]
        self.wide = c == 96 and decoder_fp32_accum
        self.fused_decoder = (
            fast_decoder
            and c in (96, 192, 384)
            and self.dilation in (1, 3, 9)
            and not conv.transpose
            and not out.transpose
            and conv.weight.shape == (c, c, 1, 7)
            and out.weight.shape == (c, c, 1, 1)
            and conv.kwargs["groups"] == out.kwargs["groups"] == 1
            and conv.kwargs["padding"] == (0, 3 * self.dilation)
            and out.kwargs["padding"] == (0, 0)
            and conv.bias is not None
            and out.bias is not None
            and second.alpha.numel() == c
            and second.alpha.is_contiguous()
        )

    def forward(self, x):
        first, conv, second, out = self.block
        if hasattr(conv, "mx_data"):
            from .kernels.sm12x.mx_decoder import residual

            return residual(x, self.block)
        if (
            self.fused_decoder
            and x.is_cuda
            and x.dtype == torch.float16
            and x.shape[1] == conv.weight.shape[0]
            and x.transpose(1, 2).is_contiguous()
            and 0 < x.numel() < 2**31
        ):
            y = decoder_conv(
                first(x),
                conv.weight,
                conv.bias,
                alpha=second.alpha,
                dilation=self.dilation,
                wide=self.wide,
            )
            return decoder_conv(y, out.weight, out.bias, skip=x)
        y = conv(first(x), bias=False)
        y = snake(y, second.alpha, bias=conv.bias)
        return snake(out(y, bias=False), None, bias=out.bias, skip=x)


def prepare_codec(module, *, fast_decoder=False, decoder_fp32_accum=True):
    from dacvae.model.dacvae import DecoderBlock, ResidualUnit
    from dacvae.nn.layers import Snake1d

    if isinstance(module, DecoderBlock):
        # DACVAE interleaves pairs of synthesis and auxiliary layers. Keep indices
        # stable for DecoderBlock.forward and the calibrated residual projections.
        if module._chunk_size != 2 or len(module.block) != 12:
            raise ValueError("Unsupported DACVAE decoder block layout")
        for index in (2, 3, 6, 7, 10, 11):
            module.block[index] = torch.nn.Identity()

    for name, child in module.named_children():
        if (
            isinstance(child, (torch.nn.Conv1d, torch.nn.ConvTranspose1d))
            and getattr(child, "pad_mode", None) == "none"
        ):
            if hasattr(child, "weight_g"):
                torch.nn.utils.remove_weight_norm(child)
            setattr(
                module,
                name,
                ChannelsLastConv(
                    child, fast_decoder=fast_decoder, decoder_fp32_accum=decoder_fp32_accum
                ),
            )
        elif isinstance(child, Snake1d):
            setattr(module, name, Snake(child))
        else:
            prepare_codec(
                child,
                fast_decoder=fast_decoder or name == "decoder",
                decoder_fp32_accum=decoder_fp32_accum,
            )
            if isinstance(child, ResidualUnit) and len(child.block) == 4:
                first, conv, second, out = child.block
                if (
                    isinstance(first, Snake)
                    and isinstance(second, Snake)
                    and isinstance(conv, ChannelsLastConv)
                    and isinstance(out, ChannelsLastConv)
                    and conv.kwargs["stride"] == out.kwargs["stride"] == (1, 1)
                ):
                    setattr(
                        module,
                        name,
                        SnakeResidual(
                            child.block,
                            fast_decoder=fast_decoder,
                            decoder_fp32_accum=decoder_fp32_accum,
                        ),
                    )


def normalize_waveform(wav, rate, target):
    """Mono BS.1770 loudness with scalar gates and waveform-sized filter buffers."""
    import numpy as np
    import pyloudnorm

    data = wav.detach().cpu().numpy()
    filtered = np.pad(data, (0, max(0, rate // 2 - len(data))))
    for stage in pyloudnorm.Meter(rate)._filters.values():
        filtered = stage.apply_filter(filtered).astype(np.float32)
    step = rate // 10
    window = 4 * step
    blocks = []
    for i in range(0, len(filtered) - window + step, step):
        chunk = filtered[i : i + window]
        energy = float(np.dot(chunk, chunk)) / window
        if energy > 10 ** ((-70 + 0.691) / 10):
            blocks.append(energy)
    loudness = -70.0
    if blocks:
        threshold = sum(blocks) / len(blocks) * 0.1
        gated = [v for v in blocks if v > threshold]
        loudness = -0.691 + 10 * math.log10(sum(gated) / len(gated))
    gain = 10 ** ((target - loudness) / 20)
    peak = float(np.abs(data).max())
    if peak * gain > 1:
        gain = 1 / peak
    return wav * gain
