"""Inference-only v5 Small modules with the checkpoint's original parameter names."""

from __future__ import annotations

from collections import OrderedDict

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..conditions import CONDITION_NAMES, Conditions
from ..duration_predictor import DURATION_MAX_LOG_RATE, DurationPredictor
from ..duration_units import DurationTokenLayout
from ..layers import RMSNorm, masked_mean
from ..model import TextToLatentRFDiT
from .duration import DurationPlan
from .kernels.core import norm, phase, rotate
from .plan import LatentPlan, Plan, encode_tokens
from .rf import sample_euler_rf_cfg


class InferenceRMSNorm(nn.Module):
    def __init__(self, source):
        super().__init__()
        self.weight = source.weight
        self.eps = source.eps

    def forward(self, x):
        return norm(x, self.weight, self.eps)


class InferenceTextBackbone(nn.Module):
    def __init__(self, source, stream, pool=None):
        super().__init__()
        self.backbone = source.backbone
        self.capture_tokens = False
        self.capture_stream = stream
        self.graph_pool = pool
        self.token_graphs = OrderedDict()

    def forward(self, input_ids, mask):
        return encode_tokens(self, input_ids, mask)


class InferenceLatentEncoder(nn.Module):
    def __init__(self, source, stream, pool=None):
        super().__init__()
        self.in_proj = source.in_proj
        self.blocks = source.blocks
        self.head_dim = source.head_dim
        self.plan = LatentPlan(stream, pool)

    def forward(self, latent, mask):
        if mask.size(1) <= 1 and not mask.any():
            return latent.new_zeros(*mask.shape, self.in_proj.out_features)
        if not self.blocks:
            return (self.in_proj(latent) / 6.0).masked_fill(~mask[..., None], 0)
        return self.plan(self, latent, mask)


class InferenceDurationPredictor(DurationPredictor):
    """Share the token and scope projections and accumulate frame counts in FP16."""

    def __init__(self, source):
        nn.Module.__init__(self)
        self.text_dim = source.text_dim
        self.speaker_dim = source.speaker_dim
        self.null_speaker = source.null_speaker
        self.plan = None
        self._bracket_codes_checked = False
        self.register_buffer("scope_open_ids", source.scope_open_ids, persistent=False)
        self.register_buffer("scope_close_ids", source.scope_close_ids, persistent=False)
        self.register_buffer("bracket_codes", source.bracket_codes)
        for name, module in source.named_children():
            self.add_module(name, module)

    def sum_token_frames(
        self,
        h: torch.Tensor,
        rows: torch.Tensor,
        batch_size: int,
        layout: DurationTokenLayout,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return FP16 frame counts per row and token.

        Bracket units share their frames evenly among member tokens. Padding
        tokens accumulate in the extra row at index ``batch_size``.
        """
        token_logits = self.token_out_proj(self.token_out_norm(h)).squeeze(-1)
        frames = F.softplus(token_logits)
        layout = layout.padded_to(h.shape[0])
        if layout.scope_source.shape[1] > 0:
            alpha = self.scope_rate_out_proj(self.scope_rate_norm(h)).squeeze(-1)
            source = layout.scope_source
            gathered = alpha[source.clamp_min(0)]
            log_rate = torch.where(source >= 0, gathered, torch.zeros_like(gathered)).sum(-1)
            frames = frames * torch.exp(
                log_rate.clamp(-DURATION_MAX_LOG_RATE, DURATION_MAX_LOG_RATE)
            )
        frames = torch.where(layout.silent, torch.zeros_like(frames), frames)
        num_tokens = h.shape[0]
        member = layout.unit >= 0
        index = torch.where(member, layout.unit, torch.full_like(layout.unit, num_tokens))
        pooled = h.new_zeros(num_tokens + 1, h.shape[-1])
        pooled.index_add_(0, index, h)
        count = frames.new_zeros(num_tokens + 1).index_add_(0, index, torch.ones_like(frames))[
            :num_tokens
        ]
        mean = pooled[:num_tokens] / count.clamp_min(1.0)[:, None]
        unit_logits = self.unit_out_proj(self.unit_out_norm(mean)).squeeze(-1)
        share = F.softplus(unit_logits) / count.clamp_min(1.0)
        unit_share = share[layout.unit.clamp_min(0)]
        frames = frames + torch.where(member, unit_share, torch.zeros_like(unit_share))
        total = frames.new_zeros(batch_size + 1).index_add_(0, rows, frames)
        return total[:batch_size], frames


class OptimizedModel(TextToLatentRFDiT):
    """A checkpoint-compatible model with one immutable, device-specific execution plan."""

    sample_rf = staticmethod(sample_euler_rf_cfg)

    def prepare(self, precision, weights, *, attention_precision="int8"):
        # Install inference modules after moving the checkpoint to its final GPU.
        for parent in list(self.modules()):
            for name, child in parent.named_children():
                if isinstance(child, RMSNorm):
                    setattr(parent, name, InferenceRMSNorm(child))
        if hasattr(self, "context_kv"):
            self.context_norm = torch.stack([b.attention.k_norm.weight for b in self.blocks])
        if self.duration_predictor is not None:
            self.duration_predictor = InferenceDurationPredictor(self.duration_predictor)
        self.inference_plan = Plan(
            self, precision, weights, attention_precision=attention_precision
        )
        stream = self.inference_plan.capture_stream
        pool = self.inference_plan.graph_pool
        self.pretrained_text_backbone = InferenceTextBackbone(
            self.pretrained_text_backbone, stream, pool
        )
        self.pretrained_caption_backbone = InferenceTextBackbone(
            self.pretrained_caption_backbone, stream, pool
        )
        self.speaker_encoder = InferenceLatentEncoder(self.speaker_encoder, stream, pool)
        self.prefix_encoder = InferenceLatentEncoder(self.prefix_encoder, stream, pool)
        self.eval()

    def set_encoder_graphs(self, enabled):
        self.pretrained_text_backbone.capture_tokens = enabled
        self.pretrained_caption_backbone.capture_tokens = enabled
        self.speaker_encoder.plan.use_graph = enabled
        self.prefix_encoder.plan.use_graph = enabled

    def _encode_tokens(self, projector, backbone, ids, mask):
        if not mask.any():
            return projector.projector.weight.new_zeros(
                *ids.shape, projector.projector.out_features
            )
        return super()._encode_tokens(projector, backbone, ids, mask)

    def _packed_context(self, conditions):
        # Each GEMM produces all layers' keys followed by all layers' values.
        attn = self.blocks[0].attention
        shape = (2, len(self.blocks), attn.heads, attn.head_dim)
        factors = phase(conditions.prefix_positions)
        projections = []
        for name in (*CONDITION_NAMES, "latent"):
            x = conditions.prefix if name == "latent" else getattr(conditions, name)
            k, v = self.context_kv[name](x).unflatten(-1, shape).unbind(2)
            k = norm(k, self.context_norm, attn.k_norm.eps)
            if name == "latent":
                a, b = k.chunk(2, -2)
                c, s = factors
                k = torch.cat((rotate(a, (c.unsqueeze(-3), s.unsqueeze(-3))), b), -2)
            projections.extend((k.unbind(2), v.unbind(2)))
        return list(zip(*projections, strict=True))

    def project_context(self, conditions: Conditions):
        if hasattr(self, "context_kv"):
            return self._packed_context(conditions)
        factors = phase(conditions.prefix_positions)
        cache = []
        for block in self.blocks:
            attn = block.attention
            heads = (attn.heads, attn.head_dim)
            projected = []
            for name in CONDITION_NAMES:
                state = getattr(conditions, name)
                wk = getattr(attn, "wk_" + name)
                wv = getattr(attn, "wv_" + name)
                projected.append(attn.k_norm(wk(state).unflatten(-1, heads)))
                projected.append(wv(state).unflatten(-1, heads))
            k = attn.k_norm(attn.wk_latent(conditions.prefix).unflatten(-1, heads))
            v = attn.wv_latent(conditions.prefix).unflatten(-1, heads)
            a, b = k.chunk(2, -2)
            cache.append((*projected, torch.cat((rotate(a, factors), b), -2), v))
        return cache

    def duration_log_frames(self, conditions: Conditions, text_ids: torch.Tensor) -> torch.Tensor:
        if self.duration_predictor is None:
            raise RuntimeError("Duration predictor is disabled for this model.")
        predictor = self.duration_predictor
        if isinstance(predictor, InferenceDurationPredictor) and DurationPlan.supports(
            predictor, conditions, text_ids
        ):
            if predictor.plan is None:
                if not bool((predictor.bracket_codes != 0).any()):
                    raise RuntimeError("Duration bracket code table is empty")
                predictor.plan = DurationPlan(predictor)
            return predictor.plan(
                predictor,
                conditions,
                text_ids,
                self.inference_plan.capture_stream,
                self.pretrained_text_backbone.capture_tokens,
                self.inference_plan.graph_pool,
            )
        return self.duration_predictor(
            conditions.text,
            text_mask=conditions.text_mask,
            text_ids=text_ids,
            speaker_state=conditions.speaker,
            has_speaker=conditions.speaker_mask.any(1),
            voice_vec=masked_mean(conditions.voice, conditions.voice_mask),
            style_vec=masked_mean(conditions.style, conditions.style_mask),
        )
