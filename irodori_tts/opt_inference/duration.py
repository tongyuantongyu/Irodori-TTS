"""Fixed-shape execution of the FP16 duration predictor on v5 Small."""

from collections import OrderedDict

import torch
import torch.nn.functional as F

from .kernels import duration
from .kernels.core import gated
from .plan import capture


class DurationPlan:
    """Reuse the projections and capture buffers across requests on one device."""

    @staticmethod
    def supports(predictor, conditions, text_ids):
        return (
            conditions.text.is_cuda
            and conditions.text.dtype == torch.float16
            and text_ids.device == conditions.text.device
            and text_ids.ndim == 2
            and len(predictor.token_blocks) == 3
            and predictor.speaker_dim == 768
            and predictor.token_blocks[0].voice_modulation.in_features == 512
            and predictor.token_input_proj.out_features == 1024
            and conditions.speaker.size(-1) == 768
            and conditions.voice.size(-1) == conditions.style.size(-1) == 512
            and 0 < text_ids.size(1) <= 1024
            and conditions.text.shape[:2] == conditions.text_mask.shape == text_ids.shape
            and 0 < predictor.scope_open_ids.numel() <= 16
            and all(
                state.size(0) == text_ids.size(0) and state.shape[:2] == mask.shape
                for state, mask in (
                    (conditions.speaker, conditions.speaker_mask),
                    (conditions.voice, conditions.voice_mask),
                    (conditions.style, conditions.style_mask),
                )
            )
            and 0 < conditions.speaker.size(1) <= 4096
            and 0 < conditions.voice.size(1) <= 1024
            and 0 < conditions.style.size(1) <= 1024
        )

    @torch.no_grad()
    def __init__(self, predictor):
        blocks = predictor.token_blocks
        self.mods = tuple(
            torch.cat([getattr(block, name).weight for block in blocks])
            for name in ("modulation", "voice_modulation", "style_modulation")
        )
        self.bias = torch.cat([block.modulation.bias for block in blocks])
        self.up = [torch.cat((block.mlp.w1.weight, block.mlp.w3.weight)) for block in blocks]
        self.graphs = OrderedDict()

    def run(self, predictor, text, mask, ids, speaker, voice, style):
        # Empty rows contribute one zero-state token, including when the
        # transcript was dropped independently of its captions.
        empty = ~mask.any(1)
        text = text.masked_fill(empty[:, None, None], 0)
        mask = mask.clone()
        mask[:, 0] |= empty
        units, sources = duration.layout(predictor, ids, mask)
        mods = duration.modulations(speaker, voice, style, self.mods, self.bias)
        residual = x = predictor.token_input_proj(text)
        gate = None
        for i, block in enumerate(predictor.token_blocks):
            h, gate = duration.modulate(x, residual, gate, block.norm, mods, i)
            x = block.mlp.w2(gated(F.linear(h, self.up[i])))
        return duration.readout(predictor, x, residual, gate, mask, units, sources)

    def __call__(self, predictor, conditions, ids, stream, use_graph, pool=None):
        text, mask = conditions.text, conditions.text_mask
        speaker = duration.pool(conditions.speaker, conditions.speaker_mask, predictor.null_speaker)
        voice = duration.pool(conditions.voice, conditions.voice_mask)
        style = duration.pool(conditions.style, conditions.style_mask)
        b, t, d = text.shape
        if not use_graph:
            return self.run(predictor, text, mask.contiguous(), ids, speaker, voice, style)

        width = (t + 31) // 32 * 32
        key = (b, width)
        entry = self.graphs.pop(key, None)
        if entry is None:
            inputs = (
                text.new_zeros((b, width, d)),
                mask.new_zeros((b, width)),
                ids.new_zeros((b, width)),
                torch.zeros_like(speaker),
                torch.zeros_like(voice),
                torch.zeros_like(style),
            )
            graph, result = capture(self.run, (predictor, *inputs), stream, pool)
            entry = inputs, graph, result
        self.graphs[key] = entry
        if len(self.graphs) > 4:
            self.graphs.popitem(last=False)
        inputs, graph, result = entry
        for dst, src in zip(inputs, (text, mask, ids, speaker, voice, style), strict=True):
            dst[:, : src.size(1)].copy_(src)
        inputs[1][:, t:].zero_()
        graph.replay()
        return result.clone()
