"""CUDA duration predictor and padded tag layout tests."""

import importlib.util
import unittest
from types import SimpleNamespace

import torch

from irodori_tts.duration_predictor import DurationPredictor
from irodori_tts.duration_units import build_duration_token_layout
from irodori_tts.layers import masked_mean


@unittest.skipUnless(
    torch.cuda.is_available()
    and torch.version.cuda
    and torch.cuda.get_device_capability()[0] >= 8
    and importlib.util.find_spec("triton"),
    "requires CUDA and Triton",
)
class DurationKernelTests(unittest.TestCase):
    def setUp(self):
        self.rng = torch.Generator(device="cuda").manual_seed(234)
        self.codes = torch.tensor(
            [0, 0, 0, 5, 2, 9, 7, 11, 0, 0, 0, 0], device="cuda", dtype=torch.int8
        )

    def test_packed_layout_matches_flat_tokens(self):
        from irodori_tts.opt_inference.kernels.duration import layout

        tables = SimpleNamespace(
            bracket_codes=self.codes,
            scope_open_ids=torch.tensor([8, 10], device="cuda"),
            scope_close_ids=torch.tensor([9, 11], device="cuda"),
        )
        for t in (1, 30, 32, 47, 195, 1024):
            with self.subTest(width=t):
                ids = torch.randint(0, 12, (8, t), device="cuda", generator=self.rng)
                mask = torch.rand(ids.shape, device="cuda", generator=self.rng) < 0.88
                units, sources = layout(tables, ids, mask)
                ref = build_duration_token_layout(ids, mask, **vars(tables))
                # Map row-local positions back to indices in the reference's flat token array.
                idx = mask.flatten().long().cumsum(0).view_as(ids) - 1
                local = sources.transpose(1, 2).long()
                flat = idx.gather(1, local.clamp_min(0).flatten(1)).view_as(local)
                self.assertTrue(
                    torch.equal(torch.where(local >= 0, flat, -1)[mask], ref.scope_source)
                )
                start = units // (max(32, 1 << (t - 1).bit_length()) + 1) - 1
                groups = (start == torch.arange(t, device="cuda"))[mask].long().cumsum(0) - 1
                self.assertTrue(torch.equal(torch.where(units[mask] > 0, groups, -1), ref.unit))
                silent = (units != 0) | (sources == -2).any(1)
                self.assertTrue(torch.equal(silent[mask], ref.silent))

    @torch.inference_mode()
    def test_graph_padding_nested_tags_and_empty_rows(self):
        from irodori_tts.opt_inference.duration import DurationPlan
        from irodori_tts.opt_inference.model import InferenceDurationPredictor

        predictor = InferenceDurationPredictor(
            DurationPredictor(
                text_dim=512,
                hidden_dim=1024,
                layers=3,
                dropout=0,
                speaker_dim=768,
                caption_dim=512,
                norm_eps=1e-5,
                token_init_frames=5,
                bracket_init_frames=4,
                scope_pairs=[(8, 9), (10, 11)],
                bracket_vocab_size=len(self.codes),
            )
            .cuda()
            .half()
        ).eval()
        predictor.set_bracket_codes(self.codes)
        for name, param in predictor.named_parameters():
            if "modulation" in name or "out_proj.weight" in name:
                param.normal_(0, 0.01, generator=self.rng)
        plan = DurationPlan(predictor)
        stream = torch.cuda.Stream()
        for b, t in ((1, 30), (1, 13), (2, 25)):

            def rand(*shape):
                return torch.randn(*shape, device="cuda", dtype=torch.half, generator=self.rng)

            ids = torch.ones((b, t), device="cuda", dtype=torch.long)
            ids[:, :13] = torch.tensor([8, 1, 8, 2, 9, 1, 9, 3, 1, 4, 5, 10, 2], device="cuda")
            c = SimpleNamespace(
                text=rand(b, t, 512),
                text_mask=ids > 0,
                speaker=rand(b, 5, 768),
                speaker_mask=ids[:, :5] > 0,
                voice=rand(b, 3, 512),
                voice_mask=ids[:, :3] > 0,
                style=rand(b, 2, 512),
                style_mask=ids[:, :2] > 0,
            )
            c.text_mask[1:] = False
            c.speaker_mask[1:] = False
            c.voice_mask[1:] = False
            c.style_mask[:, 1] = False
            self.assertTrue(plan.supports(predictor, c, ids))
            reference = predictor(
                c.text,
                text_mask=c.text_mask,
                text_ids=ids,
                speaker_state=c.speaker,
                has_speaker=c.speaker_mask.any(1),
                voice_vec=masked_mean(c.voice, c.voice_mask),
                style_vec=masked_mean(c.style, c.style_mask),
            )
            eager = plan(predictor, c, ids, stream, False)
            captured = plan(predictor, c, ids, stream, True)
            for result in (eager, captured):
                torch.testing.assert_close(result, reference, rtol=0, atol=0.008)
            self.assertTrue(torch.equal(captured, plan(predictor, c, ids, stream, True)))
        self.assertEqual(len(plan.graphs), 2)
