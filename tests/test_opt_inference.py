"""Numerical checks for the optimized inference path."""

import importlib.util
import unittest
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from irodori_tts.layers import half_rotary


@unittest.skipUnless(
    torch.cuda.is_available()
    and torch.version.cuda
    and torch.cuda.get_device_capability()[0] >= 8
    and importlib.util.find_spec("triton"),
    "requires CUDA SM80+ and Triton",
)
class KernelTests(unittest.TestCase):
    def setUp(self):
        self.rng = torch.Generator(device="cuda").manual_seed(27)

    def rand(self, *size):
        return torch.randn(*size, dtype=torch.float16, device="cuda", generator=self.rng)

    def test_inference_modules_preserve_checkpoint_and_isolate_graphs(self):
        from unittest.mock import patch

        from irodori_tts.layers import RMSNorm
        from irodori_tts.model import TextToLatentRFDiT
        from irodori_tts.opt_inference.model import InferenceRMSNorm, OptimizedModel
        from irodori_tts.opt_inference.rf import sample_euler_rf_cfg
        from tests.support import tiny_config

        cfg = tiny_config(use_duration_predictor=True)
        original = TextToLatentRFDiT(cfg)
        model = OptimizedModel(cfg)
        model.load_state_dict(original.state_dict())
        model.cuda().half()
        before = {k: v.data_ptr() for k, v in model.state_dict().items()}
        with patch("irodori_tts.opt_inference.model.Plan") as plan:
            plan.return_value.capture_stream = torch.cuda.Stream()
            model.prepare([])
        self.assertEqual(before, {k: v.data_ptr() for k, v in model.state_dict().items()})
        self.assertIsInstance(original.text_norm, RMSNorm)
        self.assertIsInstance(model.text_norm, InferenceRMSNorm)
        self.assertFalse(hasattr(original, "sample_rf"))
        self.assertIs(model.sample_rf, sample_euler_rf_cfg)
        for enabled in (True, False):
            model.set_encoder_graphs(enabled)
            self.assertEqual(model.speaker_encoder.plan.use_graph, enabled)
            self.assertEqual(model.prefix_encoder.plan.use_graph, enabled)
            self.assertEqual(model.pretrained_text_backbone.capture_tokens, enabled)
            self.assertEqual(model.pretrained_caption_backbone.capture_tokens, enabled)

    @unittest.skipUnless(
        importlib.util.find_spec("cutlass") and importlib.util.find_spec("tvm_ffi"),
        "requires CuTe DSL",
    )
    def test_fp16_cute_fusions_and_triton_fallback(self):
        from unittest.mock import patch

        from irodori_tts.opt_inference.kernels import core, cute_fusions, fp16
        from irodori_tts.opt_inference.plan import capture

        def choose(x, signature, options, run, *, trial=None):
            if trial:
                for option in options:
                    trial(option)
            return run(64)

        x = self.rand(3, 129, 1280)
        w = self.rand(3, 1280)
        gate = self.rand(1280)
        residual = self.rand(*x.shape)
        ref_residual = residual.clone()
        eps = 1.0e-3
        ref = core.norm(x, w, eps, mod=True, gate=gate, residual=ref_residual)
        with patch.object(fp16, "dispatch", choose):
            y = fp16.norm(x, w, eps, mod=True, gate=gate, residual=residual)
        torch.testing.assert_close(residual, ref_residual, atol=0.002, rtol=0.002)
        torch.testing.assert_close(y, ref, atol=0.002, rtol=0.002)

        glu = self.rand(1, 375, 7360)
        graph, output = capture(lambda a: cute_fusions.swiglu(a, 64), (glu,), torch.cuda.Stream())
        for _ in range(2):
            glu.neg_()
            graph.replay()
            self.assertTrue(torch.equal(output, core.gated(glu)))

        start = torch.tensor([0, 11, 79], device="cuda")
        norm = SimpleNamespace(weight=self.rand(1280), eps=eps)
        attn = SimpleNamespace(q_norm=norm, k_norm=norm)
        combined = self.rand(3, 129, 5120)
        kv = tuple(self.rand(3, 192, 20, 64) for _ in range(2))
        expected = tuple(v.clone() for v in kv)
        with patch.object(fp16, "_cute", return_value=None):
            ref_q, ref_k = fp16.qk(combined, attn, start, expected)
        with patch.object(fp16, "dispatch", choose):
            q, k = fp16.qk(combined, attn, start, kv)
        for actual, target in ((q, ref_q), (k, ref_k), (kv[1], expected[1])):
            torch.testing.assert_close(actual, target, atol=0.004, rtol=0.002)

        frames = start.new_tensor([108])
        for impl in (core.qk, cute_fusions.qk):
            with self.subTest(impl=impl.__module__):
                buffers = tuple(self.rand(*t.shape) for t in kv)
                original = tuple(t.clone() for t in buffers)
                q, k = impl(combined, attn, start, buffers, frames=frames)
                torch.testing.assert_close(q[:, :108], ref_q[:, :108], atol=0.004, rtol=0.002)
                torch.testing.assert_close(k[:, :108], ref_k[:, :108], atol=0.004, rtol=0.002)
                for dst, src in zip(buffers, original, strict=True):
                    self.assertTrue(torch.equal(dst[:, 108:], src[:, 108:]))

    @torch.inference_mode()
    def test_guided_step_matches_independent_branches(self):
        from irodori_tts.opt_inference.kernels.core import guided_step

        for batch in (1, 2):
            x = self.rand(batch, 375, 32)
            for scales in ((), (3.0, 5.0), (0.135, 1.0, 5.0, 6.3)):
                branches = self.rand((len(scales) + 1) * batch, 384, 32)[:, :375]
                full, *dropped = branches.split(batch)
                velocity = full
                for scale, branch in zip(scales, dropped, strict=True):
                    velocity = velocity + scale * (full - branch)
                step = -0.024975
                expected = x + velocity * step
                self.assertTrue(torch.equal(guided_step(x, branches, scales, step), expected))

    def test_modulation_residual_and_rms(self):
        from irodori_tts.opt_inference.kernels.core import norm

        x = self.rand(2, 35, 1280)
        residual = self.rand(*x.shape)
        m = self.rand(3, 1280)
        expected = torch.addcmul(residual.float(), x.float(), m[2].float()).half()
        y = norm(x, m, 1e-5, mod=True, residual=residual, gate=m[2])
        torch.testing.assert_close(residual, expected)
        target = F.rms_norm(expected.float(), (1280,), eps=1e-5) * m[1] + m[0]
        torch.testing.assert_close(y, target.half(), atol=0.002, rtol=0.002)

    def test_fp16_gates_and_projection(self):
        from irodori_tts.opt_inference.kernels.core import gated, half_linear

        x = self.rand(2, 47, 7360)
        a, b = x.chunk(2, -1)
        torch.testing.assert_close(gated(x), F.silu(a) * b)
        gate = self.rand(2, 47, 5120)[..., 3840:]
        y = self.rand(2, 47, 1280)
        torch.testing.assert_close(gated(y, gate), gate.sigmoid() * y)
        w = self.rand(256, 1280) * 0.03
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            actual = half_linear(y, w)
            target = F.linear(y, w)
            self.assertLess((actual - target).norm() / target.norm(), 0.005)

    def test_tuned_gemm_graph_and_fallback(self):
        from irodori_tts.opt_inference.kernels.core import half_linear
        from irodori_tts.opt_inference.kernels.gemm import _library, _plan, try_matmul
        from irodori_tts.opt_inference.plan import capture
        from irodori_tts.opt_inference.profile import lookup

        stream = torch.cuda.Stream()
        device = torch.device("cuda", torch.cuda.current_device())
        self.assertIsNone(_plan(device, 177, 7360, 1280))
        for m, n, k in [
            (375, 7360, 1280),
            (2250, 1280, 3680),
            (2250, 1280, 1280),
            (2304, 1280, 3680),
            (2304, 1280, 1280),
            (3000, 5120, 1280),
        ]:
            x = self.rand(m, k)
            w = self.rand(n, k) * 0.02
            if _library() and lookup(
                device, ("cublaslt", m, n, k, _library().cublasLtGetVersion())
            ):
                self.assertIsNotNone(_plan(device, m, n, k))
            g, result = capture(half_linear, (x, w), stream)
            x.neg_()
            g.replay()
            expected = F.linear(x, w)
            self.assertLess((result - expected).norm() / expected.norm(), 0.007)
            del result, g
        unaligned = self.rand(375 * 1280 + 1)[1:].view(375, 1280)
        self.assertFalse(try_matmul(unaligned, self.rand(7360, 1280), self.rand(375, 7360)))

    @torch.inference_mode()
    def test_fused_latent_encoder_and_replay(self):
        from irodori_tts.encoders import LatentEncoder
        from irodori_tts.opt_inference.model import InferenceLatentEncoder

        reference = (
            LatentEncoder(
                in_dim=128,
                dim=768,
                layers=2,
                heads=12,
                mlp_ratio=2.6,
                norm_eps=1e-5,
                dropout=0,
            )
            .eval()
            .to(device="cuda", dtype=torch.float16)
        )
        keys = tuple(reference.state_dict())
        encoder = InferenceLatentEncoder(reference, torch.cuda.Stream()).eval()
        plan = encoder.plan
        for t in (29, 6, 32, 45):
            x = self.rand(3, t, 128)
            lengths = torch.tensor([t, t // 2, 0], device="cuda")
            mask = torch.arange(t, device="cuda")[None, :] < lengths[:, None]
            expected = reference(x, mask)
            for graph in (False, True):
                plan.use_graph = graph
                y = encoder(x, mask)
                if not graph:
                    eager = y
                else:
                    self.assertTrue(torch.equal(y, eager))
                self.assertEqual(y.dtype, torch.half)
                self.assertEqual(y[~mask].count_nonzero(), 0)
                self.assertLess((y - expected).norm() / expected.norm(), 0.003)
                self.assertTrue(torch.equal(y, encoder(x.masked_fill(~mask[..., None], 2.0), mask)))
        self.assertEqual(len(plan.graphs), 2)
        self.assertEqual(tuple(encoder.state_dict()), keys)
        self.assertEqual(encoder(x, torch.zeros_like(mask)).count_nonzero(), 0)
        plan.use_graph = False
        single = self.rand(1, 1, 128)
        valid = torch.ones(1, 1, dtype=torch.bool, device="cuda")
        eager = encoder(single, valid)
        plan.use_graph = True
        replay = encoder(single, valid)
        self.assertTrue(torch.equal(replay, eager))
        self.assertEqual(encoder(single, ~valid).count_nonzero(), 0)
        self.assertEqual(len(plan.graphs), 2)

    def test_gated_attention_partial_tiles_and_empty_mask(self):
        for width in (193, 224):
            with self.subTest(width=width):
                self.check_gated_attention(width)

    def check_gated_attention(self, width):
        from irodori_tts.opt_inference.kernels.core import gated_attention

        q = self.rand(3, 121, 20, 64)
        k, v = self.rand(3, width, 20, 64), self.rand(3, width, 20, 64)
        mask = self.rand(3, width) > 0
        mask[0] = False
        mask[1, :128] = False
        gate = self.rand(3, 121, 5120)[..., 3840:]
        y = gated_attention(q, k, v, mask, gate)
        ref = F.scaled_dot_product_attention(
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
            attn_mask=mask[:, None, None, :],
        )
        ref = ref.transpose(1, 2).reshape_as(y) * gate.sigmoid()
        torch.testing.assert_close(y, ref, atol=0.002, rtol=0.002)

    def test_qk_rotates_only_the_first_ten_heads(self):
        from irodori_tts.opt_inference.kernels.core import qk

        x = self.rand(2, 37, 5120)
        starts = torch.tensor([0, 533], device="cuda")
        attn = SimpleNamespace(
            q_norm=SimpleNamespace(weight=self.rand(20, 64), eps=1e-5),
            k_norm=SimpleNamespace(weight=self.rand(20, 64), eps=1e-5),
        )
        plain = qk(x, attn, starts)
        kv = tuple(self.rand(2, 55, 20, 64) for _ in range(2))
        context = [t[:, 37:].clone() for t in kv]
        q, k = qk(x, attn, starts, kv)
        self.assertTrue(torch.equal(plain[0], q))
        self.assertTrue(torch.equal(plain[1], k[:, :37]))
        self.assertTrue(torch.equal(kv[1][:, :37], x[..., 2560:3840].view_as(q)))
        for t, preserved in zip(kv, context, strict=True):
            self.assertTrue(torch.equal(t[:, 37:], preserved))
        for i, y in enumerate(plain):
            w = (attn.q_norm, attn.k_norm)[i].weight
            ref = F.rms_norm(x.chunk(4, -1)[i].reshape_as(y).float(), (64,), eps=1e-5) * w
            target = half_rotary(ref, starts[:, None] + torch.arange(37, device="cuda"))
            torch.testing.assert_close(y, target.half(), atol=0.002, rtol=0.002)

    def test_snake_channels_last(self):
        from irodori_tts.opt_inference.kernels.core import snake

        x = self.rand(2, 96, 351)
        a = self.rand(1, 96, 1)
        expected = x.float() + (a.float() * x.float()).sin().square() / (a.float() + 1e-9)
        torch.testing.assert_close(snake(x, a), expected.half(), atol=0.001, rtol=0.001)
        bias, skip = self.rand(96), self.rand(*x.shape)
        shifted = x + bias[None, :, None]
        self.assertTrue(torch.equal(snake(x, a, bias), snake(shifted, a)))
        self.assertTrue(torch.equal(snake(x, None, bias, skip), shifted + skip))

    @torch.inference_mode()
    def test_decoder_upsampling_clip_edges_and_bias(self):
        from irodori_tts.opt_inference.plan import ChannelsLastConv

        for c, stride in ((768, 12), (384, 10), (192, 8), (96, 2)):
            with self.subTest(channels=c):
                layer = torch.nn.ConvTranspose1d(
                    2 * c,
                    c,
                    2 * stride,
                    stride=stride,
                    padding=stride // 2,
                    device="cuda",
                    dtype=torch.half,
                )
                layer.weight.copy_(self.rand(*layer.weight.shape) * (4 * c) ** -0.5)
                layer.bias.copy_(self.rand(c) * 0.05)
                fast = ChannelsLastConv(layer, fast_decoder=True)
                plain = ChannelsLastConv(layer)
                self.assertTrue(fast.fast_upsample)
                self.assertFalse(plain.fast_upsample)
                for t in (1, 128, 259):
                    x = self.rand(2, t, 2 * c).transpose(1, 2)
                    x[1].zero_()
                    y = fast(x)
                    self.assertEqual(y.shape, (2, c, t * stride))
                    self.assertTrue(y.transpose(1, 2).is_contiguous())
                    self.assertTrue(torch.equal(y[1], layer.bias[:, None].expand_as(y[1])))
                    ref = plain(x)
                    self.assertLess((y - ref).norm() / ref.norm(), 0.004 if c != 96 else 0.001)
                    self.assertTrue(torch.equal(fast(x, bias=False), plain(x, bias=False)))
                self.assertTrue(torch.equal(fast(x.contiguous()), plain(x.contiguous())))

    @torch.inference_mode()
    def test_decoder_residual_padding_and_partial_tiles(self):

        from irodori_tts.opt_inference.plan import ChannelsLastConv, Snake, SnakeResidual

        def activation(c):
            return Snake(SimpleNamespace(alpha=self.rand(1, c, 1).abs() + 0.1))

        def conv(c, size, d):
            layer = torch.nn.Conv1d(
                c, c, size, padding=d * (size // 2), dilation=d, device="cuda", dtype=torch.half
            )
            scale = (c * size) ** -0.5
            layer.weight.uniform_(-scale, scale, generator=self.rng)
            layer.bias.uniform_(-scale, scale, generator=self.rng)
            return ChannelsLastConv(layer)

        for c, dilation in [(96, 9), (192, 3), (384, 1)]:
            with self.subTest(channels=c, dilation=dilation):
                layers = torch.nn.Sequential(
                    activation(c), conv(c, 7, dilation), activation(c), conv(c, 1, 1)
                )
                reference = SnakeResidual(layers)
                fused = SnakeResidual(layers, fast_decoder=True, decoder_fp32_accum=False)
                self.assertFalse(fused.wide)
                self.assertFalse(reference.fused_decoder)
                self.assertTrue(fused.fused_decoder)
                x = self.rand(2, 259, c).transpose(1, 2)
                x[1].zero_()
                y = fused(x)
                self.assertEqual(y.dtype, torch.float16)
                self.assertEqual(y.stride(), x.stride())
                torch.testing.assert_close(y, reference(x), atol=0.004, rtol=0.001)
                self.assertTrue(torch.equal(fused(x.contiguous()), reference(x.contiguous())))
                if c == 96:
                    wide = SnakeResidual(layers, fast_decoder=True)
                    self.assertTrue(wide.wide)
                    torch.testing.assert_close(wide(x), reference(x), atol=0.002, rtol=0.001)
                    self.assertFalse(torch.equal(wide(x), y))

    @torch.inference_mode()
    def test_shared_context_refreshes_bucketed_inputs(self):
        from collections import OrderedDict

        from irodori_tts.conditions import Conditions
        from irodori_tts.opt_inference.plan import Plan

        def project(cond):
            states = [
                cond.text,
                cond.speaker,
                cond.voice,
                cond.style,
                cond.prefix + cond.prefix_positions.unsqueeze(-1),
            ]
            return [tuple(t for x in states for t in (x, x * 2))]

        model = SimpleNamespace(project_context=project)
        plan = object.__new__(Plan)
        plan.capture_stream = torch.cuda.Stream()
        plan.graph_pool = torch.cuda.graph_pool_handle()
        plan.context_graphs = OrderedDict()
        for n in (13, 31, 5):
            inputs = []
            for width in (n, 2, 1, 7, n):
                inputs.extend((self.rand(1, width, 8), self.rand(1, width) > 0))
            cond = Conditions(*inputs, torch.arange(n, device="cuda")[None], self.rand(1))
            layer = plan.shared_context(model, cond)[0]
            for i in (0, 1):
                self.assertTrue(torch.equal(layer[i], torch.cat(project(cond)[0][i::2], 1)))
        self.assertEqual(len(plan.context_graphs), 1)
        self.assertEqual(next(iter(plan.context_graphs.values()))[1].pool(), plan.graph_pool)

    def test_velocity_bucket_boundaries_and_memory_limit(self):
        from irodori_tts.opt_inference.plan import Plan

        plan = object.__new__(Plan)
        model = SimpleNamespace(blocks=[None] * 12)
        for t, rounded in ((1, 32), (32, 32), (33, 64), (375, 384), (750, 768)):
            x = self.rand(2, t, 32)
            self.assertEqual(plan.velocity_shape(model, x, 39), (rounded, 64, True))
        x = self.rand(9, 750, 32)
        self.assertEqual(plan.velocity_shape(model, x, 39), (750, 50, False))

    @torch.inference_mode()
    def test_velocity_workspace_reuse_across_buckets_and_guidance(self):
        from collections import OrderedDict

        from irodori_tts.opt_inference.plan import Plan

        model = SimpleNamespace(blocks=[None])
        plan = object.__new__(Plan)
        plan.capture_stream = torch.cuda.Stream()
        plan.graph_pool = torch.cuda.graph_pool_handle()
        plan.graphs = OrderedDict()
        plan.allowed = lambda cond, mask: torch.cat((mask, cond.text_mask), 1)

        def run(model, x, mods, start, allowed, cache, buffered, frames):
            k, v = cache[0]
            positions = torch.arange(k.size(1), device=x.device)
            context = (positions >= frames) & allowed
            offset = ((k[:, :, 0, 0] + v[:, :, 0, 0]) * context).sum(1)
            return x + offset[:, None, None] + start[:, None, None] + mods

        plan.run = run

        def request(t, b=1):
            x = self.rand(b, t, 32)
            mask = torch.ones(b, t, dtype=torch.bool, device=x.device)
            branches = {}
            kv = {}
            for branch, i in (("full", 1), ("drop", 2)):
                branches[branch] = SimpleNamespace(
                    target_start=torch.full((b,), i, dtype=torch.long, device=x.device),
                    text_mask=mask[:, :i],
                )
                kv[branch] = [(x.new_full((b, i, 20, 64), i), x.new_ones(b, i, 20, 64))]
            evaluate = plan.graph_evaluator(model, branches, kv)
            first = evaluate("full", x, x.new_ones(1), mask)
            other = evaluate("drop", x, x.new_ones(1), mask)
            again = evaluate("full", x, x.new_zeros(1), mask)
            self.assertTrue(torch.equal(first, x + 2 + 1 + 1))
            self.assertTrue(torch.equal(other, x + 6 + 2 + 1))
            self.assertTrue(torch.equal(again, x + 2 + 1))

        for t in (31, 375, 750, 1500):
            request(t)
        entries = list(plan.graphs.values())
        self.assertEqual(len(entries), 8)
        self.assertEqual({g.graph.pool() for g in entries}, {plan.graph_pool})
        for field in ("x", "mods", "start", "frames", "allowed"):
            self.assertEqual(len({getattr(g, field).data_ptr() for g in entries}), 2)
        self.assertEqual(len({g.kv[0][0].data_ptr() for g in entries}), 2)
        request(29)
        self.assertEqual(list(plan.graphs.values())[-2:], entries[:2])
        # Growing the batch replaces stale captures. Smaller batches can then
        # reuse the new addresses while the LRU evicts old shapes.
        request(29, 2)
        self.assertEqual(len(plan.graphs), 2)
        self.assertNotIn(entries[0], plan.graphs.values())
        for t in range(32, 353, 32):
            request(t)
        self.assertEqual(len(plan.graphs), plan.graph_limit)
        self.assertEqual(len({id(g.buffers) for g in plan.graphs.values()}), 2)

    @torch.inference_mode()
    def test_graph_refreshes_context_start_and_time(self):
        from collections import OrderedDict

        from irodori_tts.opt_inference.plan import Plan

        model = SimpleNamespace(blocks=[None])
        plan = object.__new__(Plan)
        plan.capture_stream = torch.cuda.Stream()
        plan.graph_pool = torch.cuda.graph_pool_handle()
        plan.graphs = OrderedDict()

        def run(model, x, mods, start, allowed, cache, buffered=False, frames=None):
            k, v = cache[0]
            values = (k + v)[:, :, 0, :]
            if buffered:
                pos = torch.arange(k.size(1), device=x.device)
                values = torch.where((pos >= frames)[None, :, None], values, 0)
            context = values.sum(1, keepdim=True)
            return (x + mods + context + start[:, None, None]) * allowed[:, : x.size(1), None]

        plan.run = run
        plan.allowed = lambda cond, mask: torch.cat((mask, cond.text_mask), 1)
        for i, (t, n) in enumerate(((32, 8), (4, 3), (27, 11), (5, 32))):
            x = self.rand(2, t, 64)
            mask = torch.ones(2, t, dtype=torch.bool, device="cuda")
            mask[0, i] = False
            cond = SimpleNamespace(
                target_start=torch.arange(2, device="cuda") + i,
                text_mask=torch.ones(2, n, dtype=torch.bool, device="cuda"),
            )
            kv = [(self.rand(2, n, 20, 64), self.rand(2, n, 20, 64))]
            evaluate = plan.graph_evaluator(model, {"cond": cond}, {"cond": kv})
            for _ in range(2):
                mods = self.rand(1, 1, 64)
                y = evaluate("cond", x, mods, mask)
                self.assertEqual(y.shape, x.shape)
                entry = next(iter(plan.graphs.values()))
                self.assertEqual(entry.x.shape[1], 32)
                self.assertEqual(entry.x[:, t:].count_nonzero(), 0)
                self.assertTrue(torch.equal(entry.allowed[:, : t + n], plan.allowed(cond, mask)))
                self.assertEqual(entry.allowed[:, t + n :].count_nonzero(), 0)
                expected = run(model, x, mods, cond.target_start, mask, kv)
                torch.testing.assert_close(y, expected, rtol=0.003, atol=0.003)
        self.assertEqual(len(plan.graphs), 1)
