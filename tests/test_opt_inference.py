"""Numerical checks for the optimized inference path."""

import importlib.util
import unittest
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from irodori_tts.layers import half_rotary

requires_mx = unittest.skipUnless(
    torch.cuda.is_available()
    and torch.cuda.get_device_capability()[0] == 12
    and importlib.util.find_spec("triton")
    and hasattr(F, "scaled_mm"),
    "requires SM12x, Triton and scaled_mm",
)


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
            model.prepare("fp16", [])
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

    @requires_mx
    def test_mxfp8_swizzle_partial_tile_and_glu(self):
        from irodori_tts.opt_inference.kernels.sm12x.mxfp8 import pack, project

        def rounded(x):
            values = x.float().reshape(-1, 32)
            scale = (values.abs().amax(1, True) / 448).clamp_min(1e-20).log2().ceil().exp2()
            return (values / scale).to(torch.float8_e4m3fn).float().mul(scale).reshape(x.shape)

        w = self.rand(160, 3680)
        x = self.rand(3, 47, 7360)
        x[0, 0] = 0
        a, b = x.float().chunk(2, -1)
        actual = project(x, pack(w), glu=True)
        expected = F.linear(rounded(F.silu(a) * b), rounded(w))
        self.assertEqual(actual.dtype, torch.half)
        self.assertTrue(torch.equal(actual[0, 0], torch.zeros_like(actual[0, 0])))
        self.assertLess((actual - expected).norm() / expected.norm(), 0.003)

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

    @torch.inference_mode()
    @requires_mx
    def test_mxfp8_fused_projection_inputs(self):
        from irodori_tts.opt_inference.kernels.sm12x.fused import gated_attention, norm
        from irodori_tts.opt_inference.kernels.sm12x.mxfp8 import pack, project

        x = self.rand(3, 47, 1280)
        gate = self.rand(3, 47, 5120)[..., 3840:]
        q = self.rand(3, 47, 20, 64)
        k = self.rand(3, 79, 20, 64)
        v = self.rand(*k.shape)
        mask = self.rand(3, 79) > 0
        w = pack(self.rand(256, 1280))
        mods = self.rand(3, 1280)
        r = self.rand(*x.shape)
        for weight in (w, (*w, self.rand(1280).abs().clamp(1, 2))):
            with self.subTest(calibrated=len(weight) == 3):

                def normalized(packed):
                    return norm(
                        x, mods, 1e-5, mod=True, residual=r.clone(), gate=mods[2], mx_weight=packed
                    )

                def attention(packed):
                    return gated_attention(q, k, v, mask, gate, mx_weight=packed)

                for fn in (normalized, attention):
                    ref = project(fn(None), weight)
                    self.assertTrue(torch.equal(project(fn(weight), weight), ref))

    @requires_mx
    @unittest.skipUnless(
        importlib.util.find_spec("cutlass") and importlib.util.find_spec("tvm_ffi"),
        "requires CuTe DSL with TVM FFI",
    )
    @torch.inference_mode()
    def test_mx_swiglu_boundaries_and_replay(self):
        from irodori_tts.opt_inference.kernels.sm12x import cute_swiglu, mxfp8
        from irodori_tts.opt_inference.plan import capture

        rows = 129
        x = self.rand(rows, 7360)
        smooth = x.new_ones(3680)

        def unpack(packed):
            data, sf = packed
            scale = sf.view(torch.uint8).view(-1, 29, 32, 4, 4)
            scale = scale.permute(0, 3, 2, 1, 4).reshape(-1, 116)[:rows]
            self.assertTrue((scale[:, -1] == 127).all())
            values = data[:rows].float().view(rows, 115, 32)
            return values * (scale[:, :-1, None].float() - 127).exp2(), scale

        for threads in (64, 128):
            graph, output = capture(cute_swiglu.pack, (x, smooth, threads), torch.cuda.Stream())
            # SiLU(32) rounds to 32. Probe each side of an E8M0 carry.
            x.zero_()
            smooth.fill_(1)
            x[:, :3680] = 32
            for i, exponent in enumerate((-10, 0, 8)):
                edge = x.new_tensor(14 * 2**exponent)
                x[i, 3680:3776:32] = torch.stack(
                    (
                        edge.nextafter(x.new_zeros(())),
                        edge,
                        edge.nextafter(x.new_tensor(float("inf"))),
                    )
                )
            graph.replay()
            actual, sf = unpack(output)
            for i, exponent in enumerate((-10, 0, 8)):
                self.assertEqual(sf[i, :3].tolist(), [127 + exponent] * 2 + [128 + exponent])
            _, triton_sf = unpack(mxfp8.pack(x, glu=True, smooth=smooth))
            self.assertTrue(torch.equal(sf, triton_sf))
            self.assertTrue((sf[3:, :-1] == 61).all())
            self.assertTrue((actual[3:] == 0).all())

            x.copy_(self.rand(*x.shape))
            smooth.copy_(self.rand(3680).abs().clamp(0.0625, 16))
            graph.replay()
            actual, _ = unpack(output)
            expected, _ = unpack(mxfp8.pack(x, glu=True, smooth=smooth))
            self.assertLess((actual - expected).norm() / expected.norm(), 0.001)

    @unittest.skipUnless(
        torch.version.cuda
        and int(torch.version.cuda.split(".")[0]) >= 13
        and importlib.util.find_spec("cutlass")
        and importlib.util.find_spec("tvm_ffi"),
        "requires CuTe DSL",
    )
    @torch.inference_mode()
    @requires_mx
    def test_mxfp8_b12x_replay(self):
        from unittest.mock import patch

        from irodori_tts.opt_inference.kernels.sm12x.mxfp8 import pack, project
        from irodori_tts.opt_inference.plan import capture

        stream = torch.cuda.Stream()
        for m, n, k in (
            (375, 5120, 1280),
            (1125, 7360, 1280),
            (1125, 1280, 1280),
            (375, 1280, 3680),
            (750, 1280, 3680),
            (750, 1280, 1280),
        ):
            x = self.rand(m, 2 * k if k == 3680 else k)
            w = pack(self.rand(n, k) * 0.02, for_export=True)
            if n == 7360:
                scales = w[1].view(torch.uint8).view(-1, 10, 32, 4, 4)
                self.assertTrue((scales[-1, :, :, 2:] == 127).all())
            if k == 3680:
                last = w[1].view(torch.uint8).view(-1, 29, 128, 4)[:, -1, :, -1]
                self.assertTrue((last == 127).all())
            if (m, k) == (375, 3680):
                w = (*w, self.rand(k).abs().clamp(1, 2))
            graph, y = capture(
                lambda a, b, glu: project(a, b, glu=glu, b12x=True), (x, w, k == 3680), stream
            )
            x.copy_(self.rand(*x.shape))
            graph.replay()
            self.assertEqual(y.dtype, torch.half)
            torch.testing.assert_close(y, project(x, w, glu=k == 3680), atol=0.001, rtol=0.001)
            if (m, k) == (750, 1280):
                with patch("irodori_tts.opt_inference.kernels.sm12x.mxfp8._HAS_SCALED_MM", False):
                    mixed = project(x, w, b12x=True)
                torch.testing.assert_close(mixed, y, atol=0.001, rtol=0.001)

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

    @requires_mx
    def test_gate_in_packed_attention_projection(self):
        from irodori_tts.opt_inference.kernels.sm12x.mxfp8 import pack, project

        x = self.rand(2, 53, 1280)
        gate = self.rand(2, 53, 5120)[..., 3840:]
        weight = pack(self.rand(160, 1280))
        y = project(x, weight, gate=gate)
        ref = project(x * gate.sigmoid(), weight)
        self.assertLess((y - ref).float().norm() / ref.float().norm(), 0.004)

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

    @torch.inference_mode()
    @requires_mx
    def test_quantized_attention_masked_context_and_replay(self):
        for precision in ("int8", "mxfp8"):
            with self.subTest(precision=precision):
                self.check_quantized_attention(precision)

    def check_quantized_attention(self, precision):
        from functools import partial

        from irodori_tts.opt_inference.kernels.core import qk
        from irodori_tts.opt_inference.kernels.sm12x.fused import gated_attention
        from irodori_tts.opt_inference.kernels.sm12x.mx_attention import (
            attention as quant_attention,
        )
        from irodori_tts.opt_inference.kernels.sm12x.mxfp8 import pack, project
        from irodori_tts.opt_inference.plan import capture

        attention = partial(quant_attention, qk_precision=precision)
        t = 77
        x = self.rand(3, t, 5120)
        start = torch.tensor([0, 87, 251], device="cuda")
        norm = SimpleNamespace(weight=x.new_ones(20, 64), eps=1e-5)
        attn = SimpleNamespace(q_norm=norm, k_norm=norm)
        weight = (*pack(self.rand(128, 1280) * 0.02), self.rand(1280).abs().clamp(1, 2))
        for length in (128, 147):
            kv = tuple(self.rand(3, length - t, 20, 64) for _ in range(2))
            mask = self.rand(3, length) > 0
            mask[0] = False
            mask[1, :64] = False
            q, k = qk(x, attn, start)
            k = torch.cat((k, kv[0]), 1)
            v = torch.cat((x[..., 2560:3840].view_as(q), kv[1]), 1)
            ref = gated_attention(q, k, v, mask, x[..., 3840:])
            y = attention(x, attn, start, mask, kv)
            if precision == "int8":
                self.assertTrue(torch.equal(y, quant_attention(x, attn, start, mask, kv)))
            self.assertEqual(y.dtype, torch.half)
            self.assertEqual(y[0].count_nonzero(), 0)
            self.assertLess((ref - y).norm() / ref.norm(), 0.07)
            for tensor in kv:
                tensor.masked_fill_(~mask[:, t:, None, None], 1000.0)
            self.assertTrue(torch.equal(y, attention(x, attn, start, mask, kv)))
            args = (x, attn, start, mask, kv, weight)
            graph, packed = capture(attention, args, torch.cuda.Stream())
            graph.replay()
            self.assertTrue(torch.equal(project(packed, weight), project(y, weight)))
            mask.fill_(True)
            start.add_(17)
            for tensor in kv:
                tensor.zero_()
            graph.replay()
            replay = project(packed, weight)
            eager = project(attention(*args), weight)
            self.assertTrue(torch.equal(replay, eager))
            self.assertGreater(replay[0].count_nonzero(), 0)

    @torch.inference_mode()
    @requires_mx
    def test_bucketed_attention_preserves_mixed_target_and_context_tiles(self):
        from irodori_tts.opt_inference.kernels.sm12x.mx_attention import attention
        from irodori_tts.opt_inference.plan import capture

        start = torch.tensor([42, 0], device="cuda")
        norm = SimpleNamespace(weight=self.rand(20, 64), eps=1e-5)
        attn = SimpleNamespace(q_norm=norm, k_norm=norm)
        x = self.rand(2, 96, 5120)
        kv = tuple(self.rand(2, 64, 20, 64) for _ in range(2))
        valid = self.rand(2, 160) > 0
        mask = valid.clone()
        frames = start.new_tensor([96])
        for precision in ("int8", "mxfp8"):

            def run(precision=precision):
                return attention(x, attn, start, mask, kv, qk_precision=precision, frames=frames)

            graph, y = capture(run, (), torch.cuda.Stream())
            for t in (96, 65, 77, 95):
                frames.fill_(t)
                mask.copy_(valid)
                mask[:, t + 64 :] = False
                graph.replay()
                ref = attention(
                    x[:, :t].contiguous(),
                    attn,
                    start,
                    mask[:, : t + 64].contiguous(),
                    kv,
                    qk_precision=precision,
                )
                torch.testing.assert_close(y[:, :t], ref, rtol=0.002, atol=0.001)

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
    @requires_mx
    def test_w4a8_export_uses_mxfp8_context(self):
        from irodori_tts.opt_inference.weights import _packed_linear
        from quantization.calibrate_conditioning import pack_conditioning

        roles = ("text", "speaker", "voice", "style", "latent")
        state = {
            f"blocks.0.attention.{op}_{role}.weight": self.rand(128, 128) / 16
            for role in roles
            for op in ("wk", "wv")
        }
        inputs = [
            {name: self.rand(n, 128) for name in ("text", "speaker", "voice", "style", "prefix")}
            for n in (64, 32)
        ]
        pack_conditioning(state, inputs, "w4a8")
        for role in roles:
            layer = _packed_linear(state, "context_kv." + role, 256, 128, "cuda", "w4a8")
            self.assertEqual(layer.packed[0].dtype, torch.float8_e4m3fn)
            self.assertEqual(layer.packed[1].dtype, torch.float8_e8m0fnu)
        self.assertFalse(state)

    @torch.inference_mode()
    @requires_mx
    def test_packed_context_preserves_layer_and_rotary_order(self):
        from irodori_tts.conditions import CONDITION_NAMES
        from irodori_tts.opt_inference.model import InferenceRMSNorm, OptimizedModel

        dense = SimpleNamespace(blocks=[])
        for _ in range(3):
            ln = InferenceRMSNorm(SimpleNamespace(weight=self.rand(2, 64), eps=1e-5))
            attn = SimpleNamespace(heads=2, head_dim=64, k_norm=ln)
            dense.blocks.append(SimpleNamespace(attention=attn))
        cond = SimpleNamespace()
        packed = SimpleNamespace(
            blocks=dense.blocks,
            context_kv={},
            context_norm=torch.stack([block.attention.k_norm.weight for block in dense.blocks]),
        )
        for i, name in enumerate((*CONDITION_NAMES, "latent")):
            x = self.rand(2, i + 2, 128)
            setattr(cond, "prefix" if name == "latent" else name, x)
            weights = []
            for op in ("wk_", "wv_"):
                for block in dense.blocks:
                    w = self.rand(128, 128) / 16
                    weights.append(w)
                    setattr(block.attention, op + name, lambda x, w=w: F.linear(x, w))
            packed.context_kv[name] = lambda x, w=torch.cat(weights): F.linear(x, w)
        cond.prefix_positions = (
            torch.arange(cond.prefix.size(1), device="cuda")[None, :].repeat(2, 1) * 4
        )
        reference = OptimizedModel.project_context(dense, cond)
        actual = OptimizedModel._packed_context(packed, cond)
        for layer, target in zip(actual, reference, strict=True):
            for y, expected in zip(layer, target, strict=True):
                torch.testing.assert_close(y, expected, rtol=0.003, atol=0.004)

    @torch.inference_mode()
    @requires_mx
    def test_synthesis_filter_edges_and_batch_boundaries(self):
        from irodori_tts.opt_inference.kernels.sm12x.mx_synthesis import synthesis
        from irodori_tts.opt_inference.kernels.sm12x.mxfp8 import pack

        k, c = 128, 64
        for s in (1, 10, 12):
            taps = 7 if s == 1 else 2 * s
            w = (self.rand(taps, c, k) * 0.05).to(torch.float8_e4m3fn).half()
            data, scales = pack(w.flatten(0, 1))
            center = self.rand(k)
            layer = SimpleNamespace(
                channels=c,
                kwargs={"stride": (1, s)},
                bias=self.rand(c),
                mx_data=data,
                mx_scale=scales,
                smooth=torch.ones_like(center),
                center=center,
                restore=(w.float() @ center.float()).half().flatten(),
                b12x=False,
            )
            for length in (1, 19):
                delta = self.rand(2, length, k).to(torch.float8_e4m3fn).half()
                delta[1].zero_()
                x = (delta + center).transpose(1, 2)
                y = synthesis(x, layer)
                if s == 1:
                    ref = F.conv1d(
                        x.float(), w.permute(1, 2, 0).float(), layer.bias.float(), padding=3
                    )
                else:
                    ref = F.conv_transpose1d(
                        x.float(),
                        w.permute(2, 1, 0).float(),
                        layer.bias.float(),
                        stride=s,
                        padding=s // 2,
                    )
                self.assertEqual(y.shape, ref.shape)
                self.assertTrue(y.transpose(1, 2).is_contiguous())
                self.assertLess((y - ref).norm() / ref.norm(), 0.002)

    @torch.inference_mode()
    @requires_mx
    def test_backbone_token_lookup(self):
        from irodori_tts.opt_inference.backbone import PackedEmbedding
        from quantization.emulation import mx
        from quantization.packing import pack_embedding, unpack_weight

        ids = torch.tensor([[0, 1, 23, 70], [70, 22, 1, 0]], device="cuda").T
        w = self.rand(71, 768) * 0.02
        w[0].zero_()
        for mode in ("mxfp8", "w4a8"):
            codes, scales = pack_embedding(w, mode)
            if mode == "mxfp8":
                codes = codes.view(torch.float8_e4m3fn)
                expected = mx(w)
            else:
                expected = unpack_weight(codes.cuda(), scales.cuda().T)
            table = PackedEmbedding(codes.cuda(), scales.cuda())
            self.assertTrue(torch.equal(table(ids), expected[ids]))

    def test_caption_calibration_selection(self):
        from unittest.mock import patch

        from quantization.caption_validation import PREFIX, apply_reference, validation_rows

        captions = [f"Voice: {i}" for i in range(7)] + [f"Style: {i}" for i in range(9)]
        self.assertEqual(
            validation_rows(captions),
            {"caption": ["Voice: 0", "Voice: 5"], "style": ["Style: 3", "Style: 8"]},
        )
        inputs = [("caption", 1), ("caption", 8), ("style", 1), ("style", 8)]
        key = PREFIX + "layers.0.attn.Wqkv.codes"
        text = "pretrained_text_backbone.backbone.layers.0.attn.Wqkv.codes"
        reference = {key: "old", text: "old"}
        fitted = {key: "new", text: "new"}
        prior = torch.full((4,), 0.05)
        current = torch.full((4,), 0.02)
        with patch("builtins.print"):
            apply_reference(fitted, reference, inputs, prior, current)
            self.assertEqual(fitted[key], "new")
            current[1] = 0.06
            apply_reference(fitted, reference, inputs, prior, current)
            self.assertEqual(fitted, {key: "old", text: "new"})
            current[1] = float("nan")
            with self.assertRaises(ArithmeticError):
                apply_reference(fitted, reference, inputs, prior, current)

    @torch.inference_mode()
    @requires_mx
    def test_mxfp8_reconstruction_preserves_swizzled_weight_scales(self):
        from irodori_tts.opt_inference.kernels.sm12x.mxfp8 import pack
        from quantization.calibrate_text import ReconstructionLinear
        from quantization.emulation import mx

        w = self.rand(256, 384) * 0.025
        smooth = self.rand(384).abs() + 0.5
        codes, scales = pack(w * smooth, for_export=True)
        state = {
            "layer.codes": codes.view(torch.uint8),
            "layer.scales": scales.view(torch.uint8),
            "layer.smooth": smooth,
        }
        layer = ReconstructionLinear("layer", state, "mxfp8")
        torch.testing.assert_close(layer.q, mx(w * smooth), atol=0, rtol=0)
        x = self.rand(2, 32, 384)
        torch.testing.assert_close(layer(x), F.linear(mx(x, smooth), layer.q))

    @torch.inference_mode()
    @requires_mx
    def test_weight_only_text_projection(self):
        from irodori_tts.opt_inference.backbone import WeightOnlyLinear
        from quantization.calibrate_backbones import fit
        from quantization.packing import unpack_weight

        w = self.rand(256, 128) * 0.02
        tensors, scores = fit(w, self.rand(256, 128), self.rand(96, 128), "w4a16")
        self.assertTrue(scores.isfinite().all())
        self.assertLessEqual(scores[1], scores[0])
        codes, scales, smooth = (tensors[k] for k in ("codes", "w4a16_scales", "smooth"))
        self.assertEqual(codes.shape, (256, 64))
        layer = WeightOnlyLinear(codes, scales, smooth)
        dense = unpack_weight(codes, scales.T)
        for rows in (1, 32, 65):
            x = self.rand(1, rows, 128)
            expected = F.linear(x / smooth, dense)
            actual = layer(x)
            self.assertEqual(actual.dtype, torch.half)
            self.assertLess((actual - expected).norm() / expected.norm(), 0.001)

    @torch.inference_mode()
    @requires_mx
    def test_backbone_projection_layouts(self):
        from irodori_tts.opt_inference.backbone import PackedLinear
        from quantization.calibrate_backbones import fit
        from quantization.emulation import mx
        from quantization.packing import unpack_weight

        w = self.rand(768, 768) * 0.02
        train, valid = self.rand(192, 768), self.rand(64, 768)
        x = self.rand(1, 32, 768)
        for mode in ("mxfp8", "w4a8"):
            if mode == "w4a8" and not importlib.util.find_spec("cutlass"):
                continue
            tensors, scores = fit(w, train, valid, mode)
            self.assertLessEqual(scores[1], scores[0])
            smooth, codes, scales = (tensors[name] for name in ("smooth", "codes", "scales"))
            if mode == "mxfp8":
                codes = codes.view(torch.float8_e4m3fn)
                weight = mx(w * smooth)
            else:
                linear = scales.reshape(6, 6, 32, 4, 4).permute(0, 3, 2, 1, 4).reshape(768, 24)
                weight = unpack_weight(codes, linear.T)
            layer = PackedLinear(codes, scales.view(torch.float8_e8m0fnu), smooth)
            expected = F.linear(mx(x, smooth), weight)
            self.assertLess((layer(x) - expected).norm() / expected.norm(), 0.002)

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
    @requires_mx
    def test_w4a8_mx_roundtrip_and_gated_projection(self):
        from irodori_tts.opt_inference.kernels.core import gated
        from quantization.emulation import Emulated, mx

        x = self.rand(2, 37, 128)
        x[0, :3] = 0
        x[1, :3] *= 2**-14
        s = self.rand(64).abs().clamp(0.125, 2)
        h = gated(x)
        blocks = (h.float() / s).view(-1, 32)
        scale = (blocks.abs().amax(1, True) / 448).clamp_min(1e-20).log2().ceil().exp2()
        expected = ((blocks / scale).to(torch.float8_e4m3fn).float() * scale).view_as(h).half()
        torch.testing.assert_close(mx(h, s), expected, atol=0, rtol=0)
        q = Emulated(self.rand(96, 64), s, self.rand(96, 32), self.rand(32, 64))
        ref = F.linear(expected, q.weight) + F.linear(F.linear(h, q.right), q.left)
        torch.testing.assert_close(q(h), ref)

    @requires_mx
    def test_mxfp4_calibration_roundtrip(self):
        from quantization.calibrate_mxfp4 import quant, search
        from quantization.calibration import projection
        from quantization.packing import pack_weight, runtime_tensors, unpack_weight

        w = self.rand(96, 192) * 0.03
        w[0].zero_()
        x = self.rand(384, 192)
        (
            (
                q,
                smooth,
                _,
                _,
                _,
            ),
            scores,
        ) = search(w, x, self.rand(128, 192), 96)
        self.assertIn("rotated_hadamard", scores)
        codes, scales = pack_weight(q)
        self.assertEqual(codes.shape, (96, 96))
        self.assertEqual(scales.shape, (6, 96))
        self.assertTrue(torch.equal(q, unpack_weight(codes, scales)))
        self.assertTrue(torch.equal(q, quant(q)))
        state = {f"0.{k}": v for k, v in runtime_tensors(q, smooth).items()}
        packed = projection(state, "0", w, 96)
        self.assertEqual(packed.codes.shape, (96, 128))
        self.assertEqual(packed.codes[:, 96:].count_nonzero(), 0)
        state["0.scales"][0] = 255
        with self.assertRaisesRegex(ValueError, "Invalid MXFP4"):
            projection(state, "0", w, 96)

    @unittest.skipUnless(importlib.util.find_spec("cutlass"), "requires CuTe DSL")
    @torch.inference_mode()
    @requires_mx
    def test_packed_w4a8_projection_and_replay(self):
        from irodori_tts.opt_inference.kernels.sm12x.mxfp8 import pack, project
        from irodori_tts.opt_inference.plan import capture
        from quantization.calibrate_mxfp4 import hadamard, interleave_heads, quant, rotate
        from quantization.calibration import projection
        from quantization.packing import runtime_tensors

        for n, k, m in ((1280, 1280, 375), (1280, 3680, 1125), (5120, 1280, 750)):
            w = quant(self.rand(n, k) * 0.02)
            w[0].zero_()
            smooth = self.rand(k).abs().clamp(0.5, 2)
            state = {f"0.{name}": v for name, v in runtime_tensors(w, smooth).items()}
            if k == 3680:
                state["0.rotation"] = hadamard(k // 32, w)
            elif n == 1280:
                state["0.rotation"] = hadamard(k // 32, w)
                state["0.perm"] = interleave_heads(k, w.device).int()
            if n == 5120:
                state["0.perm"] = torch.arange(k - 1, -1, -1, device="cuda", dtype=torch.int32)
            packed = projection(state, "0", w)
            self.assertEqual(packed.perm_width, 8 if n == k else 1)
            ref = pack(w)
            x = self.rand(1, m, k)
            graph, y = capture(project, (x, packed), torch.cuda.Stream())
            for _ in range(2):
                x.copy_(self.rand(*x.shape))
                graph.replay()
                self.assertTrue(torch.equal(y, project(x, packed)))
                raw = x if packed.perm is None else x.index_select(-1, packed.perm)
                if packed.rotation is not None:
                    self.assertIsNone(packed.smooth)
                    basis = state["0.rotation"] / smooth.view(-1, 32, 1)
                    expected = project(rotate(raw, basis), ref)
                elif packed.perm is not None:
                    expected = project(raw / smooth, ref)
                else:
                    expected = project(raw, (*ref, smooth))
                self.assertLess((y - expected).norm() / expected.norm(), 0.002)
                self.assertEqual(y[..., 0].count_nonzero(), 0)

    @unittest.skipUnless(importlib.util.find_spec("cutlass"), "requires CuTe DSL")
    @torch.inference_mode()
    @requires_mx
    def test_packed_w4a8_centered_convolution(self):
        from irodori_tts.opt_inference.kernels.sm12x.mxfp4 import convolution
        from irodori_tts.opt_inference.plan import ChannelsLastConv
        from quantization.calibrate_mxfp4 import hadamard, quant, rotate
        from quantization.calibration import projection
        from quantization.emulation import WINDOW
        from quantization.packing import runtime_tensors

        for c, taps, d in ((96, 7, 9), (96, 1, 1), (192, 1, 1), (384, 7, 3), (768, 7, 1)):
            layer = ChannelsLastConv(
                torch.nn.Conv1d(
                    c, c, taps, padding=taps // 2 * d, dilation=d, device="cuda", dtype=torch.half
                )
            )

            layer.smooth = self.rand(c).abs().clamp(0.5, 2)
            w = layer.weight.permute(0, 2, 3, 1).view(c, -1)
            w.copy_(quant(w))
            buffers = runtime_tensors(w, layer.smooth)
            state = {f"0.{name}": v for name, v in buffers.items()}
            packed = projection(state, "0", w, c)
            layer.mx_data, layer.mx_scale = packed.codes, packed.scales
            layer.mx_rotation = hadamard(c // 32, w)
            layer.mean_weight = w.view(c, taps, c).transpose(0, 1).reshape(-1, c)
            x = self.rand(2, 131, c)
            alpha = self.rand(c).abs() + 0.1
            skip = self.rand(*x.shape) if taps == 1 else None
            h = (x.float() + (x.float() * alpha).sin().square() / alpha).half()
            transformed = rotate(h / layer.smooth, layer.mx_rotation)
            center = torch.empty_like(transformed)
            phases = {96: 4, 192: 2}.get(c, 1)
            for j in range(0, x.size(1), WINDOW[c]):
                for p in range(phases):
                    rows = slice(j + p, j + WINDOW[c], phases)
                    center[:, rows] = transformed[:, rows].mean(1, keepdim=True)
            # Subtract the mean before rounding the deviations to E4M3.
            delta = (transformed.float() - center).reshape(-1, 32)
            scale = (delta.abs().amax(1, True) / 448).clamp_min(1e-20).log2().ceil().exp2()
            rounded = (delta / scale).to(torch.float8_e4m3fn).float() * scale
            hq = (center + rounded.view_as(center)).half()
            expected = F.conv1d(
                hq.transpose(1, 2),
                layer.weight.squeeze(2),
                layer.bias,
                padding=taps // 2 * d,
                dilation=d,
            ).transpose(1, 2)
            y = convolution(x, layer, alpha, skip)
            if skip is not None:
                y = y - skip
            self.assertLess((y - expected).norm() / expected.norm(), 0.002)

    @unittest.skipUnless(importlib.util.find_spec("cutlass"), "requires CuTe DSL")
    @torch.inference_mode()
    @requires_mx
    def test_mxfp4_restore_into_snake(self):
        from irodori_tts.opt_inference.kernels.sm12x.mxfp4 import convolution
        from irodori_tts.opt_inference.plan import ChannelsLastConv
        from quantization.calibrate_mxfp4 import hadamard, quant
        from quantization.calibration import projection
        from quantization.packing import runtime_tensors

        def build(c, taps, d):
            layer = ChannelsLastConv(
                torch.nn.Conv1d(
                    c, c, taps, padding=taps // 2 * d, dilation=d, device="cuda", dtype=torch.half
                )
            )
            w = layer.weight.permute(0, 2, 3, 1).view(c, -1)
            buffers = runtime_tensors(quant(w), w.new_ones(c))
            p = projection({f"0.{k}": v for k, v in buffers.items()}, "0", w, c)
            self.assertIsNone(p.smooth)
            layer.mx_data, layer.mx_scale = p.codes, p.scales
            layer.mx_rotation = hadamard(c // 32, w)
            layer.mean_weight = w.view(c, taps, c).transpose(0, 1).reshape(-1, c)
            return layer

        for c, d in ((96, 9), (192, 3), (384, 1), (768, 9)):
            conv, out = build(c, 7, d), build(c, 1, 1)
            x = self.rand(2, 131, c)
            alpha = self.rand(c).abs() + 0.1
            h = convolution(x, conv, alpha)
            expected = convolution(h, out, alpha, skip=x)
            previous = convolution(x, conv, alpha, defer=True)
            y = convolution(x, out, alpha, skip=x, previous=previous)
            self.assertTrue(torch.equal(y, expected))
            for b, t in ((1, 131), (2, 128)):
                skip = x[:b, :t].contiguous()
                src = h[:b, :t].contiguous()
                ref = convolution(src, out, alpha) + skip
                fused = convolution(src, out, alpha, skip=skip)
                self.assertTrue(torch.equal(fused, ref))

    @torch.inference_mode()
    @requires_mx
    def test_w4a8_local_hessian_and_correction(self):
        from quantization.calibrate_mxfp8 import e2m1
        from quantization.calibrate_w4a8 import correction, local_hessian

        w = self.rand(67, 64) * 0.03
        w[0].zero_()
        x = self.rand(257, 64)
        x[:, 16:32] = 0
        q = local_hessian(w, x)
        # Each output block must lie on a single NVFP4 grid.
        scales = torch.arange(1, 127, device="cuda", dtype=torch.uint8).view(torch.float8_e4m3fn)
        scales = scales.float().view(-1, 1, 1) * (w.abs().max().float() / (448 * 6))
        possible = (e2m1(w.reshape(-1, 16).float() / scales) * scales).half()
        self.assertTrue((possible == q.view(-1, 16)).all(-1).any(0).all())
        before = F.linear(x, w - q)
        left, right = correction(w - q, x)
        after = before - F.linear(F.linear(x, right), left)
        self.assertLess(after.norm(), before.norm() * 0.7)

    @torch.inference_mode()
    @requires_mx
    def test_centered_mx_partial_windows_and_quiet_carrier(self):
        from quantization.emulation import centered_mx, mx

        for channels, block in ((96, 64), (192, 32), (384, 8), (768, 4)):
            x = self.rand(2, 2 * block + 3, channels)
            x[1] += 6
            s = torch.ones(channels, device=x.device, dtype=x.dtype)
            s[::2] = 2
            y = centered_mx(x, s)
            parts = []
            for window in x.split(block, dim=1):
                scaled = window.float() / s
                offset = scaled.mean(1, keepdim=True).half().float()
                # Residuals go directly from registers to E4M3, with no FP16 rounding step.
                blocks = (scaled - offset).reshape(-1, 32)
                factor = (blocks.abs().amax(1, True) / 448).clamp_min(1.0e-20).log2().ceil().exp2()
                delta = (blocks / factor).to(torch.float8_e4m3fn).float() * factor
                parts.append((delta.view_as(scaled) + offset).half())
            torch.testing.assert_close(y, torch.cat(parts, dim=1), rtol=0, atol=0)
            self.assertTrue(torch.equal(y[0], centered_mx(x[:1], s)[0]))
        # A four-sample ripple straddles a rounding threshold on a DC offset.
        phase = x.new_tensor([0.004, 0, -0.004, 0])
        x = (1.0625 + phase.repeat(32)).view(1, -1, 1).expand(1, -1, 96)
        s = x.new_ones(96)
        self.assertLess((centered_mx(x, s) - x).norm(), (mx(x, s) - x).norm() * 0.02)

    @torch.inference_mode()
    @requires_mx
    def test_native_centered_decoder_partial_windows(self):
        from irodori_tts.opt_inference.kernels.sm12x.mx_decoder import (
            _conv,
            _pointwise,
            convolution,
        )
        from irodori_tts.opt_inference.plan import ChannelsLastConv, Snake, SnakeResidual
        from quantization.calibration import pack_conv
        from quantization.emulation import centered_mx, mx

        for c, dilation in ((96, 9), (192, 3), (384, 1), (768, 9)):
            layers = torch.nn.Sequential()
            for taps, d in ((7, dilation), (1, 1)):
                layers.append(Snake(SimpleNamespace(alpha=self.rand(1, c, 1).abs() + 0.1)))
                layer = ChannelsLastConv(
                    torch.nn.Conv1d(
                        c,
                        c,
                        taps,
                        dilation=d,
                        padding=taps // 2 * d,
                        device="cuda",
                        dtype=torch.half,
                    )
                )
                w = layer.weight.permute(0, 2, 3, 1).view(c, -1)
                w.copy_(mx(self.rand(*w.shape) * (taps * c) ** -0.5))
                layer.bias.copy_(self.rand(c) * 0.01)
                layer.smooth = self.rand(c).abs().clamp(1, 2)

                layers.append(layer)
            block = SnakeResidual(layers)
            x = self.rand(2, 131, c).transpose(1, 2)
            x[1] += 1

            def reference(layer, x):
                return layer(centered_mx(x.transpose(1, 2), layer.smooth).transpose(1, 2))

            ref = reference(layers[3], layers[2](reference(layers[1], layers[0](x)))) + x
            for activation, layer in ((layers[0], layers[1]), (layers[2], layers[3])):
                pack_conv(layer)
                expected = reference(layer, activation(x))
                actual = convolution(x.transpose(1, 2), layer, activation.alpha).transpose(1, 2)
                self.assertLess((actual - expected).norm() / expected.norm(), 0.0015)
                if layer is layers[3] and c <= 192:
                    skip = self.rand(2, 131, c)
                    added = convolution(x.transpose(1, 2), layer, activation.alpha, skip=skip)
                    self.assertLess(
                        (added - skip - expected.transpose(1, 2)).norm() / expected.norm(), 0.0015
                    )
            y = block(x)
            # The second activation can cross an E4M3 rounding boundary after
            # the mean and deviation projections are accumulated separately.
            self.assertLess((y - ref).norm() / ref.norm(), 0.005)
            # Keep the mean projection's GEMM shape fixed when testing clip isolation.
            x[1].zero_()
            self.assertTrue(torch.equal(y[:1], block(x)[:1]))
            single = block(x[:1])
            self.assertLess((single - y[:1]).norm() / single.norm(), 0.003)
        for kernel in (_conv, _pointwise):
            compiled = kernel.device_caches[torch.cuda.current_device()][0].values()
            instructions = [
                line for k in compiled for line in k.asm["ptx"].splitlines() if "mma.sync" in line
            ]
            self.assertTrue(instructions)
            self.assertTrue(all("block_scale" in line and "ue8m0" in line for line in instructions))

    @torch.inference_mode()
    @requires_mx
    def test_w8a8_decoder_dilated_convolution(self):
        from irodori_tts.opt_inference.plan import ChannelsLastConv
        from quantization.calibrate_w8a8 import fit, patches
        from quantization.emulation import mx

        c, t = 96, 131
        x = self.rand(1, t, c).transpose(1, 2)
        for taps, dilation in ((1, 1), (7, 9)):
            with self.subTest(taps=taps):
                conv = ChannelsLastConv(
                    torch.nn.Conv1d(
                        c,
                        c,
                        taps,
                        dilation=dilation,
                        padding=(taps // 2) * dilation,
                        device="cuda",
                        dtype=torch.half,
                        bias=False,
                    )
                )
                weight = conv.weight.permute(0, 2, 3, 1).view(c, -1)
                weight.copy_(self.rand(*weight.shape) * 0.02)
                sample = patches(x, taps, dilation, count=t)
                target = F.linear(sample, weight)
                torch.testing.assert_close(target, conv(x)[0].T, atol=0.002, rtol=0.001)
                q, smooth = fit(weight, sample[:90], sample[90:], c)
                self.assertTrue(torch.equal(q, mx(q)))
                quantized = F.linear(mx(sample, smooth.repeat(taps)), q)
                direct = F.linear(mx(sample), mx(weight))
                self.assertLessEqual(
                    (quantized - target)[90:].norm(), (direct - target)[90:].norm()
                )
                weight.copy_(q)
                rounded = mx(x.transpose(1, 2), smooth).transpose(1, 2)
                torch.testing.assert_close(quantized, conv(rounded)[0].T, atol=0.002, rtol=0.001)

    @requires_mx
    def test_calibration_scales_and_zero_channels(self):
        from irodori_tts.opt_inference.kernels.sm12x.mxfp8 import pack, project
        from quantization.calibrate_mxfp8 import fit, simulated

        x = self.rand(131, 128)
        w = self.rand(160, 128) * 0.02
        x[:, :32] = 0
        w[:8] = 0
        q, s = fit(w, x, 8)
        self.assertTrue(((s >= 1) & (s < 2)).all())
        y = project(x, (*pack(q), s))
        expected = F.linear(x, w)
        self.assertLess((y - expected).norm() / expected.norm(), 0.05)
        q, s = fit(w, x, 4)
        y = simulated(x, (q, s))
        self.assertLess((y - expected).norm() / expected.norm(), 0.12)

    @torch.inference_mode()
    @requires_mx
    def test_emulated_artifact_and_refinement(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        from quantization.calibrate_w4a8 import calibrate
        from quantization.calibration import load
        from quantization.emulation import projection

        w = self.rand(64, 96) * 0.04
        train, valid, test = self.rand(3, 256, 96)
        train[:, :16] = 0
        with TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "checkpoint"
            checkpoint.write_bytes(b"test")
            path = str(Path(directory) / "weights.safetensors")
            calibrate(checkpoint, [("0.0", w, train, valid, test)], output=path)
            state = load("model", checkpoint, "w4a8", path)
            for corrected in (False, True):
                q = projection(state, "0.0", w, corrected)
                self.assertEqual(q.left is not None, corrected)
                ref = F.linear(test, w)
                self.assertLess((q(test) - ref).norm() / ref.norm(), 0.12)
            checkpoint.write_bytes(b"different")
            with self.assertRaisesRegex(ValueError, "does not match"):
                load("model", checkpoint, "w4a8", path)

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
        plan.mx_attention_layers = 10
        self.assertEqual(plan.velocity_shape(model, x, 39), (768, 64, True))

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
