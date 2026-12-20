"""Masking, tail handling and graph replay checks for paired kernels."""

import importlib.util
import unittest
from types import SimpleNamespace

import torch


@unittest.skipUnless(
    torch.cuda.is_available()
    and torch.version.cuda
    and torch.cuda.get_device_capability()[0] == 12
    and importlib.util.find_spec("cutlass")
    and importlib.util.find_spec("triton"),
    "requires SM12x, Triton and CuTe DSL",
)
class KernelExperiments(unittest.TestCase):
    @torch.inference_mode()
    def test_centered_decoder_tail(self):
        from irodori_tts.opt_inference.kernels.sm12x import cute_decoder
        from irodori_tts.opt_inference.kernels.sm12x.mx_decoder import WINDOW, _centered_mx

        rng = torch.Generator(device="cuda").manual_seed(72)
        for width, block in WINDOW.items():
            t = block + 3
            x = torch.randn(2, t, width, device="cuda", dtype=torch.half, generator=rng)
            x[..., :32] = 0
            alpha = x.new_full((width,), 0.75)
            smooth = x.new_full((width,), 1.5)
            q = torch.empty_like(x, dtype=torch.float8_e4m3fn)
            scales = x.new_empty((2, width // 32, t), dtype=torch.uint8)
            means = x.new_empty((2, 2, width))
            _centered_mx[(2 * (width // 32), 2)](
                x,
                smooth,
                q,
                t,
                width,
                block,
                scales,
                means,
                alpha,
                num_warps=8 if block == 64 else 1,
            )

            def dequant(data, sf, t=t):
                return (
                    data.float().view(2, t, -1, 32)
                    * (sf.transpose(1, 2).float() - 127).exp2()[..., None]
                )

            ref = dequant(q, scales)
            aq, asc, am = [torch.empty_like(z) for z in (q, scales, means)]
            groups = {768: 4, 384: 2, 192: 1, 96: 1}[width]
            _centered_mx[(2 * (width // 32 // groups), 2)](
                x,
                smooth,
                aq,
                t,
                width,
                block,
                asc,
                am,
                alpha,
                groups,
                num_warps=1 if groups > 1 else 4,
            )
            torch.testing.assert_close(am, means, atol=0.001, rtol=0.001)
            self.assertLess((dequant(aq, asc) - ref).norm() / ref.norm(), 0.005)
            for warps in (2, 4):
                am.fill_(float("nan"))
                cute_decoder.pack(x, alpha, smooth, aq, asc, am, warps)
                torch.testing.assert_close(am, means, atol=0.001, rtol=0.001)
                self.assertTrue(torch.equal(asc[:, 0], scales[:, 0]))
                self.assertLess((dequant(aq, asc) - ref).norm() / ref.norm(), 0.005)

    @torch.inference_mode()
    def test_cute_snake_and_multiwarp_norm(self):
        from irodori_tts.opt_inference.kernels import core, cute_fusions

        x = torch.randn(2, 97, 768, device="cuda", dtype=torch.half)
        alpha = x.new_full((1, 768, 1), 0.75)
        for bias in (None, x.new_full((768,), 0.125)):
            expected = core.snake(x.transpose(1, 2), alpha, bias)
            y = cute_fusions.snake(x, alpha, bias)
            torch.testing.assert_close(y.transpose(1, 2), expected, atol=0.001, rtol=0.001)

        x = torch.randn(97, 1280, device="cuda", dtype=torch.half)
        r = torch.randn_like(x)
        w = torch.randn_like(x[:3])
        gate = w[2]
        ref = r.clone()
        expected = core.norm(x, w, 1.0e-5, mod=True, residual=ref, gate=gate)
        for threads in (160, 320):
            residual = r.clone()
            out = cute_fusions.norm(x, residual, gate, w, threads, 1.0e-5)
            torch.testing.assert_close(out, expected, atol=0.002, rtol=0.002)
            torch.testing.assert_close(residual, ref, atol=0.002, rtol=0.002)

    @torch.inference_mode()
    def test_query_mean_restores_logits(self):
        from benchmarks.mx_qcenter import attention

        # Non-rotary heads have constant Q within a tile. Centering removes
        # the entire query, so the correction alone must select the right key.
        t = 1025
        x = torch.zeros(1, t, 5120, device="cuda", dtype=torch.half)
        signs = (1 - 2 * (torch.arange(t, device="cuda") // 64 % 2)).half()
        x[0, :, 640:1280] = signs[:, None]
        norm = SimpleNamespace(weight=x.new_ones(1280), eps=1.0e-5)
        attn = SimpleNamespace(q_norm=norm, k_norm=norm)
        ctx = x.new_ones(1, 2, 20, 64)
        ctx[:, 1].neg_()
        mask = x.new_zeros(1, t + 2, dtype=torch.bool)
        mask[:, -2:] = True
        start = x.new_zeros(1, dtype=torch.long)
        out = attention(x, attn, start, mask, (ctx, ctx))
        expected = (0.5 * signs[:, None]).expand(-1, 640)
        torch.testing.assert_close(out[0, :, 640:], expected, atol=0.001, rtol=0)

    @torch.inference_mode()
    def test_query_tail_empty_rows_and_context_holes(self):
        from benchmarks import mx_qcenter, sage
        from irodori_tts.opt_inference.kernels import core, cute_fusions
        from irodori_tts.opt_inference.kernels.sm12x import cute_attention
        from irodori_tts.opt_inference.kernels.sm12x.mxfp8 import pack, project
        from irodori_tts.opt_inference.plan import capture

        rng = torch.Generator(device="cuda").manual_seed(373)

        def rand(*shape):
            return torch.randn(*shape, device="cuda", dtype=torch.half, generator=rng)

        x = rand(3, 67, 5120)
        ctx = (rand(3, 29, 20, 64), rand(3, 29, 20, 64))
        mask = rand(3, 96) > 0
        mask[0] = False
        mask[1, :64] = False
        start = torch.tensor([0, 31, 66], device="cuda")
        norm = SimpleNamespace(weight=x.new_ones(1280), eps=1.0e-5)
        attn = SimpleNamespace(q_norm=norm, k_norm=norm)
        padded = tuple(torch.nn.functional.pad(z, (0, 0, 0, 0, 67, 0)) for z in ctx)
        q, k = core.qk(x, attn, start, padded)
        ref = core.gated_attention(q, k, padded[1], mask, x[..., 3840:])
        q, k = cute_fusions.qk(x, attn, start, padded)
        out = cute_attention.attention(q, k, padded[1], mask, x)
        self.assertEqual(out[0].count_nonzero(), 0)
        graph, repeated = capture(
            cute_attention.attention, (q, k, padded[1], mask, x), torch.cuda.Stream()
        )
        graph.replay()
        self.assertTrue(torch.equal(repeated, out))
        mask.logical_not_()
        graph.replay()
        self.assertTrue(torch.equal(repeated, cute_attention.attention(q, k, padded[1], mask, x)))
        mask.logical_not_()
        self.assertLess((out - ref).float().norm() / ref.float().norm(), 0.003)
        args = (x, attn, start, mask, ctx)
        center_out = mx_qcenter.attention(*args)
        self.assertEqual(center_out[0].count_nonzero(), 0)
        self.assertLess((center_out - ref).float().norm() / ref.float().norm(), 0.07)
        weight = (*pack(rand(128, 1280) * 0.02), rand(1280).abs() + 1)
        graph, packed = capture(mx_qcenter.attention, (*args, weight), torch.cuda.Stream())
        graph.replay()
        self.assertTrue(torch.equal(project(packed, weight), project(center_out, weight)))
        x.neg_()
        graph.replay()
        self.assertTrue(
            torch.equal(project(packed, weight), project(mx_qcenter.attention(*args), weight))
        )
        x.neg_()
        for center in (False, True):
            for fp8 in (False, True):

                def run(value, center=center, fp8=fp8):
                    return sage.attention(value, attn, start, mask, ctx, center=center, fp8=fp8)

                graph, out = capture(run, (x,), torch.cuda.Stream())
                graph.replay()
                self.assertEqual(out[0].count_nonzero(), 0)
                self.assertLess(
                    (out - ref).float().norm() / ref.float().norm(), 0.06 if fp8 else 0.02
                )
                x.neg_()
                graph.replay()
                self.assertTrue(torch.equal(out, run(x)))
                x.neg_()
