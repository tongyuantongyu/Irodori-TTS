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
    def test_query_tail_empty_rows_and_context_holes(self):
        from irodori_tts.opt_inference.kernels import core, cute_fusions
        from irodori_tts.opt_inference.kernels.sm12x import cute_attention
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
