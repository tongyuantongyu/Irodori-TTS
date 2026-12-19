"""Device selection, tuning policy and ready-to-run weight formats."""

import importlib.util
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from irodori_tts.devices import list_available_runtime_precisions, resolve_runtime_dtype
from irodori_tts.opt_inference.weights import FORMAT, PREFIX, check_header, load_projections


class DeviceTests(unittest.TestCase):
    def test_optimized_precision_dispatch(self):
        device = torch.device("cuda")
        for major, minor, modes in (
            (7, 5, []),
            (8, 0, ["fp16"]),
            (8, 9, ["fp16"]),
            (9, 0, ["fp16"]),
            (10, 0, ["fp16"]),
            (12, 0, ["fp16"]),
            (12, 1, ["fp16"]),
            (13, 0, ["fp16"]),
        ):
            with (
                self.subTest(major=major, minor=minor),
                patch.object(torch.version, "cuda", "13.4"),
                patch.object(torch.cuda, "get_device_capability", return_value=(major, minor)),
                patch("irodori_tts.devices.resolve_runtime_device", return_value=device),
            ):
                self.assertEqual(
                    list_available_runtime_precisions(device), ["fp32", "bf16", *modes]
                )
                for name in ("fp16",):
                    if name in modes:
                        self.assertIs(
                            resolve_runtime_dtype(precision=name, device=device), torch.half
                        )
                    else:
                        with self.assertRaises(ValueError):
                            resolve_runtime_dtype(precision=name, device=device)
        self.assertEqual(list_available_runtime_precisions("cpu"), ["fp32"])

    def test_header_rejects_mismatched_components_and_precisions(self):
        metadata = {"irodori_format": FORMAT, "component": "codec", "precision": "fp16"}
        check_header(metadata, "codec", "fp16")
        for component, mode in (("model", "fp16"), ("codec", "fp32")):
            with self.assertRaises(ValueError):
                check_header(metadata, component, mode)


@unittest.skipUnless(importlib.util.find_spec("triton"), "requires Triton")
class PackedTests(unittest.TestCase):
    def test_direct_load_does_not_quantize(self):
        layer = SimpleNamespace(
            attention=SimpleNamespace(wq=SimpleNamespace(in_features=128)),
            mlp=SimpleNamespace(w1=SimpleNamespace(out_features=96)),
        )
        model = SimpleNamespace(device="cpu", blocks=[layer])
        state = {}
        for j, (n, k) in enumerate(((512, 128), (128, 128), (192, 128), (128, 96))):
            state[f"{PREFIX}0.{j}.weight"] = torch.zeros(n, k, dtype=torch.half)
        result = load_projections(model, state.copy(), "fp16")[0]
        self.assertEqual(len(result), 4)
        self.assertEqual(result[0].data_ptr(), state[PREFIX + "0.0.weight"].data_ptr())
        state.pop(next(iter(state)))
        with self.assertRaises(ValueError):
            load_projections(model, state, "fp16")
