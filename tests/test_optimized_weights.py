"""Device selection, tuning policy and ready-to-run weight formats."""

import importlib.util
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from irodori_tts.devices import list_available_runtime_precisions, resolve_runtime_dtype
from irodori_tts.opt_inference.weights import FORMAT, PREFIX, check_header, load_projections


class ExportTests(unittest.TestCase):
    def test_raw_model_rejected_before_loading_weights(self):
        from irodori_tts.inference_runtime import InferenceRuntime, RuntimeKey

        with (
            patch(
                "irodori_tts.inference_runtime.resolve_runtime_device",
                return_value=torch.device("cuda"),
            ),
            patch("irodori_tts.inference_runtime.resolve_runtime_dtype", return_value=torch.half),
            patch("irodori_tts.checkpoint.read_safetensors_metadata", return_value={}),
            patch("irodori_tts.inference_runtime.load_checkpoint") as load,
        ):
            for precision in ("fp16", "mxfp8", "w4a8"):
                for source in ("raw.safetensors", "raw.pt"):
                    with (
                        self.subTest(precision=precision, source=source),
                        self.assertRaisesRegex(ValueError, "quantization.export"),
                    ):
                        InferenceRuntime.from_key(
                            RuntimeKey(source, "cuda", model_precision=precision)
                        )
            load.assert_not_called()

    def test_raw_codec_rejected_before_download(self):
        from irodori_tts.codec import DACVAECodec

        for precision in (None, "mxfp8", "w4a8"):
            with (
                self.subTest(precision=precision),
                self.assertRaisesRegex(ValueError, "quantization.export"),
            ):
                DACVAECodec.load(
                    repo_id="owner/raw",
                    device="cuda",
                    dtype=torch.half,
                    decoder_precision=precision,
                )


class DeviceTests(unittest.TestCase):
    def test_optimized_precision_dispatch(self):
        device = torch.device("cuda")
        for major, minor, modes in (
            (7, 5, []),
            (8, 0, ["fp16"]),
            (8, 9, ["fp16"]),
            (9, 0, ["fp16"]),
            (10, 0, ["fp16"]),
            (12, 0, ["fp16", "mxfp8", "w4a8"]),
            (12, 1, ["fp16", "mxfp8", "w4a8"]),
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
                for name in ("fp16", "mxfp8", "w4a8", "w4a8-emu"):
                    if name in modes:
                        self.assertIs(
                            resolve_runtime_dtype(precision=name, device=device), torch.half
                        )
                    else:
                        with self.assertRaises(ValueError):
                            resolve_runtime_dtype(precision=name, device=device)
        self.assertEqual(list_available_runtime_precisions("cpu"), ["fp32"])

    def test_header_rejects_mismatched_components_and_precisions(self):
        metadata = {"irodori_format": FORMAT, "component": "codec", "precision": "w4a8"}
        check_header(metadata, "codec", "w4a8")
        for component, mode in (("model", "w4a8"), ("codec", "fp16")):
            with self.assertRaises(ValueError):
                check_header(metadata, component, mode)


@unittest.skipUnless(importlib.util.find_spec("triton"), "requires Triton")
class PackedTests(unittest.TestCase):
    def test_mixed_backbone_packing_and_loading(self):
        from irodori_tts.opt_inference.weights import _load_backbones
        from quantization.export import _pack_backbones

        model = torch.nn.Module()
        modes = {"text": "mxfp8", "caption": "w4a8"}
        for kind in modes:
            module = torch.nn.Module()
            module.backbone = torch.nn.Sequential(
                torch.nn.Embedding(16, 128), torch.nn.Linear(128, 128, bias=False)
            ).half()
            setattr(model, f"pretrained_{kind}_backbone", module)

        def calibration(component, source, mode, path=None):
            tensors = {}
            if component == "text":
                self.assertEqual(mode, "mxfp8")
                prefix = "pretrained_text_backbone.backbone.0"
                tensors[prefix + ".codes"] = torch.ones(16, 128, dtype=torch.uint8)
                tensors[prefix + ".scales"] = torch.full((16, 4), 127, dtype=torch.uint8)
            for kind in ("text",) if component == "text" else modes:
                key = f"pretrained_{kind}_backbone.backbone.1"
                width = 128 if mode == "mxfp8" else 64
                tensors[key + ".codes"] = torch.zeros(128, width, dtype=torch.uint8)
                tensors[key + ".scales"] = torch.full((512,), 127, dtype=torch.uint8)
                tensors[key + ".smooth"] = torch.ones(128, dtype=torch.half)
            return tensors

        def embedding(w, mode):
            width = 128 if mode == "mxfp8" else 64
            return torch.zeros(16, width, dtype=torch.uint8), torch.ones(16, 4, dtype=torch.uint8)

        state = {}
        with (
            patch("quantization.export.load", side_effect=calibration),
            patch("quantization.export.pack_embedding", side_effect=embedding),
            patch("irodori_tts.opt_inference.weights.resolve_runtime_dtype"),
            patch("irodori_tts.opt_inference.backbone.has_b12x", return_value=False),
        ):
            _pack_backbones(
                model, None, "w4a8", None, state, set(), "mxfp8", None, None, text_fit=False
            )
            key = "pretrained_text_backbone.backbone.0.codes"
            self.assertFalse(state[key].any())
            state.clear()
            _pack_backbones(model, None, "w4a8", None, state, set(), "mxfp8", None, None)
            self.assertTrue(state[key].all())
            _load_backbones(model, state, "w4a8", {}, torch.device("cpu"))
        self.assertFalse(state)
        for kind, mode in modes.items():
            embedding, projection = getattr(model, f"pretrained_{kind}_backbone").backbone
            dtype = torch.float8_e4m3fn if mode == "mxfp8" else torch.uint8
            self.assertEqual(embedding.codes.dtype, dtype)
            self.assertEqual(projection.packed[0].dtype, dtype)

    @unittest.skipUnless(importlib.util.find_spec("dacvae"), "requires DACVAE")
    def test_decoder_prunes_only_auxiliary_pairs(self):
        from dacvae.model.dacvae import DecoderBlock

        from irodori_tts.opt_inference.plan import prepare_codec

        layer = DecoderBlock(96, 48, stride=2, stride_wm=2)
        prepare_codec(layer, fast_decoder=True)
        used = {int(k.split(".")[1]) for k in layer.state_dict()}
        self.assertEqual(used, {0, 1, 4, 5, 8})
        self.assertEqual(len(layer.block), 12)

    def test_calibration_paths(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        from quantization import calibration

        with TemporaryDirectory() as directory:
            root = Path(directory) / "calibration"
            with patch.object(calibration, "CALIBRATION_DIR", root):
                for component, mode, name in (
                    ("model", "mxfp8", "sm120_scales.safetensors"),
                    ("text", "mxfp8", "sm120_mxfp8_text.safetensors"),
                    ("model", "mxfp4", "sm120_mxfp4_model.safetensors"),
                    ("codec", "mxfp4", "sm120_mxfp4_codec.safetensors"),
                    ("codec", "w8a8", "sm120_w8a8_codec.safetensors"),
                    ("codec", "w4a8", "experimental/sm120_w4a8_codec.safetensors"),
                ):
                    path = calibration.calibration_output(component, mode)
                    self.assertEqual(path, root / name)
                    self.assertEqual(path, calibration.artifact(component, mode))
                    self.assertTrue(path.parent.is_dir())

                custom = Path(directory) / "custom" / "model.safetensors"
                self.assertEqual(calibration.calibration_output("model", "mxfp4", custom), custom)
                self.assertTrue(custom.parent.is_dir())

    def test_direct_load_does_not_quantize(self):
        layer = SimpleNamespace(
            attention=SimpleNamespace(wq=SimpleNamespace(in_features=128)),
            mlp=SimpleNamespace(w1=SimpleNamespace(out_features=96)),
        )
        model = SimpleNamespace(device="cpu", blocks=[layer])
        for mode in ("fp16", "mxfp8", "w4a8"):
            state = {}
            for j, (n, k) in enumerate(((512, 128), (128, 128), (192, 128), (128, 96))):
                key = f"{PREFIX}0.{j}."
                if mode == "fp16":
                    state[key + "weight"] = torch.zeros(n, k, dtype=torch.half)
                else:
                    state[key + "codes"] = torch.zeros(
                        n, k if mode == "mxfp8" else 64, dtype=torch.uint8
                    )
                    state[key + "scales"] = torch.full(
                        (((n + 127) // 128) * 512,), 127, dtype=torch.uint8
                    )
                    state[key + "smooth"] = torch.ones(k, dtype=torch.half)
            with patch(
                "irodori_tts.opt_inference.kernels.sm12x.mxfp8.pack", side_effect=AssertionError
            ):
                result = load_projections(model, state.copy(), mode)[0]
            self.assertEqual(len(result), 4)
            if mode == "fp16":
                self.assertEqual(result[0].data_ptr(), state[PREFIX + "0.0.weight"].data_ptr())
            else:
                self.assertEqual(result[0][0].data_ptr(), state[PREFIX + "0.0.codes"].data_ptr())
                self.assertEqual(result[0][1].dtype, torch.float8_e8m0fnu)
            state.pop(next(iter(state)))
            with self.assertRaises(ValueError):
                load_projections(model, state, mode)
