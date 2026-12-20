"""Local source selection and component-level loading from standalone exports."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors.torch import save_file

from irodori_tts.model_sources import MANUAL, ModelSources
from irodori_tts.opt_inference.weights import FORMAT, _replace_parts, replace_model_parts


class SourceTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()
        self.path = self.root / "weights.safetensors"

    def export(self, state, component="model", config=None):
        save_file(
            state,
            self.path,
            metadata={
                "irodori_format": FORMAT,
                "component": component,
                "precision": "w4a8",
                "config_json": json.dumps(config or {}),
            },
        )

    def catalog(self, **sources):
        path = self.root / "sources.json"
        path.write_text(json.dumps(sources), encoding="utf-8")
        return ModelSources.read(path)

    def test_skip_uninstalled_and_reject_ambiguous_or_wrong_components(self):
        self.export({"a": torch.ones(1)})
        with self.assertWarnsRegex(UserWarning, "missing"):
            catalog = self.catalog(local={"model": ["missing.safetensors", self.path.name]})
        self.assertEqual(catalog.models, {"local": {"w4a8": str(self.path)}})
        self.assertEqual(catalog.variants("local", MANUAL), (catalog.models["local"], None))
        self.assertEqual(catalog.variants(MANUAL, MANUAL), (None, None))
        with self.assertRaisesRegex(ValueError, "Two model"):
            self.catalog(local={"model": [self.path.name, self.path.name]})
        with self.assertRaisesRegex(ValueError, "codec"):
            self.catalog(local={"codec": self.path.name})
        with self.assertRaisesRegex(ValueError, "available model precision"):
            catalog.resolve(
                {"model_source": "local", "codec_source": MANUAL, "model_precision": "fp16"}
            )

    def test_text_precision_label_is_independent_of_base(self):
        save_file(
            {"a": torch.ones(1)},
            self.path,
            metadata={
                "irodori_format": FORMAT,
                "component": "model",
                "precision": "w4a8",
                "text_backbone_precision": "w4a16",
            },
        )
        catalog = self.catalog(local={"model": self.path.name})
        text = catalog.part_choices(part="text_backbone_checkpoint")
        self.assertEqual(text, [("local · W4A16", str(self.path))])
        caption = catalog.part_choices(part="caption_backbone_checkpoint")
        self.assertEqual(caption, [("local · W4A8", str(self.path))])

    def test_context_precision_label_tracks_storage(self):
        for width, mode in ((128, "MXFP8"), (64, "W4A8"), (0, "FP16")):
            state = (
                {
                    "context_kv.text.codes": torch.zeros(256, width, dtype=torch.uint8),
                    "context_kv.text.smooth": torch.ones(128, dtype=torch.half),
                }
                if width
                else {"blocks.0.attention.wk_text.weight": torch.zeros(128, 128)}
            )
            self.export(state)
            catalog = self.catalog(local={"model": self.path.name})
            choices = catalog.part_choices(part="context_kv_checkpoint")
            name = "local" if mode == "W4A8" else "local (W4A8 model)"
            self.assertEqual(choices, [(f"{name} · {mode}", str(self.path))])

    def test_only_selected_model_parts_are_replaced(self):
        names = [
            "pretrained_text_backbone.backbone.weight",
            "pretrained_caption_backbone.backbone.weight",
            "blocks.0.attention.wk_style.weight",
            "blocks.0.attention.wv_text.weight",
            "blocks.0.attention.k_norm.weight",
            "_packed.0.0.codes",
            "prefix_encoder.in_proj.weight",
        ]
        self.export({key: torch.ones(1) for key in names})
        checkpoint = SimpleNamespace(
            model_config={}, text_encoder_config=None, state={key: torch.zeros(1) for key in names}
        )
        replace_model_parts(
            checkpoint,
            {"text_backbone_checkpoint": str(self.path), "context_kv_checkpoint": str(self.path)},
        )
        self.assertEqual([checkpoint.state[key].item() for key in names], [1, 0, 1, 1, 0, 0, 0])
        checkpoint.model_config = {"model_dim": 1280}
        with self.assertRaisesRegex(ValueError, "Incompatible model"):
            replace_model_parts(checkpoint, {"text_backbone_checkpoint": str(self.path)})

    def test_codec_encoder_leaves_decoder_projection_alone(self):
        names = [
            "encoder.conv.weight",
            "quantizer.in_proj.weight",
            "quantizer.out_proj.weight",
            "decoder.conv.weight",
        ]
        self.export({key: torch.ones(1) for key in names}, "codec")
        state = {key: torch.zeros(1) for key in names}
        _replace_parts(state, self.path, {"codec_encoder_checkpoint"}, "codec")
        self.assertEqual([state[key].item() for key in names], [1, 1, 0, 0])

    def test_backbone_override_replaces_the_entire_storage_layout(self):
        key = "pretrained_caption_backbone.backbone.layers.0.attn.Wqkv."
        text = key.replace("caption", "text")
        dense = {key + "weight": torch.ones(1)}
        packed = {key + s: torch.ones(1) for s in ("codes", "scales", "smooth")}
        state = {**dense, text + "weight": torch.zeros(1)}
        for donor in (packed, dense):
            self.export(donor)
            _replace_parts(state, self.path, {"caption_backbone_checkpoint"}, "model")
            self.assertEqual(set(state), {*donor, text + "weight"})

    def test_conditioning_overrides_replace_only_selected_layouts(self):
        for name, dense, packed in (
            ("context_kv", "blocks.2.attention.wv_style", "context_kv.style"),
            ("speaker_encoder", "speaker_encoder.blocks.1.mlp.w2", "speaker_encoder.blocks.1.down"),
            (
                "prefix_encoder",
                "prefix_encoder.blocks.1.attention.wq",
                "prefix_encoder.blocks.1.qkv",
            ),
        ):
            fixed = "blocks.2.attention.k_norm.weight"
            unchanged = torch.ones(1)
            fp = {dense + ".weight": torch.ones(1)}
            mx = {packed + "." + field: torch.zeros(1) for field in ("codes", "smooth", "scales")}
            state = {**fp, fixed: unchanged}
            for donor in (mx, fp):
                self.export(donor)
                _replace_parts(state, self.path, {name + "_checkpoint"}, "model")
                self.assertEqual(set(state), {*donor, fixed})
                self.assertIs(state[fixed], unchanged)

    def test_incompatible_tensor_is_rejected(self):
        key = "speaker_encoder.in_proj.weight"
        self.export({key: torch.ones(1)})
        for value in (torch.zeros(2), torch.zeros(1, dtype=torch.float16)):
            with self.assertRaisesRegex(ValueError, "Incompatible speaker_encoder"):
                _replace_parts({key: value}, self.path, {"speaker_encoder_checkpoint"}, "model")
