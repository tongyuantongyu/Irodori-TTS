"""The Gradio page turns its control values into the runtime key and the sampling request."""

import asyncio
import contextlib
import io
import json
import tempfile
import unittest
from dataclasses import fields
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import gradio as gr
import torch
from gradio.state_holder import SessionState

import gradio_app
from gradio_app import (
    DURATION_AUTO,
    DURATION_MANUAL,
    SPEAKER_EMBEDDING,
    SPEAKER_NONE,
    SPEAKER_REFERENCE,
    SPEAKER_VOICE_CAPTION,
    CheckpointTraits,
    build_request,
    build_runtime_key,
)
from irodori_tts.inference_runtime import RuntimeKey, SamplingRequest, default_runtime_device
from irodori_tts.request import check_condition_inputs

ALL_SOURCES = (SPEAKER_NONE, SPEAKER_VOICE_CAPTION, SPEAKER_REFERENCE, SPEAKER_EMBEDDING)


def stub_runtime(*, meanflow=False, voice_dropout=None, duration_predictor=True, clip_frames=1500):
    """What CheckpointTraits and the actions read from a runtime, with a synthesize() that
    records its request."""
    seen = []

    def synthesize(request, step_callback=None):
        seen.append(request)
        audio = torch.zeros(1, 80)
        return SimpleNamespace(
            audio=audio,
            audios=[audio] * request.num_candidates,
            sample_rate=8000,
            stage_timings=[("sample_rf", 0.25)],
            total_to_decode=0.5,
            used_seed=1234,
            messages=["info: a note"],
        )

    return SimpleNamespace(
        is_meanflow=meanflow,
        model_cfg=SimpleNamespace(
            flow_parameterization="meanflow" if meanflow else "rf",
            use_duration_predictor=duration_predictor,
        ),
        train_cfg=None if voice_dropout is None else {"voice_condition_dropout": voice_dropout},
        defaults=SimpleNamespace(max_clip_frames=clip_frames),
        watermarker=SimpleNamespace(ready=False),
        key=RuntimeKey(checkpoint="model.safetensors", model_device="cpu"),
        synthesize=synthesize,
        seen=seen,
    )


class GradioAppTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.demo, cls.controls = gradio_app.build_ui(checkpoint="owner/model")
        cls.defaults = {name: control.value for name, control in cls.controls.items()}

    def values(self, **changes):
        self.assertLessEqual(set(changes), set(self.defaults))
        return {**self.defaults, **changes}

    # ------------------------------------------------------------------ the page itself

    def test_page_builds_with_the_three_actions(self):
        self.assertIsInstance(self.demo, gr.Blocks)
        endpoints = set(self.demo.get_api_info()["named_endpoints"])
        self.assertEqual(endpoints, {"/load_model", "/generate", "/unload_model"})
        self.assertEqual(self.defaults["checkpoint_source"], "owner/model")

    def test_untouched_page_asks_for_the_dataclass_defaults(self):
        self.assertEqual(build_request(self.values(text="hi")), SamplingRequest(text="hi"))
        device = default_runtime_device()
        self.assertEqual(
            build_runtime_key(self.defaults, checkpoint_path="model.safetensors"),
            RuntimeKey(checkpoint="model.safetensors", model_device=device, codec_device=device),
        )

    def test_every_request_field_has_a_control(self):
        settable = (
            set(gradio_app.COMMON_FIELDS)
            | set(gradio_app.RF_ONLY_FIELDS)
            | set(gradio_app.REFERENCE_FIELDS)
            | {"text", "seed", "seconds", "voice_caption", "ref_wavs", "ref_embed"}
            | {"original_text", "continuation_wav"}
        )
        # Single-clip and pre-encoded latent inputs, and the bound without a CLI option.
        not_offered = {"ref_wav", "ref_latent", "ref_latents", "continuation_latent", "min_seconds"}
        self.assertEqual(settable | not_offered, {f.name for f in fields(SamplingRequest)})
        self.assertFalse(settable & not_offered)
        self.assertLessEqual(settable, set(self.controls))
        self.assertLessEqual(set(gradio_app.KEY_FIELDS), set(self.controls))

    def test_independent_model_and_codec_precisions(self):
        with patch.object(
            gradio_app,
            "list_available_runtime_precisions",
            return_value=[
                "fp32",
                "bf16",
                "fp16",
                "mxfp8",
                "w4a8",
            ],
        ):
            for source, precision in (("owner/raw", "fp32"), ("codec.safetensors", "fp16")):
                _, controls = gradio_app.build_ui(model_precision="w4a8", codec_repo=source)
                self.assertEqual(controls["codec_precision"].value, precision)
            for model, codec in (
                ("mxfp8", "fp32"),
                ("mxfp8", "mxfp8"),
                ("w4a8", "w4a8"),
                ("w4a8", "fp16"),
                ("mxfp8", "w4a8"),
                ("fp32", "fp16"),
            ):
                with self.subTest(model=model, codec=codec):
                    opts = gradio_app.build_parser().parse_args(
                        ["--model-precision", model, "--codec-precision", codec]
                    )
                    _, controls = gradio_app.build_ui(
                        checkpoint="model.safetensors",
                        codec_repo="codec.safetensors",
                        model_precision=opts.model_precision,
                        codec_precision=opts.codec_precision,
                    )
                    key = build_runtime_key(
                        {name: c.value for name, c in controls.items()},
                        checkpoint_path="model.safetensors",
                    )
                    self.assertEqual((key.model_precision, key.codec_precision), (model, codec))
                    qk = controls["attention_precision"]
                    self.assertEqual(key.attention_precision, "int8")
                    self.assertEqual(qk.visible, model in ("mxfp8", "w4a8"))
                    self.assertEqual(set(dict(qk.choices)), {"fp16", "int8", "mxfp8"})
                    values = {name: c.value for name, c in controls.items()}
                    self.assertTrue(key.decoder_fp32_accum)
                    self.assertEqual(
                        controls["decoder_fp32_accum"].visible, codec in ("fp16", "mxfp8", "w4a8")
                    )
                    values["decoder_fp32_accum"] = False
                    values["attention_precision"] = "mxfp8"
                    other = build_runtime_key(values, checkpoint_path=key.checkpoint)
                    self.assertNotEqual(key, other)
                    self.assertEqual(other.attention_precision, "mxfp8")
                    self.assertFalse(other.decoder_fp32_accum)
                    codec_choices = dict(controls["codec_precision"].choices)
                    self.assertEqual(set(codec_choices), {"fp32", "bf16", "fp16", "mxfp8", "w4a8"})
                    self.assertIn("mxfp8", codec_choices)
                    self.assertTrue(controls["rf_cuda_graph"].value)

    def test_source_dropdown_resolves_load_and_generate(self):
        from safetensors.torch import save_file

        from irodori_tts.opt_inference.weights import FORMAT

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            for component, mode in (
                ("model", "w4a8"),
                ("model", "fp16"),
                ("codec", "fp16"),
                ("codec", "mxfp8"),
            ):
                save_file(
                    {"x": torch.ones(1)},
                    root / f"{component}_{mode}.safetensors",
                    metadata={"irodori_format": FORMAT, "component": component, "precision": mode},
                )
            config = root / "sources.json"
            config.write_text(
                json.dumps(
                    {
                        "Optimized": {
                            "model": ["model_w4a8.safetensors", "model_fp16.safetensors"],
                            "codec": "codec_fp16.safetensors",
                        },
                        "Other codec": {"codec": "codec_mxfp8.safetensors"},
                        "Standard": {"model": "original.pt", "codec": "weights.pth"},
                    }
                )
            )
            (root / "original.pt").touch()
            (root / "weights.pth").touch()

            def supported(d):
                return ["fp32", "bf16", "fp16", "mxfp8", "w4a8"] if d == "cuda" else ["fp32"]

            with (
                patch.object(gradio_app, "list_available_runtime_precisions", supported),
                patch.object(gradio_app, "default_runtime_device", return_value="cuda"),
                patch.object(
                    gradio_app, "list_available_runtime_devices", return_value=["cuda", "cpu"]
                ),
            ):
                args = gradio_app.build_parser().parse_args(["--model-sources", str(config)])
                demo, c = gradio_app.build_ui(model_sources=args.model_sources, output_dir=root)
                self.assertIsInstance(c["model_source"], gr.Dropdown)
                self.assertEqual(
                    list(dict(c["model_source"].choices))[:2], ["Optimized", "Standard"]
                )
                self.assertEqual(c["model_precision"].value, "w4a8")
                self.assertEqual(c["codec_precision"].value, "fp16")
                self.assertFalse(c["codec_precision"].interactive)
                self.assertFalse(c["checkpoint_source"].visible)
                callbacks = {fn.fn.__name__: fn.fn for fn in demo.fns.values() if fn.fn}
                self.assertEqual(c["codec_source"].value, "Optimized")
                self.assertTrue(c["codec_source"].visible)
                self.assertIn("Other codec", dict(c["codec_source"].choices))
                self.assertNotIn("Other codec", dict(c["model_source"].choices))
                refresh = {
                    fn.inputs[0]: fn
                    for fn in demo.fns.values()
                    if fn.fn and fn.fn.__name__ == "refresh"
                }
                state = SessionState(demo)

                async def switch(role, source, mode, device="cuda", path=""):
                    fn = refresh[c[role + "_source"]]
                    result = await demo.process_api(fn, [source, device, mode, path], state=state)
                    update, manual, extra, overrides = result["data"]
                    precision = state[c[role + "_precision"]._id]
                    self.assertEqual(precision.preprocess(update["value"]), update["value"])
                    self.assertEqual(manual["visible"], source == gradio_app.MANUAL)
                    return update, extra["visible"], overrides["visible"]

                async def exercise_switches():
                    model, attention, parts = await switch("model", "Standard", "w4a8")
                    self.assertEqual(model["value"], "fp32")
                    self.assertFalse(attention or parts)
                    # A second event can arrive with the browser's pre-switch precision.
                    model, _, _ = await switch("model", "Standard", "w4a8", "cpu")
                    self.assertEqual(model["value"], "fp32")
                    self.assertFalse(model["interactive"])
                    model, attention, parts = await switch("model", "Optimized", "fp32")
                    self.assertEqual(model["value"], "w4a8")
                    self.assertTrue(attention and parts)
                    codec, accum, parts = await switch("codec", "Standard", "fp16")
                    self.assertEqual(codec["value"], "fp32")
                    self.assertFalse(accum or parts)
                    self.assertEqual(state[c["model_precision"]._id].preprocess("w4a8"), "w4a8")
                    model, attention, parts = await switch("model", "Optimized", "fp16")
                    self.assertEqual(model["value"], "fp16")
                    self.assertTrue(parts and not attention)
                    model, _, _ = await switch("model", "Optimized", "fp16", "cpu")
                    self.assertIsNone(model["value"])
                    self.assertFalse(model["interactive"])
                    for role, expected in (("model", "w4a8"), ("codec", "mxfp8")):
                        manual_path = c["codec_repo" if role == "codec" else "checkpoint_source"]
                        update, _, _ = await switch(
                            role, gradio_app.MANUAL, expected, path=manual_path.value
                        )
                        self.assertEqual(update["value"], "fp32")
                        update, _, _ = await switch(
                            role,
                            gradio_app.MANUAL,
                            "fp32",
                            path=str(root / f"{role}_{expected}.safetensors"),
                        )
                        self.assertEqual(update["value"], expected)
                        self.assertFalse(update["interactive"])
                    codec, accum, parts = await switch("codec", "Other codec", "fp16")
                    self.assertEqual(codec["value"], "mxfp8")
                    self.assertTrue(accum and parts)

                asyncio.run(exercise_switches())
                data = {control: control.value for control in c.values()}
                data.update(
                    {
                        c["text"]: "Hello",
                        c["codec_source"]: "Other codec",
                        c["codec_precision"]: "mxfp8",
                        c["speaker_encoder_checkpoint"]: str(root / "model_fp16.safetensors"),
                    }
                )
                runtime = stub_runtime()

                def load(key):
                    runtime.key = key
                    return runtime, True

                with patch.object(gradio_app, "get_cached_runtime", side_effect=load) as get:
                    callbacks["on_load"](data)
                    callbacks["on_generate"](data, progress=lambda *a, **kw: None)
                self.assertEqual(get.call_count, 2)
                self.assertEqual(get.call_args_list[0], get.call_args_list[1])
                self.assertEqual(runtime.key.checkpoint, str(root / "model_w4a8.safetensors"))
                self.assertEqual(runtime.key.codec_repo, str(root / "codec_mxfp8.safetensors"))
                self.assertEqual(
                    runtime.key.speaker_encoder_checkpoint, str(root / "model_fp16.safetensors")
                )

    def test_parser_defaults_and_no_abbreviations(self):
        args = gradio_app.build_parser().parse_args([])
        self.assertEqual(args.checkpoint, gradio_app.DEFAULT_HF_CHECKPOINT)
        self.assertEqual((args.server_name, args.share), ("127.0.0.1", False))
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            gradio_app.build_parser().parse_args(["--server", "0.0.0.0"])

    def test_tag_buttons_cover_the_scoped_tags(self):
        self.assertEqual(len(gradio_app.SCOPED_TAGS), 7)
        script = gradio_app.insert_tag_js("<whisper>", "</whisper>")
        self.assertIn('["<whisper>", "</whisper>"]', script)
        self.assertIn(f"#{gradio_app.TEXT_ELEM_ID} textarea", script)

    def test_tag_suggestions_come_from_the_tag_list(self):
        tags = gradio_app.load_tag_suggestions()
        self.assertEqual(set(tags), set(gradio_app.TAG_TIER_LABELS))
        everything = [tag for tier in tags.values() for tag in tier]
        self.assertGreater(len(everything), 10000)
        self.assertEqual(len(everything), len(set(everything)))
        # The most common tier is the smallest; every starter belongs to it.
        self.assertLess(len(tags[1]), len(tags[2]))
        self.assertLess(len(tags[2]), len(tags[3]))
        self.assertLessEqual(set(gradio_app.TAG_STARTERS), set(tags[1]))
        missing = gradio_app.load_tag_suggestions(Path("no-such-file.csv"))
        self.assertEqual(missing, {1: [], 2: [], 3: []})
        head = gradio_app.tag_autocomplete_head({1: ["breathy sigh", "pause"], 2: [], 3: []})
        self.assertTrue(head.startswith("<script>") and head.endswith("</script>"))
        self.assertIn('{"1": ["breathy sigh", "pause"], "2": [], "3": []}', head)
        self.assertIn(json.dumps(list(gradio_app.SCOPED_TAGS)), head)
        self.assertIn(f"#{gradio_app.TEXT_ELEM_ID} textarea", head)
        options = gradio_app.launch_options(gradio_app.build_parser().parse_args([]))
        self.assertEqual(options["head"], gradio_app.tag_autocomplete_head(tags))

    # ------------------------------------------------------------------- runtime key

    def test_model_controls_reach_the_runtime_key(self):
        key = build_runtime_key(
            self.values(
                model_device="cpu",
                model_precision="fp32",
                low_vram=True,
                pin_memory=False,
                codec_device="cpu",
                codec_repo="weights.pth",
                codec_deterministic_decode=False,
                split_rare_tokens=True,
            ),
            checkpoint_path="model.safetensors",
        )
        self.assertEqual(
            key,
            RuntimeKey(
                checkpoint="model.safetensors",
                low_vram=True,
                pin_memory=False,
                model_device="cpu",
                codec_repo="weights.pth",
                codec_device="cpu",
                codec_deterministic_decode=False,
                split_rare_tokens=True,
            ),
        )

    def test_checkpoint_is_a_local_file_or_a_repo_id(self):
        with tempfile.NamedTemporaryFile(suffix=".safetensors") as checkpoint:
            self.assertEqual(gradio_app.resolve_checkpoint_path(checkpoint.name), checkpoint.name)
        with self.assertRaisesRegex(FileNotFoundError, "Checkpoint not found"):
            gradio_app.resolve_checkpoint_path("missing/model.safetensors")
        with self.assertRaisesRegex(ValueError, "checkpoint path or a Hugging Face repo id"):
            gradio_app.resolve_checkpoint_path("  ")
        with patch.object(gradio_app, "download_hf_checkpoint", lambda repo: f"cache/{repo}"):
            self.assertEqual(
                gradio_app.resolve_checkpoint_path(" owner/model "), "cache/owner/model"
            )

    # ---------------------------------------------------------------- speaker source

    def filled_speaker_inputs(self, source):
        """Every speaker panel filled in, as after switching between sources."""
        return self.values(
            text="hi",
            speaker_source=source,
            voice_caption="a calm woman",
            ref_wavs=["a.wav", "b.wav"],
            ref_embed="voice.speaker.safetensors",
            ref_normalize_db=None,
            max_ref_seconds=12.0,
        )

    def test_no_speaker_sends_no_speaker_input(self):
        request = build_request(self.filled_speaker_inputs(SPEAKER_NONE))
        self.assertEqual(request, SamplingRequest(text="hi"))

    def test_voice_caption_source(self):
        request = build_request(self.filled_speaker_inputs(SPEAKER_VOICE_CAPTION))
        self.assertEqual(request, SamplingRequest(text="hi", voice_caption="a calm woman"))
        self.assertEqual(request.speaker_kind, "none")

    def test_reference_audio_source_keeps_clip_order_and_processing(self):
        request = build_request(self.filled_speaker_inputs(SPEAKER_REFERENCE))
        self.assertEqual(
            request,
            SamplingRequest(
                text="hi", ref_wavs=["a.wav", "b.wav"], ref_normalize_db=None, max_ref_seconds=12.0
            ),
        )
        self.assertEqual(request.speaker_kind, "reference")

    def test_speaker_embedding_source(self):
        request = build_request(self.filled_speaker_inputs(SPEAKER_EMBEDDING))
        self.assertEqual(request, SamplingRequest(text="hi", ref_embed="voice.speaker.safetensors"))
        self.assertEqual(request.speaker_kind, "embed")

    def test_each_source_passes_the_runtime_condition_check(self):
        for source in ALL_SOURCES:
            check_condition_inputs(build_request(self.filled_speaker_inputs(source)))

    def test_selected_source_without_input_is_no_speaker(self):
        for source in ALL_SOURCES:
            request = build_request(
                self.values(text="hi", speaker_source=source, voice_caption=" ")
            )
            self.assertEqual(request, SamplingRequest(text="hi"))

    def test_style_caption_goes_with_any_source(self):
        for source in ALL_SOURCES:
            values = {**self.filled_speaker_inputs(source), "style_caption": "whispering"}
            self.assertEqual(build_request(values).style_caption, "whispering")

    # ------------------------------------------------------- continuation and length

    def test_continuation_is_sent_only_when_enabled(self):
        filled = {"original_text": "before", "continuation_wav": "before.wav", "text": "after"}
        request = build_request(self.values(continuation_enabled=True, **filled))
        self.assertEqual(
            request,
            SamplingRequest(text="after", original_text="before", continuation_wav="before.wav"),
        )
        check_condition_inputs(request)
        self.assertEqual(
            build_request(self.values(continuation_enabled=False, **filled)),
            SamplingRequest(text="after"),
        )

    def test_incomplete_continuation_is_left_to_the_runtime(self):
        request = build_request(
            self.values(text="after", continuation_enabled=True, original_text="before")
        )
        self.assertIsNone(request.continuation_wav)
        with self.assertRaisesRegex(ValueError, "Continuation requires"):
            check_condition_inputs(request)

    def test_manual_length_is_sent_only_in_manual_mode(self):
        values = self.values(text="hi", seconds=7.5, duration_scale=1.2, max_seconds=20)
        request = build_request({**values, "duration_mode": DURATION_AUTO})
        self.assertEqual(
            (request.seconds, request.duration_scale, request.max_seconds), (None, 1.2, 20)
        )
        request = build_request({**values, "duration_mode": DURATION_MANUAL})
        self.assertEqual(request.seconds, 7.5)

    def test_seed_is_exact_text_and_blank_is_random(self):
        self.assertIsNone(build_request(self.values(seed="  ")).seed)
        self.assertEqual(build_request(self.values(seed=" 9223372036854775807 ")).seed, 2**63 - 1)
        with self.assertRaisesRegex(ValueError, "Seed must be an integer or blank"):
            build_request(self.values(seed="abc"))

    def test_sampling_controls_reach_the_request(self):
        changed = {
            "rf_cuda_graph": True,
            "num_steps": 12,
            "num_candidates": 3,
            "lora_adapter": "adapters/a",
            "cfg_guidance_mode": "alternating",
            "cfg_scale_text": 2.0,
            "cfg_scale_tag": 4.0,
            "cfg_min_t_tag": 0.6,
            "truncation_factor": 0.9,
            "rescale_k": 1.1,
            "rescale_sigma": 0.5,
            "speaker_kv_scale": 1.5,
            "speaker_kv_min_t": 0.8,
            "speaker_kv_max_layers": 4,
            "speaker_uncond_mode": "noise",
            "t_schedule_mode": "sway",
            "sway_coeff": 0.5,
            "context_kv_cache": False,
            "decode_mode": "batch",
            "trim_tail": False,
            "tail_window_size": 10,
            "max_text_len": 100,
        }
        request = build_request(self.values(text="hi", **changed))
        self.assertEqual(request, SamplingRequest(text="hi", **changed))

    # --------------------------------------------------------------------- MeanFlow

    def test_meanflow_request_leaves_rf_only_controls_out(self):
        rf_only = {
            "rf_cuda_graph": True,
            "cfg_guidance_mode": "alternating",
            "cfg_scale_text": 9.0,
            "cfg_scale_tag": 9.0,
            "cfg_min_t": 0.1,
            "rescale_k": 1.1,
            "speaker_kv_scale": -1.0,
            "speaker_uncond_mode": "noise",
            "t_schedule_mode": "sway",
            "sway_coeff": 1.0,
            "truncation_factor": 0.8,
        }
        self.assertLessEqual(set(rf_only), set(gradio_app.RF_ONLY_FIELDS))
        kept = {
            "num_steps": 2,
            "num_candidates": 2,
            "style_caption": "bright",
            "decode_mode": "batch",
        }
        request = build_request(self.values(text="hi", **rf_only, **kept), is_meanflow=True)
        self.assertEqual(request, SamplingRequest(text="hi", **kept))

    def test_traits_of_rf_and_meanflow_checkpoints(self):
        self.assertEqual(CheckpointTraits.of(stub_runtime()), gradio_app.UNLOADED_TRAITS)
        traits = CheckpointTraits.of(
            stub_runtime(
                meanflow=True, voice_dropout=1.0, duration_predictor=False, clip_frames=750
            )
        )
        self.assertEqual(
            traits,
            CheckpointTraits(
                is_meanflow=True,
                supports_voice_caption=False,
                has_duration_predictor=False,
                max_seconds=30.0,
            ),
        )
        self.assertEqual((traits.default_steps, gradio_app.UNLOADED_TRAITS.default_steps), (4, 40))
        with_voice = CheckpointTraits.of(stub_runtime(meanflow=True, voice_dropout=0.1))
        self.assertTrue(with_voice.supports_voice_caption)

    def test_meanflow_checkpoint_hides_rf_controls_and_voice_caption(self):
        traits = CheckpointTraits(is_meanflow=True, supports_voice_caption=False)
        updates = gradio_app.trait_updates(
            traits, self.values(speaker_source=SPEAKER_VOICE_CAPTION)
        )
        self.assertEqual(set(updates), set(gradio_app.TRAIT_OUTPUTS))
        self.assertFalse(updates["rf_panel"]["visible"])
        self.assertTrue(updates["meanflow_note"]["visible"])
        self.assertFalse(updates["voice_caption"]["visible"])
        self.assertTrue(updates["voice_caption_unsupported"]["visible"])
        self.assertIn("default: 4 ", updates["num_steps"]["placeholder"])

        updates = gradio_app.trait_updates(
            gradio_app.UNLOADED_TRAITS, self.values(speaker_source=SPEAKER_VOICE_CAPTION)
        )
        self.assertTrue(updates["rf_panel"]["visible"])
        self.assertFalse(updates["meanflow_note"]["visible"])
        self.assertTrue(updates["voice_caption"]["visible"])
        self.assertFalse(updates["voice_caption_unsupported"]["visible"])
        self.assertIn("default: 40 ", updates["num_steps"]["placeholder"])

    def test_speaker_panels_follow_the_selected_source(self):
        expected = {
            SPEAKER_NONE: [],
            SPEAKER_VOICE_CAPTION: ["voice_caption"],
            SPEAKER_REFERENCE: ["reference_panel"],
            SPEAKER_EMBEDDING: ["ref_embed"],
        }
        for source, panels in expected.items():
            shown = gradio_app.speaker_panel_visibility(source, gradio_app.UNLOADED_TRAITS)
            self.assertEqual(set(shown), set(gradio_app.SPEAKER_PANELS))
            self.assertEqual([name for name, visible in shown.items() if visible], panels)

    def test_length_controls_follow_the_checkpoint(self):
        traits = CheckpointTraits(has_duration_predictor=False, max_seconds=30.0)
        updates = gradio_app.trait_updates(traits, self.values(seconds=45.0))
        self.assertEqual(updates["duration_mode"]["value"], DURATION_MANUAL)
        self.assertFalse(updates["duration_mode"]["interactive"])
        self.assertEqual((updates["seconds"]["maximum"], updates["seconds"]["value"]), (30.0, 30.0))
        self.assertTrue(updates["seconds"]["visible"])

        updates = gradio_app.trait_updates(gradio_app.UNLOADED_TRAITS, self.values())
        self.assertEqual(updates["duration_mode"]["value"], DURATION_AUTO)
        self.assertTrue(updates["duration_mode"]["interactive"])
        self.assertEqual(updates["seconds"]["maximum"], 60.0)
        self.assertFalse(updates["seconds"]["visible"])

    def test_checkpoint_with_a_shorter_limit_lowers_the_length_values(self):
        # The browser refuses a value above its control's maximum before any action runs,
        # so a lowered maximum must come with a value inside it.
        traits = CheckpointTraits(max_seconds=30.0)
        # "Max seconds" is a text box: blank stays blank, other text is left to be reported.
        cases = (("50", "30"), ("30", "30"), (" 12.5 ", "12.5"), ("0", "0"), ("", ""), ("x", "x"))
        for given, kept in cases:
            with self.subTest(max_seconds=given):
                updates = gradio_app.trait_updates(traits, self.values(max_seconds=given))
                self.assertEqual(updates["max_seconds"]["value"], kept)
        self.assertEqual(gradio_app.clamp_seconds(50.0, traits), 30.0)
        self.assertIsNone(gradio_app.clamp_seconds(None, traits))
        for given, kept in ((45.0, 30.0), (10.0, 10.0)):
            updates = gradio_app.trait_updates(traits, self.values(seconds=given))
            self.assertEqual(updates["seconds"]["value"], kept)
        # A longer limit leaves what was entered alone.
        updates = gradio_app.trait_updates(
            gradio_app.UNLOADED_TRAITS, self.values(max_seconds="50", seconds=45.0)
        )
        self.assertEqual((updates["max_seconds"]["value"], updates["seconds"]["value"]), ("50", 45))

    def test_optional_numbers_are_text_boxes_that_may_stay_blank(self):
        # A number box of the browser cannot be blank: it shows and sends 0.
        _, controls = gradio_app.build_ui(checkpoint="none")
        optional = {**gradio_app.OPTIONAL_INT_FIELDS, **gradio_app.OPTIONAL_FLOAT_FIELDS}
        for name in optional:
            with self.subTest(name=name):
                self.assertIsInstance(controls[name], gr.Textbox)
                self.assertEqual(controls[name].value, "")
        blank = gradio_app.build_request(self.values(text="hi"))
        defaults = SamplingRequest(text="hi")
        for name in optional:
            self.assertEqual(getattr(blank, name), getattr(defaults, name), name)
        typed = gradio_app.build_request(
            self.values(text="hi", num_steps=" 12 ", speaker_kv_scale="2.5", max_seconds="20")
        )
        self.assertEqual(
            (typed.num_steps, typed.speaker_kv_scale, typed.max_seconds), (12, 2.5, 20)
        )
        for name, text in (
            ("num_steps", "1.5"),
            ("speaker_kv_scale", "high"),
            ("rescale_k", "nan"),
        ):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, optional[name]):
                gradio_app.build_request(self.values(text="hi", **{name: text}))

    def test_actions_on_the_shared_runtime_run_one_at_a_time(self):
        actions = {
            fn.fn.__name__: fn
            for fn in self.demo.fns.values()
            if fn.concurrency_id == gradio_app.RUNTIME_CONCURRENCY_ID
        }
        self.assertEqual(set(actions), {"on_load", "on_unload", "on_generate"})
        named = [
            fn
            for fn in self.demo.fns.values()
            if getattr(fn.fn, "__name__", "") in ("on_load", "on_unload", "on_generate")
        ]
        # Load is registered twice: on its button and in front of Generate.
        self.assertEqual(len(named), 4)
        for fn in named:
            self.assertEqual(fn.concurrency_id, gradio_app.RUNTIME_CONCURRENCY_ID)
            self.assertEqual(fn.concurrency_limit, 1)

    def test_output_directory_is_served(self):
        with tempfile.TemporaryDirectory() as tmp:
            for given in (tmp, str(Path(tmp) / "sub" / ".." / "outputs")):
                args = gradio_app.build_parser().parse_args(["--output-dir", given])
                options = gradio_app.launch_options(args)
                (allowed,) = options["allowed_paths"]
                self.assertTrue(Path(allowed).is_absolute())
                self.assertEqual(Path(allowed), Path(given).resolve())
        self.assertEqual(options["css"], gradio_app.TAG_HELPER_CSS)
        self.assertEqual((options["server_name"], options["server_port"]), ("127.0.0.1", 7860))
        relative = gradio_app.launch_options(gradio_app.build_parser().parse_args([]))
        self.assertEqual(relative["allowed_paths"], [str(Path("gradio_outputs").resolve())])

    # ---------------------------------------------------------------------- actions

    def test_generate_saves_one_wav_per_candidate(self):
        runtime = stub_runtime(meanflow=True)
        keys = []

        def cached(key):
            keys.append(key)
            return runtime, True

        values = self.values(
            checkpoint_source="owner/model", text="hi", num_candidates=2, cfg_scale_text=9.0
        )
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(gradio_app, "download_hf_checkpoint", lambda repo: f"cache/{repo}"),
            patch.object(gradio_app, "get_cached_runtime", cached),
        ):
            paths, result = gradio_app.generate(values, output_dir=Path(tmp) / "out")
            self.assertEqual(len(paths), 2)
            self.assertTrue(all(Path(path).is_file() for path in paths))
        self.assertEqual(keys[0].checkpoint, "cache/owner/model")
        self.assertEqual(runtime.seen, [SamplingRequest(text="hi", num_candidates=2)])
        self.assertEqual(
            gradio_app.format_timings(result), "sample_rf: 250.0 ms\ntotal_to_decode: 0.500 s"
        )
        shown = gradio_app.candidate_updates(paths)
        self.assertEqual(len(shown), gradio_app.MAX_CANDIDATES)
        self.assertEqual([update["visible"] for update in shown[:4]], [True, True, False, False])

    def test_status_reports_model_kind_and_missing_watermark(self):
        status = gradio_app.describe_runtime(
            stub_runtime(meanflow=True, voice_dropout=1.0, duration_predictor=False),
            loaded_now=True,
        )
        self.assertIn("MeanFlow, default steps 4, up to 60 s", status)
        self.assertIn("manual only", status)
        self.assertIn("voice caption: not available", status)
        self.assertIn("SilentCipher watermark is unavailable", status)

    def test_runtime_errors_become_page_errors(self):
        @gradio_app._readable_errors
        def load():
            raise ValueError("split_rare_tokens is only available for checkpoints that use X")

        with self.assertRaisesRegex(gr.Error, "split_rare_tokens is only available"):
            load()
