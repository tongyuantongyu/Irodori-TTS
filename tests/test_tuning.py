"""GPU matching, profile portability and CUDA Graph tuning policy."""

import importlib.util
import json
import os
import unittest
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch

from irodori_tts.opt_inference import profile

DESKTOP = profile.Device("GeForce RTX 5080", (12, 0), 84)


class ProfileTests(unittest.TestCase):
    def tearDown(self):
        profile.lookup.cache_clear()
        profile._profiles.cache_clear()

    def test_device_matching(self):
        sig = ("attention", 1, 75, 75, 20, True, False)
        for gpu, expected in (
            (DESKTOP, (32, 2, 2)),
            (profile.Device("GeForce RTX 5080 Laptop GPU", (12, 0), 84), None),
            (profile.Device(DESKTOP.name, (12, 1), 84), None),
            (profile.Device(DESKTOP.name, DESKTOP.sm, 80), None),
        ):
            with self.subTest(gpu=gpu), patch.object(profile, "identify", return_value=gpu):
                self.assertEqual(profile.lookup(gpu, sig), expected)
                self.assertIsNone(profile.lookup(gpu, sig, ((128, 8, 3),)))

    def test_version_pinned_blas(self):
        with patch.object(profile, "identify", return_value=DESKTOP):
            for m in (375, 750, 1125, 2250):
                sig = ("cublaslt", m, 7360, 1280, 130800)
                self.assertEqual(profile.lookup(0, sig), (67, 202, 128, 35))
                self.assertIsNone(profile.lookup(0, (*sig[:-1], 130900)))
            self.assertIsNone(profile.lookup(0, ("cublaslt", 170, 7360, 1280, 130800)))

    def test_mx_shape_boundaries(self):
        with patch.object(profile, "identify", return_value=DESKTOP):
            for m, tile in [(256, 0), (257, 64), (512, 64), (513, 0), (752, 128), (1136, 64)]:
                self.assertEqual(profile.lookup(0, ("mxfp8", m, 1280, 3680)), tile)
            self.assertEqual(profile.lookup(0, ("w4a8", 1408, 7360, 1280)), 128)
            self.assertEqual(profile.lookup(0, ("w4a8", 1407, 7360, 1280)), 64)
            self.assertEqual(profile.lookup(0, ("w4a16", 32, 768, 3072)), (16, 32, 2))
            self.assertEqual(profile.lookup(0, ("w4a16", 64, 6144, 768)), (32, 32, 2))

    def test_fusion_and_qk_profiles(self):
        with patch.object(profile, "identify", return_value=DESKTOP):
            for op in ("int8_attention", "mx_attention"):
                self.assertEqual(profile.lookup(0, (op, 3, 750, 896, True)), (64, 4, 3))
            for op, threads in (("qk", 128), ("swiglu", 64), ("mx_swiglu", 64), ("mod_norm", 320)):
                self.assertEqual(profile.lookup(0, (op, 1125)), threads)
                self.assertEqual(profile.lookup(0, (op, 160)), 0)
            self.assertEqual(profile.lookup(0, ("mod_norm", 750)), 0)
            self.assertEqual(profile.lookup(0, ("mod_norm", 375)), 8)
            self.assertEqual(profile.lookup(0, ("mod_norm", 1125), (0, 2, 8)), 8)
            attn = ("attention", 3, 375, 448, 20, False, False)
            self.assertEqual(profile.lookup(0, attn), "cute")
            self.assertEqual(
                profile.lookup(0, ("attention", 3, 768, 864, 20, False, False)), "cute"
            )
            self.assertEqual(profile.lookup(0, attn, ((64, 4, 3),)), (64, 4, 3))
            self.assertEqual(profile.lookup(0, ("mx_center", 1, 45000, 384)), (0, 2))
            self.assertEqual(profile.lookup(0, ("mx_center", 1, 90000, 384)), (2, 1))
            self.assertEqual(profile.lookup(0, ("mx_center", 1, 4500, 768), ((4, 1),)), (4, 1))

    def test_invalid_and_duplicate_profiles(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "a.json"
            doc = profile.document(DESKTOP, {}, [(("fp16", 1, 2, 3), "blas")])
            path.write_text(json.dumps(doc))
            (path.parent / "b.json").write_text(json.dumps(doc))
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                profile.registry(path.parent)
            for when in ({"typo": 1}, {"m": [2, 1]}, {"m": "100"}):
                doc["rules"]["fp16"][0]["when"] = when
                path.write_text(json.dumps(doc))
                with self.assertRaisesRegex(ValueError, "Invalid profile"):
                    profile.read_profile(path)


@unittest.skipUnless(importlib.util.find_spec("triton"), "requires Triton")
class TuningTests(unittest.TestCase):
    def setUp(self):
        from irodori_tts.opt_inference import tuning

        self.tuning = tuning
        self.folder = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(
            patch.dict(
                os.environ,
                IRODORI_AUTOTUNE="auto",
                IRODORI_TUNING_CACHE=str(self.folder / "db.sqlite3"),
                IRODORI_TUNING_DIR=str(self.folder),
            )
        )
        self.enterContext(patch.object(torch.cuda, "device", return_value=nullcontext()))
        self.capturing = self.enterContext(
            patch.object(torch.cuda, "is_current_stream_capturing", return_value=False)
        )
        self.measure = self.enterContext(patch.object(tuning, "_measure", side_effect=[4.0, 1.0]))
        self.x = SimpleNamespace(device=torch.device("cuda:99"))
        props = SimpleNamespace(
            name="NVIDIA Example GPU", major=8, minor=9, multi_processor_count=65
        )
        self.enterContext(patch.object(torch.cuda, "get_device_properties", return_value=props))
        self.signature = ("fp16", 32, 128, 128)
        self.reset()
        self.addCleanup(self.reset)

    def reset(self):
        self.tuning._choices.clear()
        for fn in (
            profile.lookup,
            profile._profiles,
            profile.identify,
            self.tuning._mode,
            self.tuning._results,
        ):
            fn.cache_clear()

    def run_kernel(self, options=("torch", "blas")):
        return self.tuning.dispatch(self.x, self.signature, options, str)

    def test_cache_capture_and_export(self):
        self.capturing.return_value = True
        self.assertEqual(self.run_kernel(), "torch")
        self.measure.assert_not_called()
        self.capturing.return_value = False
        self.assertEqual(self.run_kernel(), "blas")
        self.reset()
        self.assertEqual(self.run_kernel(), "blas")
        doc = self.tuning.Results(self.x.device).export()
        self.assertEqual(doc["device"]["name"], "Example GPU")
        (self.folder / "gpu.json").write_text(json.dumps(doc))
        self.reset()
        os.environ["IRODORI_TUNING_CACHE"] = str(self.folder / "new.sqlite3")
        self.assertEqual(self.run_kernel(), "blas")
        self.assertFalse((self.folder / "new.sqlite3").exists())
        self.assertEqual(self.measure.call_count, 2)

    def test_inplace_tuning_uses_scratch_only_for_trials(self):
        calls = []

        def measure(fn, option):
            fn(option)
            return 1 if option else 2

        self.measure.side_effect = measure
        for _ in range(2):
            self.tuning.dispatch(
                self.x,
                ("mod_norm", 1125),
                (0, 64),
                lambda option: calls.append(("live", option)),
                trial=lambda option: calls.append(("scratch", option)),
            )
        self.assertEqual(calls, [("scratch", 0), ("scratch", 64), ("live", 64), ("live", 64)])

    def test_modes_and_candidate_invalidation(self):
        os.environ["IRODORI_AUTOTUNE"] = "off"
        self.assertEqual(self.run_kernel(), "torch")
        self.measure.assert_not_called()
        self.reset()
        os.environ["IRODORI_AUTOTUNE"] = "on"
        self.assertEqual(self.run_kernel(), "blas")
        self.measure.side_effect = [1.0, 2.0]
        self.assertEqual(self.run_kernel(("torch", (128, 128))), "torch")
        self.assertEqual(self.measure.call_count, 4)
