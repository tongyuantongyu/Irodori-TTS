"""Named local weight files for Gradio, indexed by component and storage precision."""

from __future__ import annotations

import json
import warnings
from dataclasses import dataclass
from pathlib import Path

from safetensors import safe_open

from .checkpoint import SAFETENSORS_CONFIG_KEY, read_safetensors_metadata
from .devices import OPT_PRECISIONS
from .opt_inference.weights import check_header
from .quantization import parse_quantization_metadata

MANUAL = "Manual path or Hugging Face"

MODEL_PARTS = {
    "text_backbone_checkpoint": "Text backbone",
    "caption_backbone_checkpoint": "Caption backbone",
    "speaker_encoder_checkpoint": "Speaker encoder",
    "prefix_encoder_checkpoint": "Continuation encoder",
    "context_kv_checkpoint": "Context K/V projections",
    "duration_predictor_checkpoint": "Duration predictor",
}
CODEC_PARTS = {"codec_encoder_checkpoint": "Codec reference encoder"}
PARTS = {**MODEL_PARTS, **CODEC_PARTS}


def file_precisions(path: Path, component: str) -> tuple[str, ...]:
    """Inspect only safetensors headers. Original checkpoints support runtime casting."""
    if path.suffix.lower() == (".pt" if component == "model" else ".pth"):
        return ("fp32", "bf16")
    if path.suffix.lower() != ".safetensors":
        raise ValueError(f"Unsupported {component} file {path}")
    metadata = read_safetensors_metadata(path)
    if "irodori_format" in metadata:
        precision = metadata.get("precision")
        if precision not in OPT_PRECISIONS:
            raise ValueError(f"Unsupported precision {precision!r} in {path}")
        check_header(metadata, component, precision)
        return (precision,)
    if component != "model" or SAFETENSORS_CONFIG_KEY not in metadata:
        raise ValueError(f"Expected a complete {component} checkpoint in {path}")
    if parse_quantization_metadata(metadata) is not None:
        return ("bf16",)
    return ("fp32", "bf16")


def _context_precision(path):
    # Packed K/V codes use one byte per channel in MXFP8 and half that in W4A8.
    with safe_open(path, framework="pt") as f:
        if "context_kv.text.codes" not in f.keys():
            return "fp16"
        width = f.get_slice("context_kv.text.codes").get_shape()[1]
        channels = f.get_slice("context_kv.text.smooth").get_shape()[0]
        return "mxfp8" if width == channels else "w4a8"


def _index(base: Path, component: str, paths) -> dict[str, str]:
    if isinstance(paths, str):
        paths = [paths]
    if not isinstance(paths, list) or not all(isinstance(p, str) and p.strip() for p in paths):
        raise ValueError(f"Expected a path or list of paths for {component}")
    result = {}
    for raw in paths:
        path = (base / Path(raw).expanduser()).resolve()
        if not path.is_file():
            warnings.warn(f"Skipping missing {component} file {path}", stacklevel=2)
            continue
        for precision in file_precisions(path, component):
            if precision in result:
                raise ValueError(
                    f"Two {component} files provide {precision}. Give them separate source names."
                )
            result[precision] = str(path)
    return result


@dataclass(frozen=True)
class ModelSources:
    models: dict[str, dict[str, str]]
    codecs: dict[str, dict[str, str]]

    @classmethod
    def read(cls, path: str | Path) -> ModelSources:
        path = Path(path).expanduser().resolve()
        entries = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(entries, dict) or not entries:
            raise ValueError(f"{path} must map source names to weight files")
        models, codecs = {}, {}
        for name, entry in entries.items():
            if (
                not name.strip()
                or name == MANUAL
                or not isinstance(entry, dict)
                or not entry
                or set(entry) - {"model", "codec"}
            ):
                raise ValueError(
                    f"Invalid model source {name!r} in {path}. Use model and/or codec paths."
                )
            for kind, items in (("model", models), ("codec", codecs)):
                try:
                    variants = _index(path.parent, kind, entry.get(kind, []))
                except Exception as exc:
                    raise ValueError(f"{path} ({name}, {kind}) {exc}") from exc
                if variants:
                    items[name] = variants
        if not models and not codecs:
            raise ValueError(f"No installed weights found in {path}")
        return cls(models, codecs)

    def variants(self, model_source, codec_source):
        model = self.models[model_source] if model_source != MANUAL else None
        codec = self.codecs[codec_source] if codec_source != MANUAL else None
        return model, codec

    def part_choices(self, codec=False, *, part=None):
        table = self.codecs if codec else self.models

        def label(name, mode, path):
            actual = mode
            if part == "text_backbone_checkpoint":
                # A weight-only backbone can be bundled with a W4A8 denoiser.
                actual = read_safetensors_metadata(Path(path)).get("text_backbone_precision", mode)
            elif part == "context_kv_checkpoint":
                actual = _context_precision(path)
            if actual != mode and (actual in table[name] or part == "context_kv_checkpoint"):
                return f"{name} ({mode.upper()} model) · {actual.upper()}"
            return f"{name} · {actual.upper()}"

        return [
            (label(name, mode, path), path)
            for name, variants in table.items()
            for mode, path in variants.items()
            if mode in OPT_PRECISIONS
        ]

    def resolve(self, values: dict) -> dict:
        """Resolve the current selection again for both Load and Generate."""
        values = dict(values)
        model, codec = self.variants(values["model_source"], values["codec_source"])
        for variants, field, role, parts in (
            (model, "checkpoint_source", "model", MODEL_PARTS),
            (codec, "codec_repo", "codec", CODEC_PARTS),
        ):
            precision = values[role + "_precision"]
            if not precision or (variants is not None and precision not in variants):
                raise ValueError(f"Select an available {role} precision for this source and device")
            if variants is not None:
                values[field] = variants[precision]
            allowed = {p for _, p in self.part_choices(role == "codec")}
            for part in parts:
                override = values.get(part)
                if precision not in OPT_PRECISIONS or override == values[field]:
                    values[part] = None
                elif override and override not in allowed:
                    raise ValueError(f"Unknown source for {PARTS[part]}")
        return values
