"""Export ready-to-run model and codec weights for optimized CUDA inference."""

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import save_file

from irodori_tts.checkpoint import read_safetensors_metadata
from irodori_tts.devices import OPT_PRECISIONS, resolve_runtime_dtype
from irodori_tts.opt_inference.weights import FORMAT, PREFIX, PROJECTIONS
from irodori_tts.quantization import QUANTIZATION_METADATA_KEY

from .calibration import pack_projections, source_codec, source_model
from .quantize_checkpoint import _copy_bundled_tokenizer


def _store(state, key, value):
    if value is None:
        return
    state[key] = value.detach().to("cpu", copy=True).contiguous()


def _save(path, precision, component, state, metadata):
    metadata.update(irodori_format=FORMAT, component=component, precision=precision)
    save_file(state, str(path), metadata=metadata)
    print(f"Saved {path} ({path.stat().st_size / 2**20:.1f} MiB)")


def export_model(source, output, precision, device):
    metadata = read_safetensors_metadata(source)
    if "irodori_format" in metadata or QUANTIZATION_METADATA_KEY in metadata:
        raise ValueError("Export from an unquantized v5 Small safetensors checkpoint")
    model, _ = source_model(source, device)
    weights = pack_projections(model)
    state = {}
    skip = {f"blocks.{i}.{name}.weight" for i in range(len(model.blocks)) for name in PROJECTIONS}
    for name, tensor in model.state_dict().items():
        if name not in skip:
            _store(state, name, tensor)
    for i, layer in enumerate(weights):
        for j, weight in enumerate(layer):
            key = f"{PREFIX}{i}.{j}."
            _store(state, key + "weight", weight)
    _save(output, precision, "model", state, metadata)
    _copy_bundled_tokenizer(source, output)


def export_codec(source, output, precision, device):
    kwargs = torch.load(source, map_location="cpu", mmap=True, weights_only=True)["metadata"][
        "kwargs"
    ]
    codec = source_codec(source, device)
    state = {}
    for name, tensor in codec.model.state_dict().items():
        _store(state, name, tensor)
    _save(output, precision, "codec", state, {"kwargs": json.dumps(kwargs)})


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint", type=Path, default=Path("../Irodori-TTS-v5-Small/model.safetensors")
    )
    parser.add_argument(
        "--codec-repo", type=Path, default=Path("../Semantic-DACVAE-Japanese-32dim/weights.pth")
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--precision", choices=OPT_PRECISIONS, nargs="+", default=OPT_PRECISIONS)
    parser.add_argument("--component", choices=("model", "codec", "both"), default="both")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    device = torch.device(args.device)
    for precision in args.precision:
        resolve_runtime_dtype(precision=precision, device=device)
        folder = args.output_dir / precision
        folder.mkdir(parents=True, exist_ok=True)
        for component, source, export in (
            ("model", args.checkpoint, export_model),
            ("codec", args.codec_repo, export_codec),
        ):
            if args.component in (component, "both"):
                path = folder / f"{component}.safetensors"
                if path.resolve() == source.resolve():
                    raise ValueError(f"Refusing to overwrite source {source}")
                with torch.cuda.device(device):
                    export(source, path, precision, device)


if __name__ == "__main__":
    main()
