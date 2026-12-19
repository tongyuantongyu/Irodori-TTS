# Optimized inference weights

Run the commands from the repository root. The examples use a local v5 Small RF
`model.safetensors` with its `tokenizer/` directory and the full 48 kHz
Semantic-DACVAE-Japanese-32dim `weights.pth`. See the
[CUDA inference guide](../docs/inference.md#optimized-cuda-inference) for kernel
requirements and autotuning. The TorchAO exporter is a separate workflow.

## Export

For FP16 alone, no calibration is needed.

```powershell
python -m quantization.export --precision fp16 --output-dir ../opt_weights
```

Use `--component model` or `--component codec` for an independent export.
Override the default inputs
with `--checkpoint`, `--codec-repo` and `--device cuda:1`. Use a fresh output
directory for each checkpoint pair. Exporting to an existing directory replaces
the selected files.

The exporter creates an `fp16/` directory with `model.safetensors`, a copy of the
bundled `tokenizer/` when available and `codec.safetensors`. The files include
the remaining FP16 layers, configuration and kernel-ready projection weights.
The model file stores fused projections once.
The codec contains both the encoder and decoder. Inference reads these files
directly and needs no calibration files or original weights. If the original
checkpoint had no bundled tokenizer, the configured tokenizer must be available.

## Load and verify

```powershell
python profile_sm120.py --packed-dir ../opt_weights --model-precision fp16 --codec-precision fp16
```

## TorchAO

Use `python -m quantization.quantize_checkpoint --help` for the separate TorchAO
weight-only profiles supported by the standard model loader. The repository-root
`quantize_checkpoint.py` entry point forwards to this command.
