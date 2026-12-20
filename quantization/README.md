# Optimized inference weights

Run the commands from the repository root. The examples use a local v5 Small RF
`model.safetensors` with its `tokenizer/` directory and the full 48 kHz
Semantic-DACVAE-Japanese-32dim `weights.pth`. See the
[CUDA inference guide](../docs/inference.md#optimized-cuda-inference) for kernel
requirements and autotuning. The TorchAO exporter is a separate workflow.

## Export

If the calibration files in the table below already exist for these checkpoints,
export FP16 directly and stage the two low-bit formats for conditioning and
decoder calibration. The final command publishes the compact MXFP8 and W4A8
pairs alongside FP16. Point the Optimized sources at these three directories
under `../opt_weights`. The staging files are only needed for calibration.

```powershell
python -m quantization.export --precision fp16 --output-dir ../opt_weights
python -m quantization.export --precision mxfp8 w4a8 --output-dir ../calibration/staging --scales ../calibration/sm120_scales.safetensors
python -m quantization.calibrate_conditioning --base ../calibration/staging --fp16-dir ../opt_weights/fp16 --output ../opt_weights --samples ../dataset/jsut_calibration/calibration.json --audio ../dataset/jsut_ver1.1
```

FP16, MXFP8 and W4A8 inference require exported files. Each MXFP8 or W4A8
model export supports `--attention-precision int8` (default), `mxfp8` or
`fp16`. Switching attention precision or disabling FP32 decoder accumulation
with `--no-decoder-fp32-accum` requires no recalibration or additional checkpoint.

For FP16 alone, no calibration is needed.

```powershell
python -m quantization.export --precision fp16 --output-dir ../opt_weights
```

Use `--component model` or `--component codec` for an independent export.
`--precision` accepts one or more of `fp16 mxfp8 w4a8`. Override the default inputs
with `--checkpoint`, `--codec-repo` and `--device cuda:1`. Use a fresh output
directory for each checkpoint pair. Exporting to an existing directory replaces
the selected files.

Each format gets its own directory with `model.safetensors`, a copy of the
bundled `tokenizer/` when available and `codec.safetensors`. The files include
the remaining FP16 layers, configuration and kernel-ready projection weights.
MX formats store packed codes, E8M0 scales, input transforms and the decoder's
mean projections. The model file omits the dense projections they replace.
The codec contains both the encoder and decoder. Inference reads these files
directly and needs no calibration files or original weights. If the original
checkpoint had no bundled tokenizer, the configured tokenizer must be available.
The loader requires `irodori-optimized-v2` for both files. Re-export all
installed variants together when upgrading. The codec omits the six auxiliary
modules in each decoder block that synthesis skips. Watermark parameters
and the FP16 mean projections are retained.

### Text and caption backbones

Each ModernBERT backbone has 25 layers. The exporter packs the token table and
the four attention and MLP matrices in every layer. MXFP8 uses E4M3 throughout
these weights. The default W4A8 export uses MXFP8 throughout the text backbone.
Its caption backbone uses E2M1 except for the 25 MLP output matrices, which
use MXFP8 to limit conditioning error. Both use E8M0 scales per 32 channels.
Both quantized exports read the same fitted MXFP8 text artifact by default.
The caption tensors come from the backbone calibration for the selected model
precision. The text artifact includes the embeddings and LayerNorm gains.
The embedding kernel expands the requested rows directly into FP16.
Layer normalization, rotary embeddings and backbone attention stay in FP16.

The two backbone calibration runs use [sample inputs](backbone_samples.json)
with separate text and caption activations. Pass `--samples PATH` to supply
your own JSON object with `text`, `voice` and `style` arrays of at least five
strings each. The script adds the caption prefixes, excludes padding, and
reserves every fifth input starting with the first for validation. It compares
plain rounding with channel smoothing for MXFP8. For MXFP4 it also compares
blockwise rounding and coordinate refinement using activation correlations.
The token table uses weight-only rounding, so tokens absent from calibration
are still represented.

Use `--caption-reference PATH` to compare a new caption fit with a backbone
calibration file for the same source checkpoint and precision. Choose a separate
`--output` path. The check compares the final normalized voice and style features
against FP16 using the packed inference kernels, first one prompt at a time and
then in batches of up to eight. Both roles share one caption backbone. If any
validation relative L2 error increases, the output retains the reference caption
tensors. The text backbone always uses the new fit. This check runs offline and
requires no extra inference work.

```powershell
python -m quantization.calibrate_backbones --precision mxfp8 --samples samples.json --caption-reference ../calibration/sm120_mxfp8_backbones.safetensors --output ../calibration/checked/sm120_mxfp8_backbones.safetensors
```

### Text backbone reconstruction

For the default text fit, collect JSUT projection calibration, export a base
using `--no-text-fit`, then install the fitted text tensors. The final export
uses the installed text fit for both low-bit models. These commands assume
the model and codec calibration files in the table below already exist.

```powershell
python -m quantization.calibrate_backbones --precision mxfp8 --samples ../dataset/jsut_calibration/calibration.json --output ../calibration/jsut/sm120_mxfp8_backbones.safetensors
python -m quantization.calibrate_backbones --precision w4a8 --samples ../dataset/jsut_calibration/calibration.json
python -m quantization.export --component model --precision mxfp8 --no-text-fit --mxfp8-backbones ../calibration/jsut/sm120_mxfp8_backbones.safetensors --scales ../calibration/sm120_scales.safetensors --output-dir ../calibration/experimental/exports/jsut
python -m quantization.calibrate_text --precision mxfp8 --base ../calibration/experimental/exports/jsut/mxfp8/model.safetensors --samples ../dataset/jsut_calibration/calibration.json --output ../calibration/experimental/exports/text_fit/mxfp8/model.safetensors --install-text-fit
python -m quantization.export --component model --precision mxfp8 w4a8 --scales ../calibration/sm120_scales.safetensors --output-dir ../calibration/staging
```

The installed artifact lives at `../calibration/sm120_mxfp8_text.safetensors`.
The exporter verifies its source checkpoint fingerprint. Gradio and inference
only need the final exported weights. For an explicit alternative, pass a
complete fitted model via `--mxfp8-text-checkpoint PATH`.

`quantization.calibrate_text` takes a complete optimized model as its base.
For `--precision mxfp8` the base must contain an MXFP8 text backbone.
The two 4-bit modes use a base with W4A8 text, which you can export with
`--precision w4a8 --w4a8-text w4a8`.
Pass the corresponding unquantized checkpoint with `--checkpoint` and a JSON
file with a `text` array to `--samples`. The output includes the bundled tokenizer
and preserves every tensor outside the text backbone. Use a separate output
directory for each fit.

```powershell
python -m quantization.calibrate_text --precision w4a8 --base ../calibration/experimental/exports/jsut/w4a8/model.safetensors --samples ../dataset/jsut_calibration/calibration.json --output ../calibration/experimental/exports/text_fit/w4a8/model.safetensors
python -m quantization.calibrate_text --precision w4a16 --base ../calibration/experimental/exports/jsut/w4a8/model.safetensors --samples ../dataset/jsut_calibration/calibration.json --output ../calibration/experimental/exports/text_fit/w4a16/model.safetensors
```

MXFP8 keeps the E4M3 projection codes and fits the embeddings, channel scales
and normalization gains with MXFP8 activation rounding. The 4-bit modes
store E2M1 weights with E8M0 scales per 32 channels. W4A8 starts
from the base model's text projection codes. W4A16 refits them with FP16
activations. It compares channel scaling strengths and solves for inverse
channel scales with the quantized weights fixed. A fused kernel expands
weight tiles into FP16 during multiplication. The checkpoint stores
`w4a16_scales` in row order for that kernel.

The fit searches for a shift and gain per token embedding before LayerNorm.
It then tunes channel scales and LayerNorm gains using the final normalized
text conditioning features of the FP16 teacher. Training uses tagged, stripped
and paired sentences. Validation uses every fifth source row before
augmentation, both tagged and stripped. The run retains the lowest mean
validation error over the initial fit and `--epochs` passes (default 5).

In Gradio, add the complete exports to the source list under distinct names.
Select one under **Override model components → Text backbone** to isolate the
effect. The text selector shows the backbone precision separately from the
whole-model precision.

## Calibrate from scratch

Run only the rows needed for the components you plan to export. Calibration
records inputs from the FP16 model. Use the same source weights during export.
The loader verifies the source fingerprint for each calibration.

| Component | Command | Default intermediate file |
| --- | --- | --- |
| MXFP8 model | `python -m quantization.calibrate_mxfp8` | `../calibration/sm120_scales.safetensors` |
| MXFP8 backbones | `python -m quantization.calibrate_backbones --precision mxfp8` | `../calibration/sm120_mxfp8_backbones.safetensors` |
| MXFP8 decoder | `python -m quantization.calibrate_w8a8` | `../calibration/sm120_w8a8_codec.safetensors` |
| W4A8 model | `python -m quantization.calibrate_mxfp4` | `../calibration/sm120_mxfp4_model.safetensors` |
| W4A8 backbones | `python -m quantization.calibrate_backbones --precision w4a8` | `../calibration/sm120_w4a8_backbones.safetensors` |
| W4A8 decoder | `python -m quantization.calibrate_mxfp4 --decoder` | `../calibration/sm120_mxfp4_codec.safetensors` |

Each calibration command accepts `--output PATH` to change the intermediate
file location. Pass that path to `quantization.export` using the corresponding
option below. The exporter checks each file against its source checkpoint.

| Export option | Calibration | When omitted |
| --- | --- | --- |
| `--scales` | MXFP8 diffusion smoothing | Export unsmoothed diffusion projections |
| `--mxfp8-backbones` | MXFP8 backbones | Read the default intermediate file |
| `--w4a8-backbones` | W4A8 caption and optional 4-bit text projections | Read the default intermediate file |
| `--w4a8-text` | Text precision for W4A8 exports | `mxfp8` |
| `--mxfp8-text-checkpoint` | Complete fitted MXFP8 model providing text weights, embeddings and normalization | Read the installed text fit |
| `--no-text-fit` | Use the MXFP8 backbone calibration alone to build a base model | Use fitted MXFP8 text |
| `--w8a8-codec` | MXFP8 decoder | Read the default intermediate file |
| `--mxfp4-model` | W4A8 model | Read the default intermediate file |
| `--mxfp4-codec` | W4A8 decoder | Read the default intermediate file |

For decoder and W4A8 calibration, add `--ref-wav path/to/speaker.wav` to
condition half the prompts on a speaker. Native W4A8 uses MXFP4 weights and
MXFP8 activations. Its default `--recipe auto` tests smoothing, permutations
and rotations against held-out data. A rotation must reduce relative error
by more than 5% to justify the extra work. Use `--help` for forced recipes.
`calibrate_w4a8.py` and `emulation.py` contain offline NVFP4 experiments.
Their default outputs go to `../calibration/experimental/` and are incompatible
with the native MXFP4 path.

## Compact conditioning and decoder exports

Start from complete FP16, MXFP8 and W4A8 exports of the same model and codec.
Use a local calibration JSON containing arrays of `id`, `text`, `voice` and `style`.
Each ID names a WAV file without the extension under `--audio`. Provide at least
96 rows for the model or 24 for the codec alone. Keep evaluation clips separate.
The FP16 teacher encodes the recordings, transcripts and captions independently.

```powershell
python -m quantization.calibrate_conditioning --base ../calibration/staging --fp16-dir ../opt_weights/fp16 --output ../opt_weights --samples ../dataset/jsut_calibration/calibration.json --audio ../dataset/jsut_ver1.1
```

`--fp16-dir` defaults to `BASE/fp16` when all three formats are staged together.
Use `--component model` or `--component codec` to export one component.
Use `--precision mxfp8` or `--precision w4a8` to export one format. The output
directory must be separate from the base directory. It contains complete
exports with the base backbones, denoiser and residual decoder weights intact.
Inference needs only the selected exports and tokenizer.

| Projection | MXFP8 | W4A8 |
| --- | --- | --- |
| DiT context keys and values | MXFP8 | MXFP8 |
| Speaker blocks 1–3 | FP16 | FP16 |
| Speaker blocks 4–8 | MXFP8 | W4A8 |
| All eight continuation blocks | MXFP8 | W4A8 |
| Decoder input and 12× upsampler | MXFP8 | W4A8 |
| 10× upsampler | MXFP8 | MXFP8 |
| 8× and 2× upsamplers, mono output | FP16 | FP16 |

The model calibration fits on 80 clips and selects rounding on the next 16.
The first three speaker blocks stay dense because errors there propagate
through the reference sequence. Context projections share one matrix per
condition across the 12 diffusion blocks. Each matrix stores keys in layer
order followed by values in layer order.

The decoder calibration fits on 20 clips and validates on four. It centers
each input channel and saves the FP16 projection of that center for each
filter tap. The overlap kernel restores only taps with valid input samples
at the clip boundaries. The compact codec stores the DACVAE layers used by
the mono output head and omits its unused auxiliary network. Irodori's
separate SilentCipher processing is unchanged.

## Load and verify

Model and codec precisions are independent. For example, use a W4A8 model
with an MXFP8 codec.

```powershell
python infer.py --checkpoint ../opt_weights/w4a8/model.safetensors --model-precision w4a8 --codec-repo ../opt_weights/mxfp8/codec.safetensors --codec-precision mxfp8 --rf-cuda-graph --text "こんにちは。" --output-wav outputs/example.wav
python profile_sm120.py --packed-dir ../opt_weights --model-precision w4a8 --codec-precision mxfp8
```

In Gradio, add the exported files to a [local source list](../docs/inference.md#local-weight-sources-in-gradio).
Choose the model source and the precision for each component. Use **Advanced
weight sources** to load a separate codec or individual components from
other compatible exports.

## TorchAO

Use `python -m quantization.quantize_checkpoint --help` for the separate TorchAO
weight-only profiles supported by the standard model loader. The repository-root
`quantize_checkpoint.py` entry point forwards to this command.
