# RTX 5080 kernel experiments

These scripts compare v5 Small and Semantic-DACVAE-Japanese-32dim kernels on SM120.
The experiments run in a separate process and leave the inference defaults unchanged.
The [CuTe DSL reference report](cute_references.md) maps techniques from six
local repositories to the kernels below. The [code generation comparison](cute_gap_analysis.md)
explains the measured differences. The RTX 5080 profile selects CuTe for
aligned FP16 DiT attention and some decoder shapes. Triton covers the other
shapes and provides the portable FP16 path.

## Paired inference measurements

With FP16 weights, `--paired-attention` changes only the gated attention
implementation. All other kernels follow the same RTX 5080 profile. The
following medians use 40 alternating runs per backend at seed 42, in ms.
Total time includes decoding and the audio copy to CPU.

| Duration | Triton sampling | CuTe sampling | Triton total | CuTe total |
|---|---:|---:|---:|---:|
| 15 s | 107.24 | 105.79 | 127.42 | 126.25 |
| 30 s | 203.63 | 203.41 | 243.57 | 242.84 |

The 15 s advantage repeated. At 30 s the difference changed sign in a
separate 16-run check. The 5080 profile selects CuTe for the measured
FP16 shapes based on the individual kernel timings below.

Within each backend the seed 42 waveform repeated exactly. Switching
attention kernels changed the trajectory. Over seeds 42, 43 and 44, median
relative L2 at decoder input was 13.2% for 15 s and 12.3% for 30 s.
This measures numerical drift. Listen to the paired WAVs to assess quality.

For the MXFP8 decoder, 90 rotating graph replays used the same saved FP16
latents for each variant. Median times in ms include the complete decoder
on the GPU. The baseline uses a single group per Triton program and
logarithmic scale selection. The tuned variants use integer exponent
selection and retain the window-mean correction.

| Duration | Baseline | Tuned Triton | Profile with CuTe |
|---|---:|---:|---:|
| 15 s | 16.32 | 16.22 | 16.22 |
| 30 s | 32.88 | 32.67 | 32.65 |

All three decoder variants produced identical samples on these two inputs,
including the 12 kHz band. CuTe speeds up individual packing calls. Its
incremental effect on full decoder time is within run variation.

## SM12x scale handling

[CuTe SwiGLU](../irodori_tts/opt_inference/kernels/sm12x/cute_swiglu.py)
combines SiLU, multiplication, channel smoothing and packing. Four lanes
share a 32-channel peak. Integer exponent extraction gives the E8M0 scale
directly. The RTX 5080 profile uses 64 threads from 375 rows upward.
[CuTe GEMM](../irodori_tts/opt_inference/kernels/sm12x/b12x.py) loads both
scale fragments alongside each 32-channel K block. This applies to both
weight formats and the W4A8 decoder, including its fused residual epilogue.

The paired comparison below uses INT8 Q/K, three warmups and rotating CUDA
graph replay order. Each pair uses one exported checkpoint and the same
40-step prompt and seed. The baseline uses Triton packing and loads GEMM
scales once per 128-channel stage. The measured values are median total
milliseconds, including the decoder and CPU audio transfer.

| Weights | Runs | 15 s baseline | 15 s optimized | 30 s baseline | 30 s optimized |
|---|---:|---:|---:|---:|---:|
| MXFP8 | 18 | 97.88 | 96.63 | 176.63 | 174.84 |
| W4A8 | 20 | 99.50 | 98.74 | 175.50 | 174.99 |

All four seed 42 waveform pairs were identical. The W4A8 checkpoint uses
calibrated rotations and retains its transform kernel. Its small timing
differences are sensitive to run variation. The MXFP8 packer uses approximate
reciprocals, so other inputs may round differently.

The PTX for both GEMM tile widths uses `kind::mxf8f6f4.block_scale.scale_vec::1X`
with E8M0 factors. This was checked for the MXFP8 model, W4A8 model, sliding
decoder windows and fused pointwise decoder projections.

## Synthesis

Median milliseconds from request validation through decoding, including the audio
copy to CPU. Each row uses the indicated precision for **both model and codec**.
Only the named kernels change within a row group. Each variant has its own CUDA
graphs. The benchmark warms each variant, saves seed 42 audio, then rotates the
execution order over 12 timed runs. The prompts come from `profile_sm120.py`,
with 40 steps, no reference audio, no trimming and no watermarking.

| Model and codec | Variant | 15 s (ms) | 30 s (ms) | 15 s latent drift | 30 s latent drift |
|---|---|---:|---:|---:|---:|
| FP16 | Triton | 127.75 | 245.39 | — | — |
| FP16 | CuTe SwiGLU | 127.54 | 244.05 | 0 | 0 |
| FP16 | CuTe Q/K | 126.67 | 243.68 | 7.6% | 11.4% |
| FP16 | Both CuTe kernels | 128.20 | 243.13 | 7.6% | 11.4% |
| MXFP8 | FP16 attention | 98.84 | 183.98 | — | — |
| MXFP8 | MXFP8 attention | 97.82 | 176.17 | 40.9% | 25.2% |
| MXFP8 | INT8 Q/K, MXFP8 P/V | 99.02 | 176.03 | 25.5% | 30.8% |
| MXFP8 | INT8 Q/K, FP16 P/V | 99.03 | 182.10 | 27.9% | 25.5% |
| W4A8 | FP16 attention | 99.72 | 180.15 | — | — |
| W4A8 | MXFP8 attention | 98.61 | 172.95 | 34.2% | 22.4% |
| W4A8 | INT8 Q/K, MXFP8 P/V | 98.61 | 175.21 | 25.2% | 23.1% |
| W4A8 | INT8 Q/K, FP16 P/V | 100.47 | 180.89 | 22.7% | 20.8% |

The attention experiments change the first ten DiT blocks. The last two retain
FP16 attention. P and V denote the softmax probabilities and values. Latent drift
is the median relative L2 distance at decoder input over seeds 42–49, paired with
the first row **of the same precision** at the same seed. It measures sensitivity
to arithmetic changes. Timing and prosody changes can yield large distances even
when speech sounds similar. Listen to the paired WAVs before judging quality.

CuTe SwiGLU gave identical seed 42 audio for both durations. Different reduction
and math rounding in Q/K preparation changed the trajectories. Across a separate
20-run FP16 check, Q/K saved 0.33 and 3.65 ms, respectively. Small differences
in the table are sensitive to run variation. The INT8/MXFP8 variant took longer
in the sampling stage in all four comparisons with MXFP8 attention, even where
the overall synthesis medians were close.

## CuTe DSL and Triton

Median CUDA event times in microseconds per call on the RTX 5080. Each
column reports the fastest measured configuration for that backend.
DiT rows use three guidance branches, 375 or 750 queries and 448 or 896
key slots. The decoder rows identify the channel count. Standalone
activation timings exclude convolution.

| Operation | Triton 15 s | CuTe 15 s | Triton 30 s | CuTe 30 s |
|---|---:|---:|---:|---:|
| Gated residual, RMSNorm and modulation | 4.07 | 3.99 | 7.03 | 6.89 |
| FP16 SwiGLU | 6.32 | 6.06 | 20.30 | 13.96 |
| SwiGLU, smoothing and swizzled MXFP8 packing | 6.48 | 5.49 | 11.95 | 10.10 |
| Sigmoid gate | 2.39 | 2.38 | 3.98 | 3.95 |
| Q/K normalization, RoPE and V staging | 7.60 | 5.30 | 13.97 | 9.81 |
| FP16 masked attention and gate | 25.52 | 23.58 | 81.48 | 77.24 |
| Decoder Snake, 768 | 6.71 | 5.46 | 12.53 | 10.10 |
| Decoder bias and Snake, 768 | 6.92 | 5.81 | 12.87 | 10.67 |
| Decoder Snake, 96 | 349.72 | 347.95 | 697.87 | 696.96 |
| Decoder bias and skip, 96 | 503.00 | 502.49 | 1006.40 | 1005.91 |
| Snake, centering and MXFP8 packing, 768 | 11.05 | 9.19 | 21.21 | 17.88 |
| Same, 384 | 49.97 | 43.65 | 128.67 | 135.94 |
| Same, 192 | 257.63 | 259.88 | 520.41 | 520.92 |
| Same, 96 | 255.92 | 264.65 | 510.62 | 519.20 |

The standalone gate and bias/skip candidates stay in the benchmark. Both
backends perform similarly. Small differences fluctuate with clocks and cache
state, especially FP16 SwiGLU at 2250 rows. The RTX 5080 defaults use
64 threads for SwiGLU and 128 for Q/K preparation. The 384-channel centered
packer uses CuTe through 45000 samples at batch one, then tiled Triton.
All window sizes retain the FP16 mean correction.

The implementations draw on [Quack RMSNorm](https://github.com/Dao-AILab/quack/blob/main/quack/rmsnorm.py)
for vectorized reductions, FlashInfer's CuTe group quantizer for subwarp scaling,
and [FlashAttention's CuTe softmax](https://github.com/Dao-AILab/flash-attention/blob/main/flash_attn/cute/softmax.py)
for online normalization. The scripts cover the operations listed above. Convolution,
upsampling and GEMM kernels stay fixed during synthesis.

## Sage-style attention

[SageAttention](https://github.com/thu-ml/SageAttention) and its
[quantization code](https://github.com/thu-ml/SageAttention/blob/main/sageattention/triton/quant_per_block.py)
motivated the INT8 Q/K and key-centering experiments. FlashInfer 0.7.7's
SM120 sparse Sage example uses block masks and a BF16 preprocessing path.
Irodori needs FP16 inputs, per-key masks, partial RoPE, a sigmoid gate and
optional packed output for the next projection. `sage.py` implements these
requirements in Triton. These measurements apply to this adaptation only.

The uncentered version fuses normalization, RoPE, context staging and symmetric
INT8 quantization with one scale per token and head. The P/V path uses either
FP16 or E4M3 with E8M0 scales over 32 keys. The probability scale is fixed at
1/256. Generated SM120 PTX contains `satfinite.s32.s8.s8.s32` for INT8 Q/K and
`kind::mxf8f6f4.block_scale.scale_vec::1` for scaled P/V. Native MXFP8 attention
uses the scaled instruction for both products.

The times below include preparation and gated output at step 0, layer 0, with
an FP16 output buffer. Synthesis also exercises packing for the next projection.
The error column averages per-call relative L2 against Triton FP16 over 60
W4A8 activation captures, with equal weight for each layer, duration and step.

| Q/K and P/V | 15 s (µs) | 30 s (µs) | Mean output error |
|---|---:|---:|---:|
| FP16, FP16 | 33.15 | 93.19 | — |
| MXFP8, MXFP8 | 26.94 | 68.79 | 2.523% |
| INT8, MXFP8 | 29.49 | 76.15 | 1.505% |
| INT8, FP16 | 35.04 | 98.52 | 0.358% |
| Centered INT8, MXFP8 | 52.05 | 121.65 | 1.503% |
| Centered INT8, FP16 | 57.29 | 151.18 | 0.353% |

Subtracting a per-head mean over valid keys adds a reduction and repacking pass
for a change of less than 0.006 percentage points. INT8 Q/K with scaled MXFP8
P/V cuts isolated error by about 40% versus native MXFP8. That improvement
does not consistently carry through 40 sampling steps.

## Dynamic query centering with native MXFP8

[`mx_qcenter.py`](mx_qcenter.py) implements the query smoothing identity from
[SageAttention2](https://arxiv.org/html/2411.10958v2#S3.SS2) with both main
matrix products on SM12x block-scaled MXFP8. It uses three launches per call.

1. Normalize and rotate Q. For every head, compute a mean over each tile of 64
   query rows and pack the deviations into MXFP8. Exclude padding from the mean.
2. Normalize and rotate target K, merge the context, and pack K and V. Reuse
   FP16 K to compute the dot product with each query mean before quantization.
   The correction buffer holds one FP16 number per query tile and key. Masked
   keys get negative infinity.
3. Use the correction as the initial accumulator of the scaled Q/K product.
   The online softmax, scaled P/V product, gate and optional packed output
   remain fused. The generated PTX for both products uses
   `kind::mxf8f6f4.block_scale.scale_vec::1`.

At 750 queries and 896 keys with three branches and 20 heads the correction
buffer occupies 1,290,240 bytes. The RTX 5080 experiment uses four warps,
three pipeline stages and a 160-register limit for attention. The timings here
include the query and key/value preparation kernels.

| Attention | 15 s (µs) | 30 s (µs) | Mean output error |
|---|---:|---:|---:|
| Native MXFP8 | 26.75 | 68.55 | 2.523% |
| Centered MXFP8 | 34.58 | 83.34 | 2.131% |
| INT8 Q/K with MXFP8 P/V | 29.53 | 75.73 | 1.505% |

Centering reduced error on all 60 captured activations, with a 15.6% reduction
in mean relative L2.
The INT8 Q/K variant was faster and had lower mean error. This experiment
is isolated from the runtime selection and tuning profiles.

### Paired synthesis with query centering

Median total milliseconds over 16 interleaved runs. For each precision and
duration the last two columns give the median relative L2 distance at decoder
input from the FP16 attention run, using the same weights and seeds 42–49.

| Weights | Audio | FP16 ms | MXFP8 ms | Centered ms | INT8/MXFP8 ms | MXFP8 drift | Centered drift |
|---|---:|---:|---:|---:|---:|---:|---:|
| W4A8 | 15 s | 99.25 | 97.69 | 100.59 | 98.03 | 34.2% | 21.7% |
| W4A8 | 30 s | 181.67 | 174.57 | 177.94 | 174.99 | 22.4% | 22.6% |
| MXFP8 | 15 s | 99.50 | 97.45 | 100.61 | 98.81 | 40.9% | 35.2% |
| MXFP8 | 30 s | 183.73 | 176.75 | 179.54 | 177.75 | 25.2% | 27.4% |

Centering added 2.8–3.4 ms per utterance. It reduced latent drift in 24 of
32 paired trials. The two 30 s medians increased slightly. These numerical
comparisons cannot establish a listening preference.

## Reproduce

Run from the repository root with the [prepared model and codec](../quantization/README.md)
under `../opt_weights/{fp16,mxfp8,w4a8}`. The measurements used Windows, CUDA
13.5, PyTorch 2.14.1, triton-windows 3.9.0.post30 and nvidia-cutlass-dsl 4.9.0
with TVM FFI. Use separate output folders if changing the capture precision.
The W4A8 capture set needs about 1.2 GB of disk space.

```powershell
$env:OMP_NUM_THREADS = "3"
$env:IRODORI_TUNING_CACHE = "../sm120_profiles/lab.sqlite3"
$inputs = "../sm120_profiles/lab_inputs"
python -m benchmarks.bench_fusions
python -m benchmarks.capture_attention --output $inputs
python -m benchmarks.bench_attention $inputs --cute
python -m benchmarks.bench_synthesis --precision fp16 --paired-attention --runs 16 --output ../sm120_profiles/paired_audio --quality-seeds 43 44
python -m benchmarks.bench_attention $inputs
foreach ($mode in "fp16", "mxfp8", "w4a8") {
    python -m benchmarks.bench_synthesis --precision $mode --output ../sm120_samples/attention_lab --quality-seeds 43 44 45 46 47 48 49
}
python -m unittest tests.test_kernel_experiments
```

`bench_synthesis --paired-attention` writes `triton` and `tuned` WAVs and checks
repeatability for each backend. `bench_attention --cute` checks all 60
captured inputs and times layer 3. Add `--quick` to check only that layer.

`bench_fusions` uses seeded synthetic tensors at inference shapes and checks
each candidate against Triton. `capture_attention` records real DiT
inputs with graph capture disabled at steps 0, 19 and 39 (three, two and one
guidance branches). Replay pads the masked key tail to graph alignment.
`--cute` compares layer 3 of each shape. CUDA event measurements rotate graph
order for 13 rounds with 32 calls per graph, reduced to 12 calls for large
decoder tensors and 9 rounds of 16 calls for the FP16 attention core.

WAV names encode model and codec precision, duration, then variant. For FP16,
`fp16`, `cute`, `qk` and `both` correspond to the four FP16 rows above. For
quantized weights, `fp16`, `mx`, `i8mx` and `i8half` correspond to the four
attention variants. Only seed 42 is written. Extra seeds measure drift outside
the timing loop.

To reproduce the query centering comparison, run the attention benchmark above
and the following synthesis sweep. The four WAV suffixes are `fp16`, `mx`,
`qcenter` and `i8mx` in table order.

```powershell
foreach ($mode in "mxfp8", "w4a8") {
    python -m benchmarks.bench_synthesis --precision $mode --qcenter --runs 16 --output ../sm120_samples/qcenter --quality-seeds 43 44 45 46 47 48 49
}
```
