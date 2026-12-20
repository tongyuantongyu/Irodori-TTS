# CuTe DSL kernel references for Irodori v5 Small on SM120

The [RTX 5080 measurements](README.md#sm12x-scale-handling) support two
changes in the SM12x implementation. SwiGLU uses integer scale extraction
and reciprocal multiplication, and GEMM stages scales per 32-channel
K block. The decoder has a different constraint. At 96 channels its 64-sample mean spans
eight groups of eight rows, so the way those rows are distributed across
warps matters more than the choice of vector load.

Sections below give techniques and candidate experiments. Saving 1 µs in
each of 12 blocks over 40 steps saves at most 0.48 ms per utterance before
any setup costs.

## Source map

Paths below use these prefixes relative to the workspace next to this repository.
The revisions identify the local checkouts inspected. Inference has no dependency
on these directories.

| Prefix | Directory | Revision |
| --- | --- | --- |
| TRT | `ref/TensorRT-LLM/tensorrt_llm/_torch/` | `644a6137` |
| CL | `ref/cutlass/examples/python/CuTeDSL/cute/blackwell_geforce/kernel/` | `e85fea6` |
| FA | `ref/flash-attention/flash_attn/cute/` | `0d037635` |
| TMA | `ref/flash-attn-4-sm120/build/torch-cuda/` | `6011704` |
| FI | `ref/flashinfer/flashinfer/` | `ae07c6e6` |
| Q | `ref/quack/quack/` | `79fc6ac` |

Irodori paths starting with `kernels/` are relative to
[`irodori_tts/opt_inference/`](../irodori_tts/opt_inference/).

## FP16 fusions

### 1. Reuse the same rotation coefficients

TRT `attention/kernels/blackwell/dspark/rmsnorm_rope.py`,
`DSparkRMSNormRoPEKernel.kernel`, indexes pairs of coefficients by token
and feature pair. It loads the coefficients before completing normalization.
The row index is shared by all heads for a token.

Irodori's `kernels/cute_fusions.py` uses eight lanes per 64-wide head.
Each of the first ten heads computes the same 32 sine/cosine pairs. For
the 30 s case with three branches, 750 tokens and 12 FP16 blocks this is
8.64 million pairs per step. A table indexed by branch and token needs only
72,000 pairs. Fill a graph-owned `[B, T, 32, 2]` buffer when
`VelocityGraph.condition` refreshes `start`, outside the replayed sampler.
Use FP16 storage under the inference precision constraint. Keep the table
address fixed across graph replays, and index relative to each branch's
start. Reusing stale coefficients would silently break continuation.

Compare this against a candidate that preserves the current arithmetic.
One eight-lane subgroup per warp computes the four pairs per lane and
broadcasts them with shuffles to its neighbors. Each warp processes four
heads from the same token because 160 vectors per row is divisible by 32.
Only the third warp straddles rotated and plain heads. Every lane must
participate in the shuffles before the branch. The two candidates trade
coefficient rounding and cache traffic against shuffle latency.

### 2. Reduce instruction count and register pressure

| Operation | Source | Experiment |
| --- | --- | --- |
| SwiGLU | Q `activation.py`, `sigmoid`, `silu_tanh`, `swiglu_tanh` | Compare fast `exp2(-x * log2(e))` plus approximate reciprocal with `x/2 + (x/2) * tanh(x/2)`. Use paired register math where supported. Preserve the FP16 rounding of SiLU before the multiply by the second input. Test negative tails where tanh can round to −1. |
| Modulated RMSNorm | Q `rmsnorm.py`, `RMSNorm.kernel`, and FI `norm/kernels/fused_add_rmsnorm.py`, `FusedAddRMSNormKernel` | Sweep threads per **row** independently of rows per block. A warp currently keeps five vectors of eight widened values live per lane. Keep the rounded residual in FP16 registers and widen again after the reduction. Compare against two warps per row with one shared partial per warp, especially at 375 rows. |
| Residual plus quantized output | TRT `kernels/blackwell/gate_add_rmsnorm_fp8.py`, `GateAddRMSNormFp8Kernel` | Preserve rounding at the residual write and feed the same value into the square sum. Adapt the epilogue to modulation and block-wise E8M0. The reference uses static E4M3 scaling. Irodori's Triton `sm12x/fused.py` already fuses these operations, so measure the complete output including scales. |

## MXFP8 packing for both low-bit models

FI `quantization/quantization_cute_dsl_utils.py` implements
`float_to_ue8m0_fast` and `ue8m0_to_inv_scale_fast`. Q
`blockscaled/quantize_utils.py` implements `quantize_chunk_rowwise` and
`quantize_sf_slots`. The latter uses a max-absolute-value fold with
`cute.arch.fmax(..., abs=True)`, butterfly shuffles and one final sign
clear. It writes scalar scale bytes to avoid spilling a tile of scale
registers. Check installed DSL support for the intrinsic.

1. `kernels/sm12x/cute_swiglu.py` uses exponent extraction in `build_pack`. For a positive normal
   FP32 register holding `peak = max(amax, 4.48e-18)`, the E8M0 byte is
   `((bitcast_u32(peak) + 0x1fffff) >> 23) - 8`. This follows from
   `448 = 1.75 * 2^8`. The addition carries exactly when the significand
   exceeds 1.75. The inverse scale is `bitcast_f32((254 - byte) << 23)`.
   This simplified expression assumes finite inputs in the model's range.
   Test zeros and values immediately below, at and above each power-of-two
   multiple of 448. Approximate log2 can disagree near a boundary.
   `sm12x/mx_attention.py` already uses integer exponent extraction after
   division with a different floor. Keep each operation's own floor.
2. Compare four lanes × eight values to two lanes × sixteen. FI
   `quantization/kernels/mxfp8_quantize.py`, `MXFP8QuantizeSwizzledKernel`,
   uses both. Two lanes save one shuffle but double the live values.
   Keep the smoothed SwiGLU output in registers until conversion so the
   maximum is taken after smoothing. Measure local-memory spills.
3. The same file's `MXFP8QuantizeTile128x4Kernel` groups dispersed byte
   stores into contiguous scale tiles through shared memory. Test this only
   if scale writes generate many memory transactions. Width 3680 gives
   115 groups of 32. Preserve the last padding exponent of 127 in the
   116th slot for the TMA consumer. The decoder uses different scale layouts.

## Attention at head dimension 64

### FP16

FA `flash_fwd_sm120.py`, `FlashAttentionForwardSm120.can_implement`,
applies the SM120 shared-memory limit to the warp MMA implementation in
`flash_fwd.py`, `FlashAttentionForwardSm80`. Its useful techniques are
keeping Q in registers, staggering K and V loads, reusing shared storage for
the output, and separating iterations that require masks.

* The [CuTe attention kernel](../irodori_tts/opt_inference/kernels/sm12x/cute_attention.py)
  issues one copy group for K and V per tile. It uses two buffers and loads
  the V fragment after the softmax. Four warps process 32 keys per iteration.
  The [code generation comparison](cute_gap_analysis.md) reports register
  use, barrier count and measured timings.
* Test staging Q through shared memory for vectorized loads and
  `ldmatrix`. The benchmark loads Q and gate values through scalar indices.
  Try reusing V storage to rearrange the final fragment for contiguous
  128-bit gate reads and output writes. Include the barrier in the timing.
* For dense targets, skip mask reads only on tiles known to contain
  entirely valid keys. `Plan.allowed` concatenates six masks. Even a full
  64-key tile may have invalid entries in a mixed-length batch. A per-tile
  flag prepared during conditioning can preserve arbitrary holes. Test
  mixed, all-valid and completely masked tiles.
* TMA `flash_fwd_sm120_tma.py`, `FlashAttentionForwardSm120Tma` and
  `get_smem_layout_atom_tma`, provide a second design with one DMA warp,
  separate K/V barriers and TMA-compatible `Swizzle(B,4,3)`. The extra
  warp and descriptor setup may be expensive at only 448 or 896 key slots.
  Compare after testing the simpler asynchronous pipeline.

### INT8 or MXFP8 Q/K with scaled MXFP8 P/V

FI `cute_dsl/sparse/sm120_blk64/flash_fwd_sm120_sage.py` has a usable
`MmaInt8Op`, `_gemm_qk_int8` and `_convert_c_layout_to_a_layout_fp8`.
These show how to keep Q in registers and feed the QK accumulator layout
into the P operand. Its kernel assumes head dimension 128, sparse masks,
one K scale per tile and ordinary FP8 P/V. Irodori needs dense 64-wide
heads, one INT8 scale per token and head, or two E8M0 scales per head.
Scale each INT8 score by the corresponding key scale before the row max.

FI's `_online_softmax_fp8` folds the P multiplier into the exponent.
For Irodori, try `u = exp2(score_log2 - (row_max_log2 - 8))` so the
FP8 conversion directly consumes values up to 256. Accumulate the
denominator in the same units, divide it by 256 once at finalization,
and retain exponent 119 on the scaled P operand. Check rounding near
FP8 conversion boundaries. Delaying the row-max update can exceed the
representable P range with this fixed scale.

TRT `visual_gen/cute_dsl_kernels/blackwell/deco_attention/sm120/fp8pv/mma.py`,
`mma_phase`, schedules P/V and the following Q/K together. This is a useful
way to overlap operand loads if register pressure permits. Its NVFP4 Q/K,
ordinary FP8 P/V and mean correction are specific to that algorithm.

## GEMM and decoder kernels

| Source | Application to Irodori |
| --- | --- |
| FI `gemm/kernels/dense_blockscaled_gemm_sm120_b12x.py`, `DenseGemmKernel` | Compare its small-M warp arrangements against `sm12x/b12x.py`. At M=375 and N=1280 the current 128×128 grid has 30 useful output tiles and the 128×64 grid has 60. A 64×64 candidate has 120 on an 84-SM GPU. Offset A scales within the 128-row atom and measure duplicated scale fetches. A 16-row decode tile is a poor starting point for 375–2250 rows. |
| Q `gemm_kernel/sm120.py`, `GemmSm120`, `_make_sf_copy_block`, `_fp4_shift_block` | `kernels/sm12x/b12x.py` slices each K block before filtering broadcast modes. This bounds the number of live scales. Keep the sub-byte unpack and operand alignment for E2M1 weights. |
| CL `blockscaled_gemm/dense_blockscaled_gemm_persistent_pingpong.py` and `dense_blockscaled_gemm_persistent_cooperative.py`, `Sm120BlockScaledGemmKernel` | Benchmark independent output tiles per warp group versus multiple groups on one tile. Prioritize wide 5120/7360 projections with enough tiles to overlap the epilogue. Use `_compute_stages` to budget the output buffer, scales and barriers. SM120 uses warp MMAs and a single-CTA cluster here. |
| CL `conv/dense_implicit_gemm_fprop.py`, `Sm120DenseImplicitGemmFpropKernel`, and `conv/dense_blockscaled_implicit_gemm_fprop.py`, `Sm120BlockScaledDenseImplicitGemmFpropKernel` | Treat a temporal convolution as unit depth and height. TMA im2col gathers dilated taps, TMA stages filters and filter scales, and asynchronous copies gather activation scales. Start with MXFP8 C=384 or 768. The example requires matching input/filter types and MXFP8 C divisible by 128. C=96/192 and mixed W4A8 need a different layout. Preserve the per-tap mean correction. |

For **decoder packing**, first test a CTA per 64-time × 32-channel tile at
C=96. Assign eight warps to eight time ranges. Each lane holds eight
channels for one time, so four adjacent lanes own a group scale. Compute
one partial sum per channel per warp, then combine the eight partial sums
in shared memory. Broadcast the mean and pack each time independently. This
reduces live FP16 Snake outputs per lane from 64 to eight. For C=192 use
four warps over 32 times. For C=768 a four-time window needs just half
a warp, so put two independent windows in each warp. Use the true valid
count in the last window. Keep the existing centered decoder and phase
correction semantics in every case.

## Additional RTX 5080 observations

* Sharing RoPE coefficients via warp shuffles took 9.82 µs for 2250 rows
  versus 9.72 µs with direct evaluation. Keeping RMSNorm values in half
  registers had little effect. The tanh SiLU formula changed FP16 rounding.
* Separate K and V copy groups on the 30 s, three-branch input took
  98.07 µs with four warps and 32 keys. The joint copy took 92.33 µs and
  Triton took 78.55 µs.
* For 96 decoder channels at 30 s, distributing a window over eight warps
  reduced CuTe packing from 925 to 685 µs. Triton took 514 µs. The extra
  shared reduction also cost time for 192 channels.
* The 64×64 GEMM tile helped the 750-row, 1280-column W4A8 projections.
  It lost on the 375-row projections and most wide shapes. The profile
  keeps 128-row tiles to limit compilation cost.

## Deciding which candidates to ship

Run the [benchmark commands](README.md#reproduce) at all three guidance
branch counts. Check actual FP16 residual writes, packed data and scales,
graph replay with changed conditioning, and all 60 captured attention
inputs. Inspect PTX for `kind::mxf8f6f4.block_scale` on each MX product
and `s32.s8.s8.s32` on INT8 Q/K. Compare local-memory accesses, active
warps, barrier stalls and memory transactions before changing tile sizes.
Interleave 15 s and 30 s synthesis variants using the same checkpoints.
Review latent drift for any change to arithmetic and the 12 kHz band for
decoder changes. Keep scheduling choices local to the GPU profile.
