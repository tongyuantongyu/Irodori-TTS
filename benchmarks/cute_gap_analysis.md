# CuTe DSL and Triton on the RTX 5080

The [paired timings](README.md#cute-dsl-and-triton) cover the v5 Small
transformer and DACVAE fusions. The [tuning rules](../docs/tuning.md#rule-format)
select the implementation by shape. Timings are CUDA event medians over
rotating graph replays. Static instruction counts come from
`cuobjdump -res-usage -sass` on CuTe cubins collected through CUPTI and
Triton cubins retrieved from compiled kernels. They describe generated
code. They cannot tell how often a slow path runs.

## Masked FP16 attention

[CuTe](../irodori_tts/opt_inference/kernels/sm12x/cute_attention.py)
and [Triton](../irodori_tts/opt_inference/kernels/core.py) use 64 queries,
32 keys, head dimension 64 and four warps per block. Both use FP16 MMA
with online softmax and FP32 running sums in registers. Each compiled
kernel contains 32 `HMMA.16816.F16` instructions. Both include the output
gate. Q/K preparation is measured separately.

The CuTe kernel stages Q through a swizzled tile reused for the output.
Each lane transfers eight halves per global access and rearranges adjacent
pairs in shared memory for MMA. Each warp reads mask bytes in pairs.
While the current tile is consumed, an asynchronous copy fills the other
K/V buffer. One CTA barrier per iteration makes the new tile visible and
allows the previous buffer to be overwritten. V stays in shared memory
until the probability/value product.

| Compiled kernel | Registers per thread | Dynamic shared memory | Stack bytes | CTA barriers in loop |
|---|---:|---:|---:|---:|
| Triton, three stages | 128 | 24 KiB | 0 | 2 |
| CuTe, one K/V buffer | 164 | 16 KiB | 0 | 2 |
| CuTe, two K/V buffers | 126 | 24 KiB | 0 | 1 |

The two-buffer CuTe kernel emits four 128-bit gate loads and four 128-bit
output stores. Its asynchronous copies use 128-bit transfers. The generated
code has no local spills. The following replay timings include arbitrary
key masks from layer 3 of each capture. Each median uses 25 rounds of
20 invocations, in microseconds.

| Duration | Branches | Triton | CuTe, one buffer | CuTe, two buffers |
|---|---:|---:|---:|---:|
| 15 s | 3 | 25.52 | 24.39 | 23.58 |
| 15 s | 2 | 15.95 | 16.31 | 15.34 |
| 15 s | 1 | 11.75 | 10.98 | 11.14 |
| 30 s | 3 | 81.48 | 82.82 | 77.24 |
| 30 s | 2 | 53.79 | 55.22 | 50.92 |
| 30 s | 1 | 28.75 | 29.83 | 27.62 |

All 60 W4A8 captures used identical FP16 Q/K/V inputs for both backends.
CuTe repeated exactly on each input. Relative L2 against Triton was around
0.03% per attention call. Rounding differences can accumulate over all
40 sampling steps. Use `--paired-attention` to compare complete runs.

## Centered MXFP8 decoder packing

[CuTe packing](../irodori_tts/opt_inference/kernels/sm12x/cute_decoder.py)
and [Triton packing](../irodori_tts/opt_inference/kernels/sm12x/mx_decoder.py)
evaluate Snake, subtract per-channel window means and quantize the remaining
variation in groups of 32. The mean projection retains FP16 precision.
Both compute E8M0 exponents using the carry above 1.75 in the binary
significand, since E4M3 has a maximum of 448.

CuTe computes reciprocal alpha, smoothing factors and the valid time count
once and reuses them in registers. In the 96-channel probe this reduced
static reciprocal instructions from 145 to 18 and call sites from 152 to 8.
Four lanes own a time sample. At 768 channels each window contains four
samples, so a warp processes two independent windows. Butterfly offsets
4 and 8 stay within each half warp. Wider windows use the full warp.

Triton processes four adjacent channel groups per program at 768 channels
and two at 384. The 192- and 96-channel cases use four warps for a single
group. These choices keep the two reductions local and preserve the
time-contiguous scale layout. CuTe wins at 768 and at 384 for the shorter
input. The profile keeps Triton for the longest, bandwidth-limited tensors.

## Smaller fusions

At 375 rows, one CuTe warp per 1280-wide RMSNorm row took 2.99 µs.
Five warps split the work into one vector of eight halves per thread,
then combine five partial sums in a fixed order in shared memory. That
took 1.97 µs. Eight Triton warps took 1.91 µs. At 1125 rows two five-warp
rows per block took 3.99 µs versus 4.07 µs for eight Triton warps.

Smoothed SwiGLU packing reads two projection halves and channel scales.
Triton uses 16 groups per program and one warp, taking 6.48 / 11.95 µs at
1125 / 2250 rows. CuTe uses four lanes per group and approximate reciprocals,
taking 5.49 / 10.10 µs. Both use the same E8M0 carry rule and initialize
the padding scale for the last 32 channels.

## Repeatability

The shipped kernels use a fixed reduction order. For reproducible kernel
selection on a given device, use a pinned profile with
`IRODORI_AUTOTUNE=off`. Results can still differ across implementations,
software versions and GPUs.

A shared-memory atomic RMSNorm probe used the first warp to initialize
the sum and four atomic additions per row. At 1125 rows and 320 threads,
it took 3.80 µs versus 3.86 µs with a fixed order. Up to 93 FP16 output
elements changed between identical invocations in 24 repeats. At 375 rows
the fastest atomic configuration took 2.08 µs versus 1.95 µs for Triton.
The probe stays outside the inference dispatch.
