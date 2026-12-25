# H200 generation latency: FP16 and BF16

**Before** is `fp16-batch-opt` at `d367695`. **After** is the same revision with
the Hopper kernels and [H200 profile](../irodori_tts/kernels/tuning/profiles/h200.json).
All times are **milliseconds for the whole batch**. Duration is per clip.

## End-to-end generation

Time through the last decoded clip (`total_to_decode`), including conditioning,
RF sampling and decoding. Reduction = 100 × (1 − after / before).

| Batch | Clip (s) | FP16 before | FP16 after | Reduction | BF16 before | BF16 after | Reduction |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 5 | 64.34 | 31.04 | +51.8% | 64.26 | 31.21 | +51.4% |
| 1 | 10 | 100.98 | 38.60 | +61.8% | 100.85 | 38.52 | +61.8% |
| 1 | 15 | 136.77 | 48.54 | +64.5% | 136.43 | 47.89 | +64.9% |
| 1 | 30 | 257.43 | 84.80 | +67.1% | 254.21 | 81.48 | +67.9% |
| 1 | 60 | 206.01 | 174.27 | +15.4% | 196.84 | 164.58 | +16.4% |
| 8 | 5 | 350.07 | 116.45 | +66.7% | 347.21 | 113.85 | +67.2% |
| 8 | 10 | 672.49 | 205.98 | +69.4% | 665.77 | 202.26 | +69.6% |
| 8 | 15 | 969.52 | 303.23 | +68.7% | 963.19 | 290.38 | +69.9% |
| 8 | 30 | 1937.21 | 611.17 | +68.5% | 1912.26 | 590.68 | +69.1% |
| 8 | 60 | 1517.12 | 1299.31 | +14.4% | 1464.20 | 1258.16 | +14.1% |

## RF sampling and decode

Each pair is **before → after**. RF runs once per batch. DACVAE decoded one clip at a time, so batch 8
reports the sum of eight `decode_latent` calls within each trial.
Stage medians exclude other work and need not add up to the end-to-end median.

| Batch | Clip (s) | FP16 RF | FP16 decode | BF16 RF | BF16 decode |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 5 | 32.88 → 27.23 | 31.12 → 3.46 | 32.84 → 27.38 | 31.09 → 3.49 |
| 1 | 10 | 39.98 → 33.72 | 60.69 → 4.53 | 39.81 → 33.67 | 60.76 → 4.49 |
| 1 | 15 | 48.77 → 42.93 | 87.85 → 5.26 | 48.28 → 42.33 | 87.79 → 5.21 |
| 1 | 30 | 79.45 → 74.62 | 177.26 → 9.68 | 77.53 → 71.65 | 175.76 → 9.34 |
| 1 | 60 | 162.76 → 154.34 | 42.64 → 19.22 | 155.15 → 146.96 | 41.25 → 17.13 |
| 8 | 5 | 97.22 → 87.30 | 250.93 → 26.91 | 95.69 → 85.40 | 249.50 → 26.80 |
| 8 | 10 | 180.27 → 167.02 | 489.46 → 36.89 | 174.53 → 163.03 | 488.03 → 37.13 |
| 8 | 15 | 261.61 → 253.56 | 705.00 → 44.24 | 253.96 → 244.05 | 703.44 → 43.23 |
| 8 | 30 | 533.69 → 522.65 | 1400.53 → 87.77 | 510.42 → 507.25 | 1399.10 → 83.13 |
| 8 | 60 | 1169.30 → 1137.60 | 344.31 → 158.93 | 1127.22 → 1100.62 | 337.43 → 154.11 |

On the baseline, decoding 30-second clips took longer than decoding 60-second
clips in both precisions and batch sizes. RF time increased with duration.
The end-to-end drop at 60 seconds reflects that decoder behavior.

## Measurement setup

- One NVIDIA H200 (132 SMs), PyTorch `2.15.0a0+fd23299d96.nv26.11`, CUDA 13.5.
  Both revisions used `IRODORI_AUTOTUNE=off` with bundled profiles enabled. The baseline
  shipped no H200 profile, so this measures the combined effect of the kernels
  and profile, not a comparison against a separately autotuned baseline.
- `Aratako/Irodori-TTS-v5-Small` (`041d283`) and `Aratako/Semantic-DACVAE-Japanese-32dim`
  (`2ad9673`), with the model and decoder in the same precision. No watermark or WAV I/O.
- `InferenceRuntime.synthesize_batch`, 40 RF steps, CUDA graphs, fixed duration,
  no tail trimming. Each request used the [profiling script](../profile_inference.py)'s
  `TEXT` (plus `MORE` for 30 and 60 seconds), style `明るく元気に話す`, and seed 42 plus
  the zero-based request index.
- Three warmups per shape, then the median of five calls. Loading, compilation and
  graph capture are excluded. Each measured clip was checked for the requested
  sample count, finite values and nonzero variance.
