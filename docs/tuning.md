# Adding a GPU profile

Run from the repository root with exported weights and the GPU to tune.
Choose a new database path for an independent run. Keep other GPU workloads
idle and exercise the lengths, guidance settings and reference inputs you use.

```powershell
$env:IRODORI_AUTOTUNE = "on"
$env:IRODORI_TUNING_CACHE = "../tuning/run.sqlite3"
foreach ($mode in "fp16") {
    python profile_sm120.py --packed-dir ../opt_weights --runs 5 --model-precision $mode --codec-precision $mode
}
python -m irodori_tts.opt_inference.tuning --export ../tuning/profiles/my-gpu.json
```

Choose only modes supported on the target GPU. The exporter selects the
current device and software stack. Pass `--device cuda:1` to select a device.
Each trial warms the kernel and measures five groups of three launches with
CUDA events. The median time selects the winner. Each exported rule contains
named dimensions and the actual launch configuration. The exporter refuses
to overwrite a file.

## Test before shipping

Set `IRODORI_TUNING_DIR` to the directory containing the profile, set
`IRODORI_AUTOTUNE=auto` and change `IRODORI_TUNING_CACHE` to a fresh database
path. Repeat the benchmark in a new process. A database created during this
run indicates that some shapes need measurements. Compare warmed timings,
waveforms at a fixed seed and reference encoding. Check short and long inputs.
Run `python -m unittest tests.test_tuning tests.test_opt_inference`.

Copy the validated JSON file to
[`irodori_tts/opt_inference/profiles/`](../irodori_tts/opt_inference/profiles).
The package includes every JSON profile in this directory. Each directory
can contain one profile per exact combination of GPU name (without the
`NVIDIA ` prefix), compute capability and multiprocessor count. A local profile
takes priority over the bundled profile. Unmatched rules fall through.

## Rule format

The [RTX 5080 profile](../irodori_tts/opt_inference/profiles/rtx5080.json)
shows the schema. Each operation has an ordered list of rules. The first
matching rule with an available choice wins. A missing field matches any
value. A two-element list matches an inclusive integer interval with `null`
for an open end. Only generalize exact measurements into ranges after testing
the boundaries. The [field table](../irodori_tts/opt_inference/profile.py)
defines the shape for each operation. Kernels enumerate legal candidates and
provide a safe first choice for uncovered shapes when timing is disabled.

The FP16 `attention` choice `"cute"` uses four warps and 32 keys per tile on
SM12x. It requires a contiguous combined projection and aligned, padded keys.
A three-integer choice selects the Triton query tile, warps and stages. The
encoder uses Triton. To pin the FP16 DiT
to Triton on RTX 5080, use a local profile with the rule
`{"when":{"encoder":false,"packed":false},"use":[64,4,3]}` for `attention`
and leave `IRODORI_AUTOTUNE` set to `auto` or `off`.

For `qk`, `swiglu` and `mod_norm`, rows count batch times target frames.
Choice `0` selects Triton and `64` or `128` selects the CuTe DSL thread count.
For `mod_norm`, choices `2` and `8` select Triton warps, while `160` and
`320` use five CuTe warps per row with one or two rows per block. The partial
sums are combined in fixed order. Tuning uses a scratch residual so only the
selected launch updates the live residual.

The `snake` rule counts batch times decoder samples and distinguishes inputs
with a fused bias. Choice `0` selects Triton, and positive values select CuTe
threads.

The optional `cublaslt` rules select a Windows FP16 algorithm by exact
cuBLASLt version and shape. The four values specify algorithm, tile, custom
option and stages. These rules require separate library measurements and
are checked with `cublasLtMatmulAlgoCheck` before use. The standard exporter
records the choice of GEMM backend and leaves these library settings alone.
