# CPU inference and local numerical tools

Gorgon Halo, 14 December 2026. Source `371d30e`, compared with
`6014dde`. These are research builds. The change is in Q8_K activation
conversion used by K-quant weights. It does not accelerate Q8_0 weights.

See the [1.2.0 attention measurements](attention-tiles.md) for updated long-context rates and projection boundary checks.

## Choosing a runtime

| Workload | Practical choice from these tests |
|---|---|
| Existing numerical Fortran application, local arrays, fixed menu of read-only tools | Embed fortransformer. Test the tool selection and the numerical result independently. If the caller already knows the operation, call the routine directly. |
| Single CPU stream, supported small Q4_K_M model, little new context | Try the native host build. Sustained decode was close to CPU llama.cpp on MCP Dispatch. Measure the actual prompts. |
| Large fresh prompts or maximum Radeon throughput | Start with llama.cpp. Its CPU prompt processing won at 64 tokens on both models. Its HIP path also leads the [earlier Radeon trials](gorgon-halo.md#matched-fortran-and-llamacpp-runs). |
| Qwen4-35B-A3B or managed local service | Use a runtime with the required model and API. [Native Qwen4](https://github.com/pueo-labs/fortransformer/issues/89) is open. See the [matched llama.cpp and Ollama trial](runtime-trial.md) for measured CPU service performance and wrong calls on MCP Dispatch. |

## Routing over a resident array

[route_numerics.f90](../example/route_numerics.f90) embeds a Qwen3
ChatML model beside 1,048,576 binary64 samples. Run with the same host
flags as below, substituting `route_numerics` for `measure_prompt` and
passing just the MCP Dispatch GGUF path.

The system message describes the tools. The model sees the request
and selects one token from its full vocabulary. Only A, B and C
dispatch a procedure. D explicitly declines. Every other token also
leaves the array alone and counts as a miss. There is no generated code,
shell command, numerical argument parser or additional decode step.
Eight MiB of samples stay in the process. A full-vocabulary projection
is still performed. Each prompt starts at position zero or after the
longest shared token prefix with the preceding prompt in this session.
The final input token is always evaluated.

The periodic signal (-3, 1, 1, 1) has mean 0, RMS sqrt(3) and absolute
peak 3. Its sum of squared values is an exactly representable integer.
The example checks the corresponding result on every tool call.
For general arrays with wider dynamic range, use a scaled norm.
A successful arithmetic check only certifies the chosen operation.

With 12 threads pinned to CPUs 4-15, five invocations after a discarded
warmup gave the following totals over all 12 requests. Each invocation
runs fresh first, then shared, so warm caches may favor the latter.
The clock surrounds prefill only, excluding tokenization, model load,
tool execution and output. Both passes include the first prompt.
All 1,823,232 logits matched bit for bit between passes on each run.

| Method | Forwarded tokens | Total prefill seconds |
|---|---:|---:|
| Fresh prompts | 1,470 | 7.808 ± 0.073 |
| Shared prefix | 304 | 1.703 ± 0.038 |

The 4.59x ratio compares two modes of the same Fortran program.
Other engines also reuse prefixes.

The model got the first eight scripted cases right. Four extra requests
tested whether it would decline similar but unavailable operations.
It rejected mean absolute error, squared RMS and an unspecified threshold
test. It called absolute peak for peak-to-peak voltage. The correct
peak-to-peak value would have been 4, and that tool was unavailable.
That gives 11/12 decisions, including 5/6 correct declines. The cases
are small and close to the instructions. They demonstrate the failure
mode and give no estimate of deployment accuracy. In a real application,
require independent checks on quantity, units, shape and permissions
before any consequential action.

## Matched CPU measurements

Rates are mean ± sample standard deviation in tokens/s over five
measured runs after warmup. Columns separate prompt processing (pp)
from autoregressive decoding (tg). Each 16-step run selects 17 IDs,
including the first from the prompt. One resident model server shared
the machine. A separate compute job was active during the 8B trials.
Timing includes scheduling noise. Small differences are inconclusive.

| Model | Prompt / steps | Threads | Fortran pp | llama.cpp pp | Fortran tg | llama.cpp tg |
|---|---:|---:|---:|---:|---:|---:|
| MCP Dispatch 1.7B | 4 / 16 | 16 | 207.27 ± 0.71 | 136.74 ± 57.28 | 84.84 ± 0.08 | 73.07 ± 4.45 |
| MCP Dispatch 1.7B | 64 / 16 | 8 | 143.37 ± 2.27 | 590.32 ± 28.25 | 44.41 ± 2.26 | 46.11 ± 1.51 |
| MCP Dispatch 1.7B | 64 / 16 | 12 | 206.16 ± 1.22 | 717.19 ± 59.36 | 60.12 ± 6.17 | 67.61 ± 6.53 |
| MCP Dispatch 1.7B | 64 / 16 | 16 | 263.26 ± 0.72 | 763.50 ± 139.60 | 79.74 ± 0.22 | 76.33 ± 1.06 |
| MCP Dispatch 1.7B | 64 / 128 | 16 | 265.25 ± 0.71 | 758.85 ± 134.85 | 75.94 ± 0.17 | 77.41 ± 0.22 |
| Gyde 8B | 4 / 16 | 16 | 26.85 ± 0.63 | 46.09 ± 16.47 | 15.16 ± 0.11 | 16.33 ± 3.51 |
| Gyde 8B | 64 / 16 | 16 | 30.80 ± 1.28 | 183.62 ± 48.75 | 13.42 ± 1.12 | 16.90 ± 4.13 |
| Gyde 8B | 64 / 16 | 12 | 40.50 ± 0.07 | 138.28 ± 21.34 | 16.83 ± 0.10 | 18.33 ± 2.39 |

The additional 12-thread Gyde trial pinned both programs to CPUs 4-15
to reduce interference. The original native build there gave 12.96 ±
0.07 pp and 8.69 ± 0.29 tg. Host load changed between trials. Avoid
inferring an optimal thread count from these two rows.

The small-model lead on a short run did not persist at 128 steps.
The 64-token prompt produced a repetitive continuation. Its timing is
useful for repeatability, but says little about reasoning quality.
For the long prompt, re-encoding the external completion after the
prompt gave identical IDs for all 129 positions on MCP and 17 on Gyde.
On the four-token prompt, generated IDs first diverged at position 6
on MCP (264 versus 279) and 10 on Gyde (10245 versus 572).
Re-encoding is a text-level check and can change token boundaries.

### Isolating the optimization

| Model, 64 / 16, 16 threads | Host build | pp | tg |
|---|---|---:|---:|
| MCP | Original | 31.40 ± 0.07 | 23.89 ± 0.12 |
| MCP | Original plus native CPU target | 40.90 ± 0.03 | 29.61 ± 0.04 |
| MCP | Revised plus native CPU target | 263.26 ± 0.72 | 79.74 ± 0.22 |
| Gyde | Original plus native CPU target | 11.56 ± 0.18 | 7.90 ± 0.74 |
| Gyde | Revised plus native CPU target | 30.80 ± 1.28 | 13.42 ± 1.12 |

A scratch build timed the original forward pass with `system_clock`.
The two normalization and activation conversion stages alone took about
7 ms of a 33 ms MCP decode step. The original amdflang build emitted
IEEE exception helper calls around scalar rounding. The new block
routine uses [binary32 spacing](math/02-quantization.md) to obtain
nearest-even integers and accumulates group sums in the same pass.
It is standard Fortran and shares one scale guard across both paths.
The table measures the whole change. It cannot attribute the entire
speedup to a single instruction.

### Numerical checks

The original CPU build supplied the final prompt logits for a zero
absolute tolerance check. In a separate untimed run, write
`ws%logits, generated(i)` immediately after each argmax in
[measure_prompt](../example/measure_prompt.f90) to an unformatted
stream. Compare the three builds byte for byte. Each stream contains
17 rows of 151,936 little-endian F32 values and one little-endian
int32 ID per row. All **10,331,648 logits** and 68 IDs matched across
Fortran builds on these four inputs. This is a regression comparison.
The external engine has different numerics.

| Stream | SHA-256 |
|---|---|
| MCP 4 | `a44c8ace9553812931d5aba9856de4d99aa9b79128ba5468161cb7c24ad9febd` |
| MCP 64 | `b86a63b3c9236fbd006f0e935b99ae7863f8497409ea666364a6de3c85a9ec00` |
| Gyde 4 | `0cab86e9d34ba6fb363d45dcecbe2c18390ccdfff26d7b27ffc4a7eeda85cb38` |
| Gyde 64 | `7605bbea66aebe5740f51ae9fa889401ab2e46637cdc2a5c41adfcd01342041e` |

### Reproduction

Use the [machine and GGUF hashes](gorgon-halo.md#model-identities)
for MCP Dispatch and Gyde Q4_K_M. Ryzen AI Max+ PRO 495, Ubuntu
26.04.1, ROCm 10.2 amdflang 24.0.0git, fpm 0.14.0. Pin both programs
to logical CPUs 0-15 with `taskset`, set `OMP_DYNAMIC=false` and
`OMP_NUM_THREADS` to the thread count. Use separate build directories
for each revision and flag set. Drop `-march=native` only for the
original generic control. Native executables are machine-specific.

```sh
flags="-O3 -march=native -fsafe-trampoline -ffp-contract=off"
flags="$flags -fopenmp -fdo-concurrent-to-openmp=host"
fpm run --example measure_prompt --compiler amdflang --flag "$flags" \
  --link-flag "-fopenmp" -- "$model" 0 < fixture.txt
```

Use raw text `Once upon a time` or four copies of the following
sentence joined by single spaces, with no trailing whitespace.

> The laboratory recorded the temperature every hour and checked each measurement against a calibrated reference.

Get IDs with `llama-tokenize -m "$model" -p "$prompt" --ids`.
For the [fixture format](gorgon-halo.md#reproducing-the-comparison),
use the original build to print the input count and vocabulary size,
IDs and last-prompt logits (`(*(1x,es17.9))`) immediately after
prefill. The original baseline can read placeholder zero logits
(`151936*0`) in a scratch copy that stops after printing this fixture.
For the sustained trial, change only `steps=16` to `steps=128` in
the timing driver and use `-n 129 --ignore-eos` below.

Build [llama.cpp](https://github.com/ggml-org/llama.cpp/tree/6606b17dd38199a6320ea788536ab14007ebe60c)
CPU-only, Release, `GGML_NATIVE=ON`, `GGML_BLAS=OFF`. Run six separate
invocations, discard the first, and use the prompt eval and eval rates.
The Fortran driver runs its own warmup and five repetitions in one
process between external invocations three and four. It includes
finiteness and argmax work in decode. The external counters exclude
sampling. Neither is an end-to-end service latency.

```sh
llama-completion -m "$model" -p "$prompt" -n 17 --ctx-size 256 \
  -t "$OMP_NUM_THREADS" -b 256 --seed 42 --temp 0 -fa off \
  -ctk f32 -ctv f32 -no-cnv --no-display-prompt --verbose-prompt --perf -ngl 0
```

## Q6_K prompt projections

Wave 34 compares `6240ac2` with `76ec83a` on the same Gorgon Halo host
and MCP Dispatch GGUF as above. Use the same native flags and 16 cores.
For this run change the timing driver's context from 256 to 1024 on both
sides. Use the story prompt, then 1, 4 and 32 copies of the laboratory
sentence. Each row gives mean ± sample standard deviation in tokens/s
from five passes after warmup. The revised run preceded the control.

| Prompt tokens | Original pp | Revised pp | Original tg16 | Revised tg16 |
|---:|---:|---:|---:|---:|
| 4 | 208.26 ± 0.67 | 216.77 ± 0.32 | 86.01 ± 0.04 | 86.05 ± 0.18 |
| 16 | 280.41 ± 0.67 | 302.32 ± 1.02 | 84.26 ± 0.02 | 84.04 ± 0.05 |
| 64 | 265.72 ± 0.24 | 288.07 ± 0.53 | 78.91 ± 0.04 | 79.45 ± 0.07 |
| 512 | 126.36 ± 0.84 | 132.15 ± 0.28 | 34.61 ± 0.09 | 34.80 ± 0.06 |

All 10,331,648 logit values and 68 IDs matched the old build bit for bit
using the untimed stream comparison above. With the 64-token prompt and
128 decode steps the old and new rates were 75.63 and 75.65, with all
129 IDs equal. Single-token decode uses a different kernel.

Each batched Q6_K projection now folds the signed group scale into
256 signed 16-bit coefficients once per output row and superblock.
The largest absolute coefficient is 128 x 32 = 4096. Even 256 products
with activation magnitude 128 total at most 134,217,728 in magnitude,
within int32. The integer regrouping leaves the block-to-float conversion
and subsequent floating-point accumulation order unchanged. This uses
512 bytes of coefficients per concurrent row in place of 256 bytes of
integer sums. Mandatory AMD offload passed the projection tests. GPU
throughput still needs independent measurement.

The same idea on Q4_K reduced 64-token prefill from 263.78 to 235.21
tokens/s in a separate trial on this host. [Q4_K projections](#q4_k-projections)
revisits it with different results elsewhere. Run
`fpm run --profile reference --example measure_projection` for a
model-free comparison using 2048 by 6144 and 6144 by 2048 inputs and
outputs. The Wave 34 version excluded packing, discarded one warmup and checked the first
and last output columns against separate matrix-vector products.
With Windows gfortran, the median Q6_K time at 64 columns went from
132.08 ms to 38.19 ms in a five-pass run. This isolated measurement
does not predict the whole model's speedup.

## Q4_K projections

A Q4_K weight is a six-bit scale times a four-bit code, at most 945. The
prompt kernel used to unpack the codes again for every token. It now decodes
each block of 256 weights once into 16-bit coefficients and runs one integer
dot product for each token. Single-token decode keeps the codes in a 64-entry
16-bit tile and applies the scale after each group. The integer sums are exact,
so every output bit is unchanged.

These are kernel timings for a 2048 by 2048 matrix on hosted Linux runners.
Each entry is the old median divided by the new one. Both builds alternated
twice in the same job, and the two rounds agreed within about 2%.

| Kernel and prompt width | gfortran 16, 1 thread | gfortran, native | Flang 23, 4 threads | Flang, native, 4 threads | nvfortran 26.11, CPU |
|---|---:|---:|---:|---:|---:|
| Decode, one matrix | 1.3x | 1.2x | 1.9x | 1.3x | 0.98x |
| Decode, fused gate and up | 1.4x | 1.4x | 1.9x | 1.2x | 0.97x |
| Prompt, 4 tokens | 2.6x | 2.2x | 0.98x | 1.2x | 1.5x |
| Prompt, 16 tokens | 2.8x | 2.4x | 0.97x | 1.3x | 1.3x |
| Prompt, 64 tokens | 2.8x | 2.4x | 0.97x | 1.4x | 1.2x |

Builds without native flags use `-O3 -ffp-contract=off`. On one thread, that
Flang build lost 7% at 64 tokens, so use native flags with Flang. The gfortran
job ran on an EPYC 7763 and the Flang job on a Xeon 6975P-C. nvfortran used
`-stdpar=multicore` in one round. Compare within a column only. A whole model
gains less, because attention, normalization and other weight types also take
time.

### Whole models before and after 1.4.0

These runs compare commit `0fcb089`, just after 1.3.0, with this version. They
include the expert grouping below and the
[grouped decode attention](attention-tiles.md#one-token-decode-with-grouped-queries).
Each cell is a rate in tokens/s before and after. Each build ran twice in
alternation, and the table shows its first round.

| Model, cache and prompt | Build | Prompt | Decode |
|---|---|---:|---:|
| Qwen3-0.6B Q4_K_M, F16, 64 tokens | gfortran, 1 thread | 15.1 to 32.6 | 4.9 to 5.9 |
| Qwen3-0.6B Q4_K_M, F16, 512 tokens | gfortran, 1 thread | 9.8 to 15.2 | 3.2 to 4.1 |
| Qwen3-0.6B Q4_K_M, F32, 512 tokens | gfortran, 1 thread | 13.6 to 26.5 | 4.5 to 5.2 |
| Qwen3-0.6B Q4_K_M, F16, 64 tokens | Flang native, 4 threads | 58.5 to 74.5 | 17.3 to 18.8 |
| Qwen3-0.6B Q4_K_M, F16, 512 tokens | Flang native, 4 threads | 37.2 to 42.9 | 11.7 to 14.8 |
| Qwen3-0.6B Q4_K_M, F32, 512 tokens | Flang native, 4 threads | 48.9 to 57.8 | 12.1 to 12.3 |
| OLMoE-1B-7B Q4_K_M, F16, 64 tokens | Flang native, 4 threads | 14.1 to 31.7 | 9.9 to 9.7 |
| OLMoE-1B-7B Q4_K_M, F16, 256 tokens | Flang native, 4 threads | 13.6 to 29.3 | 9.0 to 9.0 |

For each case, a digest over every logit of the prompt end and all decode steps
was equal in both versions. The Qwen3 digests were also equal between gfortran
and Flang. OLMoE decode did not change beyond noise.

The gfortran job ran on an EPYC 9V74 without native flags, and the Flang job on
a Xeon 6973P-C with them. Both were shared hosted runners with four virtual
CPUs, so use the ratios and not the absolute rates. Files matched the
[pinned hashes](parity.md). Repeat a row with
`measure_model MODEL 512 64 f16 5` from [this example](../example/measure_model.f90).

**Open question.** The Wave 34 trial on Gorgon Halo found a similar Q4_K change
11% slower for a whole model with `amdflang`. That host has not been retested.
If you run there, compare 1.3.0 with this version before upgrading for speed.

The same idea was tried on Q8_0 and Q6_K. Q8_0 ranged from 0.86x to 1.56x and
Q6_K already reuses its coefficients, so neither changed.

An early version converted with `int(..., int16)` and shifted 16-bit values.
nvfortran 26.11 turns both into calls to its host runtime. They cannot run on a
GPU and made its CPU build up to 15x slower. The Q6_K kernel in releases 1.1.0 through 1.3.0 had the same
conversion and did not compile for NVIDIA GPUs with that compiler. Bytes now
widen by assignment and fields move by exact division. A test rejects the
conversion inside offloaded loops, and a hosted job compiles the engine for an
NVIDIA target when source files change. No GPU run was made for this version.

### Wider activations in 1.6.0

The Q4_K and Q6_K prompt kernels now hold activations as 16-bit integers and
handle several tokens for each unpacked block. Decode sums whole blocks the
same way. The integer sums are still exact, so every logit keeps its bits.

This compares the version before the change with the one after it on
Qwen2.5-1.5B-Instruct Q4_K_M, with a 140-token prompt and 16 generated tokens.
The builds alternated for three rounds in one job on a hosted EPYC 9V74 with
four virtual CPUs. Rates are in tokens/s.

| Build | Prompt | Decode |
|---|---:|---:|
| gfortran, any x86_64, 1 thread | 13.7 to 14.0 | 2.9 to 3.1 |
| gfortran, `-march=x86-64-v3`, 1 thread | 18.3 to 17.1 | 4.3 to 4.4 |
| Flang 23, `-march=x86-64-v3`, 4 threads | 19.4 to 27.8 | 5.4 to 12.0 |

Prompts with gfortran and AVX2 flags became 7% slower. Use Flang on such a
machine if you can. gfortran's own automatic threading was also tried. It made
prompts slower than one thread, so no download uses it.

### Whole registers

LLVM turns a loop of 16-bit products into 256-bit code only if it is told to
use the widest register for the narrowest type. The option is
`-mllvm -vectorizer-maximize-bandwidth`. With it, one plain running sum is the
fastest loop on x86_64. Without it, and on Apple M1, four sums at a time are
faster. The kernels read the compiler options, through the standard
`compiler_options()`, and choose one when they are compiled. The threaded x86_64
downloads use the option since 1.7.0. Four output rows also share each
pass over the activations.

These runs compare the version before the change with the one after it on
Qwen2.5-1.5B-Instruct Q4_K_M, with a prompt of about 140 tokens and 12 generated
tokens. The builds ran in turn three times in one job on hosted runners with four
virtual CPUs. The table shows medians in tokens/s, and the last column is the
new code built with `-march=znver4`, which the downloads do not use.

| Runner | Prompt | Decode | Prompt and decode with AVX-512 |
|---|---:|---:|---:|
| Xeon Platinum 8573C | 19.1 to 41.6 | 9.2 to 10.8 | 53.1 and 11.1 |
| Xeon Platinum 8573C, second job | 19.2 to 39.6 | 9.1 to 10.4 | 51.4 and 10.5 |
| EPYC 9V74 | 28.0 to 46.7 | 12.2 to 15.5 | 57.7 and 14.4 |

Every build checks its batched kernels bit for bit against single tokens. On
hosted Apple M1 runners the Q4_K kernel for 64 tokens became 0 to 5% faster, and
batches of one to four tokens became 16 to 24% slower. Generation without a batch
does not use these kernels, and whole-model rates moved both ways between jobs,
so no gain is claimed there. With
gfortran on one thread, Q4_K prompt kernels were 1.4 to 1.8 times as fast from
15 tokens up, and Q6_K did not change.

### Packed activation panels, register blocking and fused Gate+Up

Inspecting `gfortran 16.2.0` output on the previous 4-row `tile_dots` loop showed
two bottlenecks in batched FFN projections:

1. **Register spills in `tile_dots`:** unrolling 256 `int16` multiply-adds over
   four tokens at once exceeded 16 vector registers on x86_64, spilling 9 of 16
   coefficient vectors to stack memory and reloading them per 4-token step.
2. **4 KiB L1D cache-set aliasing:** column-major `act_q(n_in, nb)` has column
   strides of 4,096 B (`n_in = 2048`), 8,192 B (`n_in = 4096`), and 12,288 B
   (`n_in = 6144`), exact multiples of the 4 KiB L1D way size.

The K-quant (`Q4_K`, `Q5_K`, `Q6_K`, `Q3_K`, `IQ4_XS`) and `Q8_0` prompt kernels
now pack each active token group (up to 32 tokens, bounded to at most 384 KiB in
`ft_prefill_bytes`) into contiguous superblock panels `act_p(block_len, group, n_sb)`
with 512-byte column stride (`64` bytes for `Q8_0`), and run a `4x2` register-blocked
`tile_dots_4` inner loop (6 vector loads per 8 `int16` multiply-adds, zero stack
spills in 16 vector registers; `4x1` under `ONE_SUM` for wide-bandwidth LLVM
vectorizers). In addition, `ft_matmul_gate_up_{q4_k,q5_k,q6_k,q8_0}_dc` pack
activation panels once per token group and dispatch both FFN Gate and Up row
blocks in a single `do concurrent` pass for both dense prefill and sparse MoE
expert batches. Integer sums stay exact and block accumulation order is unchanged,
so all outputs remain bit-identical (`T0`) to single-token `opt`/`par`.

Paired alternating A-B measurements (`main` at `9d36e00` vs this change, 2 rounds x
5 repetitions, single-thread `gfortran 16.2.0` on a shared Windows Ryzen 9 5950X;
SSE2 = `--profile release`, AVX2 = `--profile release --flag "-march=x86-64-v3"`):

| Workload (bit-identical digests) | Width | SSE2 before | SSE2 after | SSE2 ratio | AVX2 before | AVX2 after | AVX2 ratio |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Q4_K` `2048 -> 6144` (`measure_projection`) | 16 | 12.28 ms | 8.57 ms | 1.43x | 7.88 ms | 4.57 ms | 1.72x |
| `Q4_K` `2048 -> 6144` (`measure_projection`) | 31 | 21.09 ms | 17.43 ms | 1.21x | 14.58 ms | 6.67 ms | 2.19x |
| `Q4_K` `2048 -> 6144` (`measure_projection`) | 64 | 35.59 ms | 23.47 ms | 1.52x | 31.50 ms | 15.65 ms | 2.01x |
| `Q6_K` `6144 -> 2048` (`measure_projection`) | 16 | 12.28 ms | 10.38 ms | 1.18x | 6.37 ms | 4.85 ms | 1.31x |
| `Q6_K` `6144 -> 2048` (`measure_projection`) | 31 | 24.19 ms | 17.30 ms | 1.40x | 14.58 ms | 9.45 ms | 1.54x |
| `Q6_K` `6144 -> 2048` (`measure_projection`) | 64 | 50.01 ms | 34.45 ms | 1.45x | 28.09 ms | 18.65 ms | 1.51x |
| `Q8_0` `2048 -> 6144` | 16 | 20.32 ms | 14.00 ms | 1.45x | 19.10 ms | 10.98 ms | 1.74x |
| `Q8_0` `2048 -> 6144` | 64 | 83.11 ms | 53.48 ms | 1.55x | 77.40 ms | 41.72 ms | 1.85x |
| `Q4_K` Gate+Up `2048 -> 6144 x2` (fused) | 64 | 71.18 ms | 71.99 ms | 0.99x | 62.99 ms | 29.04 ms | 2.17x |
| Synthetic 4L dense `Q4_K_M` (`1024 / 3072`) | `pp64` | 179.81 ms | 131.59 ms | 1.37x | 129.97 ms | 81.28 ms | 1.60x |
| Synthetic 4L dense `Q4_K_M` (`1024 / 3072`) | `pp256` | 853.80 ms | 750.33 ms | 1.14x | 607.93 ms | 428.21 ms | 1.42x |
| Synthetic 4L dense `Q8_0` (`1024 / 3072`) | `pp64` | 330.57 ms | 246.29 ms | 1.34x | 280.33 ms | 187.90 ms | 1.49x |
| Synthetic 4L dense `Q8_0` (`1024 / 3072`) | `pp256` | 1376.91 ms | 1050.53 ms | 1.31x | 1255.96 ms | 827.60 ms | 1.52x |
| `measure_moe` `Q4_K` repeated (32e top-4) | 64 | 33.90 ms | 33.36 ms | 1.02x | 32.37 ms | 21.71 ms | 1.49x |
| `measure_moe` `Q4_K` repeated (32e top-4) | 256 | 195.08 ms | 200.83 ms | 0.97x | 234.50 ms | 147.03 ms | 1.59x |
| `measure_moe` `Q8_0` repeated (32e top-4) | 256 | 284.91 ms | 237.16 ms | 1.20x | 260.78 ms | 212.85 ms | 1.23x |

Stage breakdown from `fpm run --profile release --flag "-march=x86-64-v3" --example measure_projection -- --breakdown`
at `nb = 64` (AVX2, ms):
- `Q4_K` (`2048 -> 6144`): quant `0.22`, panel pack `0.07`, unpack `0.64`, integer dot `12.16`, rescale `2.95` (panel pack is 0.4% of total).
- `Q6_K` (`6144 -> 2048`): quant `0.71`, panel pack `0.21`, unpack `1.32`, integer dot `12.40`, rescale `0.84` (panel pack is 1.4% of total).

**Negative results and scope notes:**
- On single-thread `gfortran`, fused `Q4_K` Gate+Up matches two separate `ft_matmul_q4_k_dc` calls within 2 to 4% (29.04 ms vs 27.92 ms at `nb = 64` AVX2; 11.69 ms vs 11.71 ms at `nb = 16` AVX2) because single-thread `do concurrent` pays no thread barrier cost; its primary structural benefit is halving `pack_k_panel` passes and `do concurrent` launches on multi-thread CPU and GPU targets.
- Branch-fused `F32` Gate+Up (`if (j <= n_ff)` inside `do concurrent (t = 1:nb, j = 1:2*n_ff)`) regressed to `0.69x` to `0.97x` on both SSE2 and AVX2 because the branch broke auto-vectorization; it was rejected and `F32` keeps separate `ft_matmul_f32_dc` calls.
- All timings above are single-thread Windows `gfortran 16.2.0` on a shared host. Multi-thread Gorgon Halo `amdflang` and same-host native `llama.cpp` comparisons for [Issue #95](https://github.com/pueo-labs/fortransformer/issues/95) remain open until measured on that machine.

### 8-bit K-quant dot products for Arm

On Arm64 targets with `FEAT_DotProd`, `sdot v.4s, v.16b, v.16b` accumulates 16
signed 8-bit products per instruction versus 4 widening 16-bit products for
`smlal`. `src/kernels/ft_kernels_par.f90` now provides a second, pure Fortran
2018 `Q4_K` and `Q6_K` kernel path (`ft_matvec_{q4_k,q6_k}_i8_dc`,
`ft_matmul_{q4_k,q6_k}_i8_dc`, `ft_matmul_gate_up_{q4_k,q6_k}_i8_dc`) that keeps
unpacked weight codes and packed activation panels as signed `int8` bytes and
scales each group dot product in `int32`:

- **`Q4_K` (8 groups of 32 terms):** unpacks nibble codes (`0..15`) directly to
  `int8` with pure byte bit/arithmetic ops (zero `int(..., int8)` or `int8`
  shifts inside `do concurrent`), runs `s = s + int(q, int32) * int(a, int32)`
  over each 32-byte group (2 `sdot` instructions per group, 16 per 256-element
  superblock), and accumulates `sc(g) * s` in `int32` (`|aux| <= 30,965,760`).
- **`Q6_K` (16 groups of 16 terms):** unpacks centered 6-bit codes (`-32..31`)
  directly to `int8`, runs the same `int8` inner dot over each 16-byte group
  (1 full 128-bit `sdot` per group, 16 per superblock), and accumulates
  `sc(g) * s` with signed `int8` scales (`-128..127`) in `int32`
  (`|aux| <= 134,217,728`).
- **Bit-exact parity:** integer sums are algebraically identical to the `int16`
  path and single-token `_opt` kernels, so every output keeps exact `T0` bits.
  Packed `int8` activation panels also halve the panel footprint (`<= 192 KiB`
  vs `384 KiB`).

#### Compiler-option selection and assembly inspection

The compile-time parameter `DOT_I8` reads `compiler_options()` (verified by
`ft_kquant_dot_i8_options` in `test/test_kquant_i8_dot.f90`) and selects the
8-bit path automatically when the build targets an Arm64 CPU with `FEAT_DotProd`:

- **Apple Silicon (macOS Arm64):** `-mcpu=apple-m1` (or `apple-m2`..`apple-m4`,
  or targets carrying `arm64-apple` / `aarch64-apple`).
- **Linux Arm64 with dotprod:** `-march=armv8.2-a+dotprod`, `-march=armv8.4-a`
  through `-march=armv8.9-a`, `-march=armv9-a`, or `-mcpu=neoverse-n1` /
  `neoverse-v1` / `neoverse-n2`.
- **Stays on the `int16` path:** x86_64 (SSE2 and AVX2 `-march=x86-64-v3
  -mllvm -vectorizer-maximize-bandwidth`), generic Linux Arm (`-march=armv8-a`,
  which lacks `sdot`), explicit `+nodotprod`, and NVIDIA GPU offload
  (`nvfortran -stdpar=gpu`).

To verify `sdot` lowering and run paired A-B measurements on an Arm64 host:

```sh
# 1. Inspect generated Arm64 assembly for sdot vs generic Armv8-A smlal
flang -O3 -ffp-contract=off -mcpu=apple-m1 -S src/kernels/ft_kernels_par.f90 -o /tmp/par_apple.s
grep -c 'sdot' /tmp/par_apple.s

# Linux Arm64: compare generic armv8-a (no sdot) against armv8.2-a+dotprod
flang -O3 -ffp-contract=off -march=armv8-a -S src/kernels/ft_kernels_par.f90 -o /tmp/par_arm_generic.s
flang -O3 -ffp-contract=off -march=armv8.2-a+dotprod -S src/kernels/ft_kernels_par.f90 -o /tmp/par_arm_dot.s
grep -c 'sdot' /tmp/par_arm_generic.s /tmp/par_arm_dot.s

# 2. Paired kernel A-B timing (int16 vs int8) with T0 bit-exact check in one run
fpm run --compiler flang --flag "-O3 -ffp-contract=off -fopenmp -fdo-concurrent-to-openmp=host -mcpu=apple-m1" \
  --link-flag "-fopenmp" --example measure_projection -- --compare-i8

# 3. Whole-model A-B timing (generic vs dotprod) on the same GGUF
fpm run --compiler flang --flag "-O3 -ffp-contract=off -fopenmp -fdo-concurrent-to-openmp=host -mcpu=apple-m1" \
  --link-flag "-fopenmp" --example measure_model -- model.gguf 140 16 f16 5
```

#### Local x86_64 control measurements and Arm64 status

Paired alternating A-B control (`measure_projection --compare-i8`, median of 5
repetitions after warmup, single-thread `gfortran 16.2.0` on Windows Ryzen 9
5950X; `DOT_I8 = F` on x86_64, `T0 = EXACT` on every workload):

| Workload (`T0 = EXACT`) | Width | SSE2 `int16` | SSE2 `int8` | SSE2 ratio | AVX2 `int16` | AVX2 `int8` | AVX2 ratio |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Q4_K` `2048 -> 6144` matvec | 1 | 2.45 ms | 2.63 ms | 0.93x | 2.25 ms | 2.45 ms | 0.92x |
| `Q4_K` `2048 -> 6144` batched | 4 | 2.59 ms | 3.31 ms | 0.78x | 2.48 ms | 4.05 ms | 0.61x |
| `Q4_K` `2048 -> 6144` batched | 16 | 10.71 ms | 15.07 ms | 0.71x | 5.58 ms | 11.36 ms | 0.49x |
| `Q4_K` `2048 -> 6144` batched | 64 | 25.96 ms | 53.49 ms | 0.49x | 23.03 ms | 50.20 ms | 0.46x |
| `Q4_K` Gate+Up `2048 -> 6144 x2` | 64 | 72.54 ms | 120.21 ms | 0.60x | 50.12 ms | 107.55 ms | 0.47x |
| `Q6_K` `6144 -> 2048` matvec | 1 | 7.35 ms | 9.56 ms | 0.77x | 4.03 ms | 6.03 ms | 0.67x |
| `Q6_K` `6144 -> 2048` batched | 4 | 4.36 ms | 6.23 ms | 0.70x | 3.35 ms | 5.66 ms | 0.59x |
| `Q6_K` `6144 -> 2048` batched | 16 | 10.40 ms | 20.00 ms | 0.52x | 6.06 ms | 14.99 ms | 0.40x |
| `Q6_K` `6144 -> 2048` batched | 64 | 36.68 ms | 76.87 ms | 0.48x | 20.59 ms | 59.37 ms | 0.35x |
| `Q6_K` Gate+Up `6144 -> 2048 x2` | 64 | 75.20 ms | 152.44 ms | 0.49x | 43.65 ms | 122.81 ms | 0.36x |

This x86_64 control confirms that without a hardware signed 8-bit `sdot`
instruction, the `int16` `vpmaddwd` path remains faster on x86_64, validating
compile-time target gating via `DOT_I8`. Hosted macOS Arm64 (Apple M1) kernel
and whole-model A-B timings (subject to the 20% whole-model gate in
[Issue #143](https://github.com/pueo-labs/fortransformer/issues/143)) and Linux
Arm64 `sdot` assembly / separate download qualification remain open until run on
Arm64 hardware.

### Small weight types

Wave 61 added `Q3_K`, `IQ4_XS`, `IQ4_NL` and `Q5_1`. The same model in three files, one core, gfortran 16.2 with
AVX2, a prompt of 70 tokens and 32 new ones, middle of three runs:

| Llama-3.2-1B-Instruct | File | Prompt tokens/s | New tokens/s |
|---|---:|---:|---:|
| Q4_K_M | 808 MB | 24.7 | 5.7 |
| IQ4_XS | 743 MB | 26.7 | 3.8 |
| Q3_K_L | 733 MB | 25.0 | 4.6 |

The smaller files save memory and do not make generation faster on one core, because their codes take more work to
unpack. Prefer Q4_K_M if it fits. IQ4 codes stand for 16 uneven values. A table lookup for each code gave 0.9 new
tokens/s, because compilers cannot turn it into whole registers. A tree of selections, one for each bit, gives the same
values at 3.8.

`Q2_K`, `Q4_1` and the types below four bits whose names start with `IQ` are still refused.

### Threaded downloads

From 1.6.0 each release also has a `-threads` file for every system, built with
Flang. These runs compare it with the 1.5.0 download on hosted runners, with
the same model and prompt. Each program ran twice in alternation, and the table
shows the first round. The second was within 8%.

| Runner | 1.5.0 prompt | Threaded prompt | 1.5.0 decode | Threaded decode |
|---|---:|---:|---:|---:|
| Linux x86_64, 4 virtual CPUs | 12.4 | 20.6 | 2.9 | 9.8 |
| Windows x86_64, 4 virtual CPUs | 12.8 | 27.9 | 2.7 | 12.1 |
| macOS arm64, 3 virtual CPUs | 5.4 | 21.5 | 3.4 | 6.8 |

The gain has three parts: threads, AVX2 on x86_64, and the kernel change above.

llama.cpp remains much faster. On a hosted Xeon 6975P-C with its native build
and four threads, it ran the same model at 226 tokens/s for prompts and 22 for
decode. The threaded Flang build measured 25 and 10 there before this change.

## Grouping prompt work by expert

A mixture-of-experts prompt used to visit experts token by token. The batched
path now routes a whole tile first, then runs each selected expert once over
all of its tokens. Contributions are added in the original rank order, so
logits keep the same bits. `measure_moe` times it on a generated layer with 32
experts, 4 of them used for each token.

| Prompt | Q8_0 before | Q8_0 after | Q4_K before | Q4_K after |
|---|---:|---:|---:|---:|
| 64 varied tokens | 107.4 ms | 65.4 ms | 179 ms | 154 ms |
| 256 varied tokens | 621 ms | 256 ms | 924 ms | 717 ms |

These are single-thread gfortran medians on a shared Ryzen 9 5950X, measured
before the Q4_K change above. The gain depends on how many tokens share an
expert. Single tokens gave mixed results. The
[whole-model table](#whole-models-before-and-after-140) includes threaded OLMoE
runs, where prompts were about 2.2x faster with this and the Q4_K change together.

## Reviewing numerical requests

Run the example with `--extended` after the model path for 36 questions.
Add `--review` to run a second prompt with explicit non-executable
alternatives. The same model handles both passes. Each starts from an
empty logical prefix. A mismatch declines the action. Neither receives
the scoring key. These are offline diagnostics, not a permission system.

| MCP Dispatch, 36 requests | Correct | Wrong calls | Missed calls | Cached prefill time |
|---|---:|---:|---:|---:|
| Original policy | 30 | 5 | 1 | 2.98 s |
| Agreement required | 30 | 1 | 5 | 6.22 s |

One 16-thread run per configuration. The second policy alone scored
29/36. Agreement declined peak-to-peak but still used RMS on a request
to remove the DC component first. It also declined four extra valid
requests. Use the original mode by default. Recheck any change on a
separate set of requests before relying on it. For a complementary
stress test see the [label permutations](https://github.com/pueo-labs/fortransformer/issues/93#issuecomment-7710997847).

The library's `ft_sci_signal_stats(x, average, rms, peak, status)`
computes all three measures together once for an unchanged signal.
A common binary exponent scales the absolute peak below one. A fixed
binary tree reduces sums and sums of squares with leaves of at most
64 elements. The result is bounded by the peak before rescaling.
This avoids squaring huge samples directly. Extreme dynamic range can
still lose tiny terms and cancellation can affect the mean. Empty or
nonfinite inputs return an error.

## What to optimize next

- [SGLang](https://arxiv.org/abs/2312.07104) studies shared prefixes
  across programs. The example needs only the previous token sequence.
  Next measure a small tree of recurring tool schemas with bounded
  storage. Test divergence, tenant separation and rollback before
  growing the cache. Existing ReAct steps already reuse matching IDs.
- [Canary tools](https://arxiv.org/abs/2608.04719) motivate close
  distractors and missing capabilities. [Transferable tool selection](https://arxiv.org/abs/2610.31483)
  motivates testing a specialist with a larger held-out inventory.
  Score wrong actions and correct declines separately. Compare against
  deterministic dispatch whenever the operation is already known.
- [RegLUT](https://arxiv.org/abs/2612.08817) and
  [T-MAC](https://arxiv.org/abs/2407.00088) suggest checking register
  pressure, table traffic and unpack cost. We tested one related idea,
  reusing Q4_K nibbles across 2, 4 and 8 tokens inside the 32-lane
  reduction. This did not implement either paper's lookup kernel.
  The three scratch builds delivered 230.11, 240.20 and 234.51 pp64
  versus 262.27 for the unchanged loop on MCP at 16 threads. All
  passed the prompt gate. Keep the original order. Next compare packed
  activation panels and inspect vectorization and spills. Account for
  packing time and peak memory.
- [Sandwich](https://arxiv.org/abs/2507.18454) studies CPU configuration
  by inference phase. Tune prefill and decode independently and test
  several cores and prompt lengths. [FlashAttention](https://arxiv.org/abs/2205.14135)
  motivates measuring bytes moved for long contexts. A 64-token
  prompt does not establish an attention bottleneck. Profile first.
- [Speculative decoding](https://arxiv.org/abs/2211.17192) can amortize
  costly target calls over multiple accepted tokens. Compare the
  existing verifier against ordinary decode on real tool traces,
  charging draft time and rejected proposals. For a single tool token
  the prompt already provides the logits.

## GPU compiler experiment

LFortran 0.70.0 from conda-forge ran the unchanged
[offload probe](spikes/gpu_offload_spike.f90) on Radeon 8065S.
With `LFORTRAN_LINKER=gcc`, `LFORTRAN_GPU_MEMORY=copy` and
`LFORTRAN_GPU_VERBOSE=1`, compile with
`lfortran --gpu=hip --gpu-arch=gfx1151 --fast`. The two 4096 by 4096
F32 layouts agreed bit for bit. Across the probe, rocprofv3 recorded
349 kernel dispatches and 2,688 copy records. The runtime reported
no access to pageable host memory. See the
[compiler memory model](https://docs.lfortran.org/en/gpu_offloading/).

The full fpm build stopped parsing asynchronous `wait` in
`ft_bytes.f90`. A minimal `wait(u)` also failed to parse.
[Issue 92](https://github.com/pueo-labs/fortransformer/issues/92)
tracks the build and subsequent residency measurements. The probe
alone establishes no full-model speed or compatibility claim.
