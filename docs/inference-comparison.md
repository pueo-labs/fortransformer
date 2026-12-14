# CPU inference and local numerical tools

Gorgon Halo, 14 December 2026. Source `371d30e`, compared with
`6014dde`. These are research builds. The change is in Q8_K activation
conversion used by K-quant weights. It does not accelerate Q8_0 weights.

## Choosing a runtime

| Workload | Practical choice from these tests |
|---|---|
| Existing numerical Fortran application, local arrays, fixed menu of read-only tools | Embed fortransformer. Test the tool selection and the numerical result independently. If the caller already knows the operation, call the routine directly. |
| Single CPU stream, supported small Q4_K_M model, little new context | Try the native host build. Sustained decode was close to CPU llama.cpp on MCP Dispatch. Measure the actual prompts. |
| Large fresh prompts or maximum Radeon throughput | Start with llama.cpp. Its CPU prompt processing won at 64 tokens on both models. Its HIP path also leads the [earlier Radeon trials](gorgon-halo.md#matched-fortran-and-llamacpp-runs). |
| Qwen4-35B-A3B or managed local service | Use a runtime with the required model and API. [Native Qwen4](https://github.com/pueo-labs/fortransformer/issues/89) is open. A [matched Ollama comparison](https://github.com/pueo-labs/fortransformer/issues/93) is pending. |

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
