# Gorgon Halo inference measurements

14 December 2026. AMD Ryzen AI Max+ PRO 495, Radeon 8065S (`gfx1151`),
16 cores, 32 threads and 188 GiB of host memory visible to Linux. Ubuntu
26.04.1 LTS, kernel 7.0.0-44-generic. One shared machine, with a separate
model server resident. Use the numbers as a snapshot, especially on small
fixtures where run-to-run variation is large.

**What works today.** The Fortran engine generated with an 8B Q8_0 GGUF.
Its host build decoded at 12.97 tokens/s, the offload build at 1.22 and
llama.cpp HIP at 22.25. Use the CPU build here for interactive Fortran
inference. Mandatory offload and traces confirm that GPU kernels execute.
The runtime requests substantial copies on every decode step.

The tables below preserve the original measurements. For newer Q4_K_M
CPU results, see the [native CPU comparison](inference-comparison.md).
It measures a revised Q8_K activation kernel against CPU-only llama.cpp.
The HIP and Q8_0 rows below remain separate experiments.

## December model baseline

[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) is from the
[4 December release](https://huggingface.co/blog/qwen4). The inspector read
66 metadata entries and 882 tensors in the 111,092,612,832-byte BF16 GGUF.
Generation returned `UNSUPPORTED` for `qwen4exp`. The [BF16 preflight and row lookup](qwen4.md) check the same file without generation.
[Native text generation](https://github.com/pueo-labs/fortransformer/issues/89)
requires new model operations and validation.

These are **llama.cpp server measurements only**. Rates in tokens/s are
arithmetic means with sample standard deviations. The [20 measured
requests](gorgon-halo-qwen4.csv) include unrounded server times and output
IDs. Every length had five identical continuations and zero cached tokens.

| Prompt tokens | Prompt tokens/s | Generated tokens/s |
|---:|---:|---:|
| 4 | 43.69 ± 0.09 | 21.43 ± 0.02 |
| 64 | 172.25 ± 0.38 | 21.43 ± 0.03 |
| 512 | 583.19 ± 0.50 | 21.39 ± 0.02 |
| 2048 | 716.68 ± 3.27 | 20.92 ± 0.22 |

The existing single-slot server used build `b12977`
([1579b025](https://github.com/ggml-org/llama.cpp/commit/1579b02545274244eb159d204218d8dfab37baf0)),
`-ngl 999 -fa on -ctk f16 -ctv f16 -c 1048576`. Model SHA-256
`6d6bad5e4c8287cef7d90342aa75720cd4eb25ea7c6c3e8a5d906d3cec9ddcbc`.
Use the raw completion endpoint with `temperature=0`, `seed=42`,
`cache_prompt=false`, `ignore_eos=true`, `return_tokens=true`,
`stream=false` and `n_predict=17`. Discard one warm-up per length.
The short prompt is `Once upon a time`. For the others tokenize the following
sentence plus one ASCII space repeated 200 times with `add_special=false`,
then send the first N token IDs.

> The laboratory recorded the temperature every hour and checked each measurement against a calibrated reference.

Server scheduling, model, precision, attention and timing boundaries differ
from the next experiment. Do not compute cross-table speedups.

## Matched Fortran and llama.cpp runs

The first three GGUFs are **November fine-tunes** on older Qwen3 bases.
The Gyde adapter appeared on 2 November and its merged GGUF on 11 December.
[Six routing cases](#a-task-check-on-recent-weights) test it on its intended task.
Qwen3-8B Q8_0 is a separate
scale control. The small stories fixtures isolate regressions. This shared
four-word input measures execution and token agreement, not task accuracy.

Each cell reports **prompt / decode** tokens/s with sample standard
deviation over five measured runs after one warm-up. The last two columns
count agreeing generated IDs **before** the first difference, out of 17.
HIP and R2 refer to the pinned llama.cpp GPU and generic CPU builds.

| Model | Fortran host | Fortran offload | llama.cpp HIP | vs HIP | vs R2 |
|---|---:|---:|---:|---:|---:|
| Gyde vehicle complaint triage 8B Q4_K_M | 9.28 ± 0.01 / 7.68 ± 0.02 | 4.107 ± 0.004 / 1.765 ± 0.002 | 113.52 ± 0.30 / 40.15 ± 0.06 | 1 | 9 |
| Lovecraft 0.6B Q4_K_M | 60.50 ± 0.38 / 50.34 ± 0.17 | 12.24 ± 0.03 / 5.95 ± 0.03 | 446.41 ± 8.67 / 211.83 ± 0.58 | 3 | 3 |
| MCP Dispatch 1.7B Q4_K_M | 31.03 ± 0.11 / 25.33 ± 0.06 | 9.73 ± 0.07 / 4.76 ± 0.02 | 303.64 ± 3.57 / 128.35 ± 0.28 | 17 | 6 |
| Qwen3-8B Q8_0 | 24.26 ± 0.03 / 12.97 ± 0.004 | 3.96 ± 0.03 / 1.218 ± 0.003 | 92.84 ± 0.17 / 22.25 ± 0.36 | 17 | 17 |
| stories15M Q8_0 | 6974 ± 221 / 3408 ± 29 | 324 ± 297 / 88 ± 34 | 6415 ± 256 / 1842 ± 47 | 17 | 17 |
| stories260K F32 | 34352 ± 1391 / 14705 ± 290 | 1707 ± 1253 / 296 ± 271 | 9743 ± 299 / 2970 ± 63 | 17 | 17 |
| Qwen2.5-0.5B Instruct Q4_K_M | 73.92 ± 0.28 / 63.13 ± 0.07 | 23.33 ± 0.24 / 8.60 ± 0.03 | 587.82 ± 3.28 / 283.61 ± 0.80 | 17 | 17 |

The Fortran builds produced the same 17 greedy IDs on all seven rows.
For llama.cpp, re-tokenize the original prompt concatenated with the
raw continuation and check the entire prompt prefix and length before
comparing. These are reconstructed IDs. Avoid prompt-cache options that
split the last prompt token into a separate batch. In a separate
Qwen2.5 run that changed token five.

### Numerical checks

Compare every last-prompt logit to the R2 vector. The device limit for
each model was fixed at twice the measured host maximum absolute error
before looking at the device results. The quantized limits are broad,
calibrated on this one prompt and unsuitable for other prompts or model
quality claims. Both Fortran paths agreed with R2 on top-1. Their measured
errors agreed to the precision shown. KL uses `D_KL(R2 || Fortran)` in nats.

| Model | Vocabulary | Host max error | Device max error | Device limit (rounded) | Device KL |
|---|---:|---:|---:|---:|---:|
| Gyde 8B | 151936 | 0.868522 | 0.868522 | 1.73704 | 0.00215809 |
| Lovecraft | 151936 | 0.672135 | 0.672135 | 1.34427 | 0.00288620 |
| MCP Dispatch | 151936 | 1.392982 | 1.392982 | 2.78596 | 0.0109375 |
| Qwen3-8B | 151936 | 0.248660 | 0.248660 | 0.49732 | 0.000243229 |
| stories15M | 32000 | 0 | 0 | 0 | 0 |
| stories260K | 512 | 4.76837e-6 | 4.76837e-6 | 9.53674e-6 | 9.47090e-15 |
| Qwen2.5 | 151936 | 0.521137 | 0.521137 | 1.04227 | 0.00190899 |

- Gyde 8B diverged from HIP at ID 2 (1052 versus 304). There is no
  HIP logit dump for that position. Against R2 it first differed at ID 10
  (10245 versus 572). A fresh prefill of `Once upon a time, there was a young man named Alex who`
  reproduced the two choices. R2's margin was 0.18067 and the Fortran
  maximum error was 0.61904. This batched replay meets the tie rule.
- Lovecraft diverged at generated ID 4, Fortran 2525 versus 1012 on both
  external paths. Replaying the shared prefix `Once upon a time the man had`
  as a single batch gave R2 top two 1012 and 2525, margin 0.12639 and
  Fortran max error 0.52360. The replay is inside the
  [tie rule](parity.md). The original sequences still disagree.
- MCP Dispatch diverged from R2 at ID 7, Fortran and HIP 89156 versus
  13638. A fresh prefill of `Once upon a time, in the heart of the`
  selected 13638 on both R2 and Fortran. Changing the batch changed the
  result. The streamed divergence remains unclassified. Replaying a
  prefix cannot certify a tie in the original decode.

### A task check on recent weights

[Gyde's 11 December 8B GGUF](https://huggingface.co/Gydeai/vehicle-complaint-triage-us-nhtsa-GGUF/tree/52e4f27be93081d5d9b1eab964895193d1e1af60)
merges a November complaint classifier into Qwen3-8B. We used six
synthetic complaints and manually chosen expected labels. No customer
records were used. The [inputs and replies](gorgon-halo-routing.json)
preserve formatting, including Markdown fences when returned.

Both Fortran paths and llama.cpp HIP returned byte-identical JSON on
each case. The rendered prompt token IDs agreed, the model emitted one
object with just the `component` key, and each value matched the expected
label. The earlier story prompt shows how choosing a different next token
can matter in open-ended generation even when a narrow task is stable.

| Case | 8B input tokens | Expected and all three 8B replies | Qwen4 with label list |
|---|---:|---|---|
| I turn the steering wheel and hear a loud clunk inside the steering column. | 61 | STEERING | STEERING |
| The passenger side window will not go up. I can hear the window motor when I press the switch. | 66 | VISIBILITY | ELECTRICAL SYSTEM |
| Both low beam headlights blink for a minute every time I turn them on at night. | 62 | EXTERIOR LIGHTING | EXTERIOR LIGHTING |
| The seat belt buckle on the rear bench no longer latches. | 58 | SEAT BELTS | SEAT BELTS |
| Two of the alloy wheel rims developed cracks in the spokes. | 57 | WHEELS | WHEELS |
| My driver seat back slips into the reclined position every few days. | 59 | SEATS | SEATS |

**Protocol.** Use the system and user messages on the
[model card](https://huggingface.co/Gydeai/vehicle-complaint-triage-us-nhtsa-GGUF#use)
with each synthetic text. Fortran used `run --par --chat chatml --no-think
--system "$system" --temp 0 --seed 42 --ctx 256 --max-tokens 20 --json`.
For HIP, render ChatML with an empty thinking block before the answer
and use the completion command below with `-n 20`. Check the token list
using `tokenize --special --ids` and `llama-tokenize --ids`. Strip the
completion CLI's final end-of-text marker and terminal line breaks.
Leave JSON unconstrained. Parse the entire response before comparing
keys and exact values.

We also sent the same message contents to the existing Qwen4 server's
chat endpoint with thinking disabled, temperature zero, seed 42, no
prompt cache and a 40-token ceiling. With no list, Qwen4 supplied
descriptive component names outside the required vocabulary. Three
responses also included Markdown fences. For the second run we appended
the following instruction using the [published labels](https://huggingface.co/Gydeai/vehicle-complaint-triage-us-nhtsa/blob/main/labels.json).

> Use exactly one of these component labels, preserving capitalization: AIR BAGS, BACK OVER PREVENTION, ELECTRICAL SYSTEM, ENGINE, EXTERIOR LIGHTING, FORWARD COLLISION AVOIDANCE, FUEL/PROPULSION SYSTEM, POWER TRAIN, SEAT BELTS, SEATS, SERVICE BRAKES, STEERING, STRUCTURE, SUSPENSION, VEHICLE SPEED CONTROL, VISIBILITY, WHEELS. Do not include Markdown or commentary.

All six second-run replies used the required schema and a listed label.
Five matched the expected value. A window motor problem plausibly spans
both visibility and electrical systems. These cases test the interface
and prompt sensitivity. They cannot estimate real-world accuracy or rank
a general model against a specialist trained on this taxonomy.

### What ran on the GPU

The [standalone probe](spikes/gpu_offload_spike.f90) produced both exact
asymmetric vectors `[76,-3,8]` and `[71,31,-23]`. The two 4096 by 4096
layouts had zero bit differences. The compiler emitted
`__omp_offloading_*_QMgpu_spike_kernelsPft_matvec_f32_dc_l49`.
The trace on the `gfx1151` GPU agent contained 39 original matvecs,
39 transposed matvecs, 18 repacks, one math probe and runtime initialization.
The CPU control had no GPU dispatch. With no visible GPU and mandatory
offload, the program stopped with `failure of target construct while
offloading is mandatory`. The synthetic cosine, sine and exponential grid
had a maximum host/device difference of one ULP for each function.

A separate `rocprofv3` trace of the CLI confirmed quantized matvec,
matrix products, fused QKV and gate/up operations and grouped-query
attention. The 8B trace included 576 calls each to fused QKV, gate/up
and single-step attention. File reads, tokenization, orchestration,
sampling and output stayed on the host. HIP verbose controls reported
7/7, 29/29, 29/29, 37/37 and 37/37 layers on ROCm for the models below.

| Fortran CLI, 17 IDs | Dispatches incl. init | H2D calls | D2H calls | Logical bytes per decode step |
|---|---:|---:|---:|---:|
| stories15M | 546 | 3765 | 3764 | 36,407,776 |
| Lovecraft | 2482 | 25073 | 20032 | 906,862,240 |
| MCP Dispatch | 2482 | 25073 | 20032 | 2,331,340,032 |
| Gyde 8B | 3186 | 32217 | 25736 | 9,520,328,000 |
| Qwen3-8B | 3186 | 22245 | 22244 | 16,261,309,440 |

Use `rocprofv3 --kernel-trace --memory-copy-trace -f csv --` before
`fortransformer run --par --ctx 256 --max-tokens 17 --json MODEL "Once upon a time"`.
Separately set `LIBOMPTARGET_INFO=32`, sum `Size` in both directions,
subtract the one-ID run from the 17-ID run and divide by 16. These are
logical runtime transfers on a shared-memory machine. They do not measure
physical DRAM traffic or establish the fraction of latency spent copying.
The [next experiment](https://github.com/pueo-labs/fortransformer/issues/14)
should measure whether larger fused loops reduce remapping while preserving
the arithmetic and CPU behavior.

## Reproducing the comparison

Use the [measured engine revision](https://github.com/pueo-labs/fortransformer/commit/f1e35ed)
and fpm 0.14.0. Ubuntu package `amdrocm-llvm10.2` 10.2.0-2 reported
amdflang 24.0.0git, LLVM revision `bdc35841c97ff51400273b91d7bc05c96e19c2d9`.
Both builds use the same Fortran source. The compiler supplies runtime
libraries including `libomp`, `libomptarget` and LLVM. The device build
needs a working ROCm installation. XNACK remained unavailable when
requested, so leave it unset and do not force unified shared memory.
`-fsafe-trampoline` handles host callbacks with the non-executable stack.

```sh
export OMP_NUM_THREADS=16 OMP_DYNAMIC=false
common="-O3 -fsafe-trampoline -ffp-contract=off -fopenmp"
FPM_BUILD_DIR=build-host fpm build --example measure_prompt --compiler amdflang \
  --flag "$common -fdo-concurrent-to-openmp=host" --link-flag "-fopenmp"
export OMP_TARGET_OFFLOAD=MANDATORY
FPM_BUILD_DIR=build-device fpm build --example measure_prompt --compiler amdflang \
  --flag "$common -fdo-concurrent-to-openmp=device --offload-arch=gfx1151" \
  --link-flag "-fopenmp --offload-arch=gfx1151"
build-host/*/example/measure_prompt "$model" "$tolerance" < oracle.txt
build-device/*/example/measure_prompt "$model" "$tolerance" < oracle.txt
```

The [driver](../example/measure_prompt.f90) accepts three list-directed
records containing the prompt length and vocabulary size, the zero-based
prompt IDs, and one finite binary32 logit per vocabulary entry in ID order.
Use a trusted local oracle file. Start with a generous finite tolerance on
the host for calibration, then freeze twice that observed error before
running the GPU. A gate failure exits nonzero. Top-1 agreement is printed
separately. The example requires no network or external library.

Use [llama.cpp b13043](https://github.com/ggml-org/llama.cpp/tree/6606b17dd38199a6320ea788536ab14007ebe60c)
for both external builds. For the [generic R2 settings](math.md), use
`llama-eval-callback -m MODEL -p "Once upon a time" -c 256 -t 1 -fa off -ctk f32 -ctv f32`.
The diagnostic build changed only the display in `common/debug.cpp`,
from `%12.4f` to `%.9g` with a display width of 160000 instead of 3
for the tensor printer. Keep the input IDs and the entire final
`result_output` row. Check the dimension before saving it. The Qwen
prompt IDs here are `12522 5193 264 882`. For the stock HIP build set
`GGML_HIP=ON`, `AMDGPU_TARGETS=gfx1151`, `CMAKE_HIP_ARCHITECTURES=gfx1151`,
`GGML_NATIVE=ON`, `GGML_HIP_GRAPHS=ON`, `GGML_HIP_ROCWMMA_FATTN=OFF`.
Use the same completion command with `-ngl 0 -t 1` for R2.

```sh
llama-completion -m "$model" -p 'Once upon a time' -n 17 --ctx-size 256 \
  -t 16 -b 256 --seed 42 --temp 0 -fa off -ctk f32 -ctv f32 -no-cnv \
  --no-display-prompt --verbose-prompt --perf -ngl 99
```

No profiler runs during timed trials. Fortran resets KV before each
prefill and uses F32 KV with the model context capped at 256. The first
ID comes from prefill. Decode times 16 subsequent forward calls and
includes finite checks and greedy selection. HIP uses the printed prompt
and 16 evaluation rates from separate invocations, excluding sampling
and load. The figures describe these particular timings, not whole
application latency. Both paths stayed inside the trained context.

On v1.0.1 a mandatory offload test found six differing F16-cache attention
values out of 128 (maximum absolute error 7.45e-9) and a spurious activation
overflow flag. The [softmax and activation changes](math/03-forward-pass.md)
passed the original bit checks, including `test_par_dc` and `test_kernels_ref`.
Also run on device were `test_opt_bench`, `test_parity`, `test_moe`,
`test_wave15_perf`, `test_f16_bf16_kv` and `test_forward`. Coverage of this
hardware is manual and separate from the default offline CI suite.
The same eight tests and a synthetic CLI generation also passed on a fresh
device build from [v1.0.2](https://github.com/pueo-labs/fortransformer/releases/tag/v1.0.2).

## 1.1.0 release check

On 14 December 2026 the [published source archive](../packaging/README.md#upstream-package-manager-recipes)
passed the eight tests above plus `test_kquants` and
`test_session_retrieval` with the device flags above, eight host threads
and mandatory offload. This setting requires offload for target regions.
Some tests, including document retrieval, exercise only host code.
The eight-token continuation on the synthetic release fixture matched
the Linux and Windows binaries with prompt `hello world`.

The [local session trial](agent-sessions.md#calibration-trial) used the CPU
and MCP Dispatch. It includes the failure cases that led to stricter
retrieval and isolated prompts.

### Time for one local question

The 1.1.0 Linux download and an amdflang host build of the same engine
(`fe6e9a1`, identical sources to the tag) answered the Aster question in
the [calibration trial](agent-sessions.md#calibration-trial). Every run
returned `The Aster calibration code is KITE-853 [D1:L1].`

| CPU build | Three measured runs, seconds | Median, seconds |
|---|---|---:|
| Linux x86_64 release, generic GNU build | 22.893, 22.863, 22.761 | 22.863 |
| [Native amdflang](inference-comparison.md#reproduction), 16 threads | 1.607, 1.592, 1.592 | 1.592 |

For this question the native build took about one fourteenth the time.
The comparison changes compiler, CPU target and threading together.
It measures end-to-end latency on one host. The difference cannot be
attributed to one kernel or generalized to another model.

Run `pi --no-think --par --ctx 4096 --max-tokens 100` with the MCP Dispatch
GGUF and the three-line file from the trial. Feed the following input
from a file and redirect output. Use Bash `time` around the entire process,
including model load, with `taskset -c 0-15`, `OMP_NUM_THREADS=16` and
`OMP_DYNAMIC=false`. Discard one invocation per build and alternate
the order of the builds each pair. The file cache is warm.

```text
/add lab.txt
/grounded on
What is the Aster calibration code? Cite its source.
/quit
```

In a separate smoke test the published Linux binary also returned the
correct Birch code and label from a team, skipped the absent Holly
temperature and cited the direct graph edge for `ft_model_load`.

## 1.2.0 release check

On 14 December 2026 we tested [v1.2.0](https://github.com/pueo-labs/fortransformer/releases/tag/v1.2.0)
at `e3664b9`. All ten programs listed in the [1.1.0 check](#110-release-check)
and `test_checkpoint` passed with the mandatory device settings.
The matched synthetic continuation was identical on the Windows and
Linux downloads, the device build and both amdflang CPU builds below.
This checks the output text for eight tokens, not GPU speed or logit
equivalence. See [artifact verification](../packaging/README.md#upstream-package-manager-recipes).

### Which CPU build to run

The [same grounded question](#time-for-one-local-question) took 22.005 s
with the Linux download and 1.644 s with the native multicore build.
All 15 measured answers were exactly
`The Aster calibration code is KITE-853 [D1:L1].`
Each used 135 input tokens, 18 generated tokens and zero tool calls.
The times include startup, model loading, document retrieval and output.

| CPU build | OMP_NUM_THREADS | Three runs in seconds | Median seconds |
|---|---:|---|---:|
| Published Linux GNU executable | 16 | 21.980, 22.005, 22.024 | 22.005 |
| amdflang default target | 1 | 22.429, 22.412, 22.464 | 22.429 |
| amdflang default target | 16 | 2.744, 2.696, 2.828 | 2.744 |
| amdflang native target | 1 | 7.601, 7.639, 7.628 | 7.628 |
| amdflang native target | 16 | 1.644, 1.664, 1.589 | 1.644 |

On this workload, going from one to 16 threads reduced median latency
by a factor of 8.17 with the default amdflang target and 4.64 with
the native target. At 16 threads, adding `-march=native` gave a further
1.67x improvement over the default target. The GNU download has no
OpenMP lowering. Setting a thread count there does not activate it.
The default amdflang build shows why a multicore distribution is worth
testing on other CPUs. Neither local build is a standalone download.
Both link `libomp.so` with a search path into the ROCm compiler tree.
Shipping that runtime needs its own packaging and clean-host checks.

To reproduce, start in the tagged project directory on the same
AMD toolchain. Build into separate directories. Use the Aster input
above and the same affinity and timing settings. For the warmup use
default 1, native 1, default 16, native 16, then the download. Reverse
that order for measured passes one and three. Pass two repeats the
warmup order. The machine was shared. These are three observations
per build and thread setting on one host.

```sh
flags="-O3 -fsafe-trampoline -ffp-contract=off -fopenmp -fdo-concurrent-to-openmp=host"
FPM_BUILD_DIR=build-default fpm build --compiler amdflang \
  --flag "$flags" --link-flag "-fopenmp"
FPM_BUILD_DIR=build-native fpm build --compiler amdflang \
  --flag "$flags -march=native" --link-flag "-fopenmp"
```

## 1.3.0 release check

On 14 December 2026 the [1.3.0](https://github.com/pueo-labs/fortransformer/releases/tag/v1.3.0)
Windows and Linux downloads and the mandatory Radeon build returned
the same eight-token continuation for `hello world` on the synthetic
`release_fixture` model. The device build passed 13 test programs,
including `test_decision`, `test_checkpoint` and `test_qwen4`.
The manifest, engine, examples, app and test sources matched the
release archive byte for byte. This checks a mixed CPU and GPU build.
It does not establish GPU execution of every operation.

The [decision measurements](decisions.md#feature-only-prefill) used
the 16-thread CPU build. For the Linux conda installation and
external Fortran caller see the [package checks](../packaging/README.md#upstream-package-manager-recipes).

## Model identities

Only metadata and measurements are stored here. Verify local GGUF bytes
against these SHA-256 digests.

| Model and revision | SHA-256 |
|---|---|
| [Gyde vehicle complaint triage](https://huggingface.co/Gydeai/vehicle-complaint-triage-us-nhtsa), [Q4_K_M](https://huggingface.co/Gydeai/vehicle-complaint-triage-us-nhtsa-GGUF/tree/52e4f27be93081d5d9b1eab964895193d1e1af60) | `5a8d4c07643330bbde6643fd1c4940d8b5ba61aa2e49452c7d29030782f25eea` |
| [Lovecraft](https://huggingface.co/IzonIcty/qwen3-0.6b-lovecraft), [Q4_K_M](https://huggingface.co/mradermacher/qwen3-0.6b-lovecraft-GGUF/tree/393ff64ebbefdf6bb05c0783a9479e95c6e3578e) | `8ee51ed05fd2bb7794c4378ba8a37b411d8f6036c2aa36701cdf7ccf07a93156` |
| [MCP Dispatch](https://huggingface.co/vivekparikh-ideas/mcp-dispatch-qwen3-1.7b), [Q4_K_M](https://huggingface.co/mradermacher/mcp-dispatch-qwen3-1.7b-GGUF/tree/d116d04007e53bda5b853dd2027210a2c66f7121) | `ac7d14b22b92630f6cfde261490a2109432ccc76e066788650059af3151d77cb` |
| [Qwen3-8B Q8_0](https://huggingface.co/unsloth/Qwen3-8B-GGUF/tree/a6adef130ffb23ddaf1a62fec9dced968c9bc482) | `0cfbf745760f07a76ddeb358dd025a27f2e11d1ca9c9a4169a373d52990fe86e` |
| Qwen2.5-0.5B Instruct Q4_K_M | `6eb923e7d26e9cea28811e1a8e852009b21242fb157b26149d3b188f3a8c8653` |
| stories15M and stories260K | [Pinned fixture manifest](parity.md#verified-fixture-sha-256-manifest-never-committed-to-repo) |
