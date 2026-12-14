# fortransformer

**A local AI toolkit written entirely in standard Fortran 2018.**

Load a model, inspect what it predicts, and build agents that search local
files and call numerical routines. Use the terminal or embed the same
engine in a Fortran application. The model reader, tensor kernels,
tokenizers, generation loop, retrieval, tools and agent protocols are
all Fortran. The core has no package dependencies and opens no network
connections.

**[Version 1.3.0](https://github.com/pueo-labs/fortransformer/releases/tag/v1.3.0)** includes Linux x86_64, macOS arm64 and Windows x86_64 binaries, source archives and SHA-256 checksums. Read the [release notes](CHANGELOG.md) and [numerical review](docs/review.md).

## What you can do

| Task | Start here |
|---|---|
| Inspect weights and load a model | `models`, `info` and `tokenize`. Run [supported GGUF models](docs/guide.md). Safetensors support covers inspection. |
| Generate and chat | `ask`, `chat` and `run`. Stream tokens, reuse a KV cache, or constrain output to a choice, JSON object or Fortran namelist. |
| Look inside a prediction | `probs --logit-lens`, `attn`, `embed` and `diff`. Follow candidate tokens across layers, inspect attention or compare two models. |
| Retrieve evidence | [`pi` and `graph`](docs/agent-sessions.md). Search documents with BM25, follow Fortran relationships, branch a conversation and check source labels. |
| Make a typed decision | [Fit a small decision head](docs/decisions.md) on a frozen transformer. Compare class probabilities with token scores, handle ambiguity and defer a request. Use the 1.3.0 library or source example. |
| Build agents and teams | `agent` calls local tools. `team` runs a planner, executor and reviewer with separate contexts on one model. Inspect the draft, evidence and verdict. |
| Connect local applications | `mcp` exposes tools and resources. `a2a` exchanges tasks and results. Both use JSON-RPC over standard input and output. |
| Work with scientific data | [Route a request to a numerical procedure](example/route_numerics.f90) on an array already in memory. The values stay in the application. |
| Evaluate and verify | `ppl`, `eval`, `bench` and `doctor`. Measure quality and throughput, check [numerical parity](docs/parity.md), and use `sign` and `verify` for model provenance. |

## Quickstart

Download a pre-built binary from [GitHub Releases](https://github.com/pueo-labs/fortransformer/releases) (or check [packaging/README.md](packaging/README.md) for `fpm-registry`, `conda-forge`, and Homebrew recipes), or build from source with `gfortran 15+` / `flang 23+` and [fpm](https://fpm.fortran-lang.org/):

```sh
fpm build && fpm test && fpm run
```

Replace `model.gguf` with a local model path. Start with one question,
then try an agent or open a [research session](docs/agent-sessions.md).

```sh
# 1. Chat, ask a question or call a local tool
fortransformer model.gguf
fortransformer model.gguf "Explain RMSNorm concisely."
fortransformer agent --no-think model.gguf "Use the calculator to evaluate sqrt(1957^2 + 2026^2)."

# 2. Set a default model once, then just ask or chat
export FORTRANSFORMER_MODEL=model.gguf
fortransformer ask "Explain Fortran column-major layout in two sentences."
fortransformer chat                     # /help  /kv  /stats  /temp  /think  /save transcript.md

# 3. Constrained output (closed-set choices, JSON object, or Fortran &namelist)
fortransformer ask --choices "Paris,London,Berlin,Tokyo" --json "Capital of France:"
fortransformer ask --json-object "Return name and release year of Fortran."

# 4. Inspect, benchmark, or post-quantum sign any local model
fortransformer info model.gguf          # also auto-inspects model.safetensors
fortransformer bench --compare model.gguf
fortransformer sign --passphrase-stdin model.gguf model.ftsig
```

Embed directly as a zero-dependency `fpm` library in any Fortran codebase (see [example/](example/) and [samples/](samples/maintenance_extract/README.md)):

```toml
[dependencies]
fortransformer = { git = "https://github.com/pueo-labs/fortransformer", tag = "v1.3.0" }
```

Try a [source review](samples/chat_workbench/README.md) without downloading weights. The lead proposes a draft, a verifier checks the original record, and you decide how to resolve the challenge.

```sh
cd samples/chat_workbench
fpm run --profile strict
```

## Ask questions about local files

Run `fortransformer pi --ctx 4096 --par --no-think model.gguf`
in this checkout. On Gorgon Halo the [native CPU build](docs/gorgon-halo.md#time-for-one-local-question)
cut the median time for one short lookup from 22.86 to 1.59 seconds
compared with the Linux download. Try the following at the prompt.

```text
/add docs/math.md
/index src/engine/ft_model.f90
/grounded on
/find ft_model_load
/team Where is ft_model_load defined? Cite the graph edge.
/evidence
/board
```

[The session guide](docs/agent-sessions.md) shows how to branch a conversation,
see the exact excerpts, and audit a review. Three roles share one local model.
In the [recorded run](docs/agent-sessions.md#calibration-trial), the team
returned the following relationship.

```text
(ft_model :module) --defines_subroutine--> (ft_model_load :subroutine) [G1]
```

You can also [queue work and resume a session](docs/agent-sessions.md#pause-and-resume).
Use `/evidence` to find the path and line behind `[G1]`. A real label can
still point to the wrong fact.

## Why Fortran

```
> be FORTRAN
> 1957
> doing your matmuls in DO loops
> 69 years later
> still doing your matmuls
> now they call it "attention"
> mfw it is the same loop
```

In 1954 John Backus's group at IBM set out to let a scientist write a numerical procedure in "a concise language like that of mathematics" and still get a program as fast as one coded by hand. Within a generation Fortran's numerical community had its own habits: small kernels with a stated contract, shared openly (BLAS, LAPACK, Netlib).

That is the spirit this project borrows. Each kernel reads like its equation and agrees with a reference. The compiler gets to be clever so the source does not have to be. A run ends with a plain printed receipt, including cryptographic digests and parity status. The program stays small, standard, and free of dependencies, so one person can read it end to end, and so it still builds in twenty years.

The history, with sources and its limits, lives in [docs/heritage.md](docs/heritage.md). Where pure-Fortran inference genuinely fits real scientific/HPC projects (and where it does not) is in [docs/use-cases-and-future.md](docs/use-cases-and-future.md).

## The language rule

**Standard Fortran 2018 only. No C, no OpenMP, no external libraries.**

- **Zero C interop in the default build.** No `iso_c_binding`, no `bind(c)`, no `mmap`. GGUF and Safetensors files are read with standard Fortran `access="stream"` I/O.
- **No OpenMP or OpenACC directives in source.** No `!$omp`, no `!$acc`, no `use omp_lib`. Parallelism uses standard `do concurrent` and coarrays only; compile-only flags that map `do concurrent` to threads or GPUs are allowed because the source stays 100% standard Fortran.
- **Zero external dependencies and hand-written kernels.** Zero `[dependencies]` in `fpm.toml`, no BLAS/MKL/cuBLAS, and no `matmul`, `dot_product`, or `sum` in reference-path kernels. Enforced automatically on every commit by [test/test_language_rule.f90](test/test_language_rule.f90).
- **Private and offline by construction.** Zero sockets, zero network calls, zero telemetry, zero committed model weights.

## Build your own tools in Fortran

The [public module](src/fortransformer.f90) lets a Fortran program load
weights, manage the KV cache, generate text and supply its own checks.
In the [numerical routing example](docs/inference-comparison.md#routing-over-a-resident-array),
the model chooses one operation or declines. Fortran computes the result
over 1,048,576 samples and checks it independently. The prompt contains
the task and the available choices. It never contains the array.

Five standalone [companion projects](samples/) show how to use that API.

- [Validate a corpus](samples/corpus_preflight/README.md) before loading weights.
- [Extract structured records](samples/maintenance_extract/README.md) with source lines or abstain.
- [Investigate a handoff](samples/handoff_investigator/README.md) using a time-filtered graph and resumable tasks.
- [Review a draft](samples/chat_workbench/README.md) with an operator in the loop.
- [Train a tiny decoder](samples/model_foundry/README.md), check its gradients and export GGUF. Training lives entirely in this companion.

## Highlights and measurements

- **Real models, 260K to 6.92B Sparse MoE:** Runs `llama`, `qwen2`, `qwen3`, `smollm3`, `olmo2`, `olmoe`, and `qwen3moe` across 9 quantization formats (`F32`, `F16`, `BF16`, `Q8_0`, `Q4_0`, `Q5_0`, `Q4_K`, `Q5_K`, `Q6_K`), plus `F32`/`F16`/`Q8_0` (`3.76x`) KV caches, YaRN RoPE, draft and `--lookup` speculative decoding, modern sampling (DRY, XTC, Top-N-Sigma, Typical-P, Mirostat v2), Gated DeltaNet recurrent kernels, and Safetensors v1 inspection.
- **Recorded parity against `llama.cpp` (latest verified: `b13043` R2):** Exact greedy agreement on `stories260K` (`48/48`, `KL=2.24e-13`), `stories15M` (`48/48`, T0), `Qwen3-0.6B-Q4_K_M` & `Q8_0` (`32/32`), `SmolLM3-3B` (`16/16`), and `OLMoE-1B-7B` (T3 certified tie pass), with cross-compiler CPU bit-identity (`gfortran 16 == flang 23`). Each verification pass records the upstream commit for auditability and advances as `llama.cpp` evolves; full receipts live in [docs/parity.md](docs/parity.md).
- **Multi-core CPU & live NVIDIA RTX 4090 GPU offload from unchanged source:** Scales `4.1x-6.2x` on 16 CPU cores under LLVM `flang 23` (`Qwen3-0.6B-Q4_K_M` `55.0 pp32 / 32.3 tg32`, `Qwen3-0.6B-Q8_0` `140.6 pp32 / 32.7 tg32`, `OLMoE-1B-7B` `21.5 pp32 / 17.9 tg32`). On an NVIDIA RTX 4090 (`nvfortran 26.11-0 -stdpar=gpu -gpu=cc89,mem:separate,nofma`), all 41 modules and 29 `do concurrent` kernels run natively as `nsys`-verified CUDA kernels across all 11 open-weight GGUFs up to 6.92B `OLMoE-1B-7B` (`stories15M-q8_0` `1641.9 pp64`, `Qwen3-0.6B-Q4_K_M` `92.4 pp64`, `Qwen3-0.6B-Q8_0` `89.4 pp64 / 58.14 GB/s`; optional GB10 / AMD Instinct / Intel hardware tests: [#13](https://github.com/pueo-labs/fortransformer/issues/13), [#14](https://github.com/pueo-labs/fortransformer/issues/14), [#15](https://github.com/pueo-labs/fortransformer/issues/15)). Full compiler matrices and host-load notes live in [docs/benchmarks.md](docs/benchmarks.md).
- **[Decisions on a frozen model](docs/decisions.md#measured-tradeoff)**. On 36 paired requests with deferral enabled, the learned head proposed one wrong action and missed six supported requests. The token control proposed nine wrong actions and missed three.
- **[Longer prompts in 1.2.0](docs/attention-tiles.md)**. On a 512-token CPU test with MCP Dispatch 1.7B, prompt speed rose from 186 to 230 tokens/s with F16 KV and from 134 to 271 with F32 KV.
- **[One decision on Gorgon Halo](docs/runtime-trial.md)**. With identical prefix reuse, median latency was 84 ms in the original Fortran trial and 36 ms each for llama.cpp and Ollama. The 1.2.0 Fortran replay took 76 ms. See the [raw measurements](docs/runtime-trial.csv) for wrong calls, missed calls and load costs.
- **[CPU comparison and numerical tools](docs/inference-comparison.md)**. On Gorgon Halo, MCP Dispatch 1.7B decoded at 75.9 tokens/s over 128 steps versus 77.4 for CPU llama.cpp. The latter processed the 64-token prompt about three times faster. [A Fortran example](example/route_numerics.f90) routes questions to local array operations and checks every cached logit against fresh inference.
- **[Gorgon Halo measurements](docs/gorgon-halo.md)** cover Ryzen AI Max+ PRO 495 CPU and Radeon 8065S offload, including a [December 8B routing comparison](docs/gorgon-halo.md#a-task-check-on-recent-weights) with same-host llama.cpp HIP. CPU decode was faster than the current Fortran offload path. Qwen4-35B-A3B is an external server baseline. The [BF16 example](docs/qwen4.md) verifies all 882 descriptors and gathers per-layer embeddings, while [native generation](https://github.com/pueo-labs/fortransformer/issues/89) remains open.

![fortransformer v1.0.0-rc6 modern 2026+ CLI UI/X, zero-ceremony shorthand, typo suggestions and interactive chat REPL](docs/screenshots/wave21-modern-cli-rc6.svg)

![fortransformer K18 roofline, KL drift matrix and multi-core flang 23 scaling](docs/screenshots/wave13-bench-compare.svg)

*(Full wave-by-wave vector SVG gallery in [docs/screenshots.md](docs/screenshots.md).)*

## Documentation

- **Using it:** [docs/guide.md](docs/guide.md) (CLI flag catalog, library cookbook, equation-to-kernel tour), [packaging/README.md](packaging/README.md) (3-OS binaries & package recipes)
- **Correctness & performance:** [docs/parity.md](docs/parity.md) (rolling oracle protocol, tolerance classes, 11-model parity receipts), [docs/benchmarks.md](docs/benchmarks.md) (support matrix, K18 roofline, scaling tables, GPU & coarray spikes)
- **Internals & math:** [docs/architecture.md](docs/architecture.md) (module DAG, public API, safety contracts), [docs/math.md](docs/math.md) (kernel equations & error bounds), [docs/gguf.md](docs/gguf.md) (GGUF v3 wire contract)
- **Context & roadmap:** [ROADMAP.md](ROADMAP.md) (waves 1 through 37 and remaining work), [docs/research.md](docs/research.md), [docs/heritage.md](docs/heritage.md), [docs/use-cases-and-future.md](docs/use-cases-and-future.md), [docs/screenshots.md](docs/screenshots.md)

## License

Apache License 2.0. See [LICENSE](LICENSE).
