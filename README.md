# fortransformer

A transformer inference, interpretability, and local agent engine written in 100% standard Fortran 2018: a deeply crafted passion project built to honor seven decades of numerical Fortran with a modern take. Verified against pinned `llama.cpp`, run on every CPU and GPU its compilers can target, and kept clean enough to read end to end.

**Status: `1.0.0-rc6` (CPU engine, Sparse MoE, Gated DeltaNet recurrent attention, Safetensors v1 inspector, modern sampling & KV suite, Math/AI workbench, FIPS 202/205 post-quantum integrity, pure-Fortran agent/MCP/A2A/CSR-graph harness, 4 standalone offline companion packages, GPU-offload-pure `do concurrent` kernels across all 9 quant formats, modern 2026+ zero-ceremony CLI UI/X with `NO_COLOR`-safe styling, turnkey `packaging/` recipes, automated Linux/macOS/Windows release builds, and RTX 4090 F32 GPU spike CI-verified across 32 core + 4 companion offline test suites).** Runs real open-weight GGUF models from `260K` through `6.92B` Sparse MoE (`llama`, `qwen2`, `qwen3`, `smollm3`, `olmo2`, `olmoe`, `qwen3moe`) across 9 quantization formats with zero C, zero OpenMP pragmas in source, zero external dependencies, and zero network calls. Full status, parity receipts, compiler matrix, and open GPU/packaging items live in [ROADMAP.md](ROADMAP.md), [docs/parity.md](docs/parity.md), [docs/benchmarks.md](docs/benchmarks.md), and [docs/guide.md](docs/guide.md).

```
> be FORTRAN
> 1957
> doing your matmuls in DO loops
> 69 years later
> still doing your matmuls
> now they call it "attention"
> mfw it is the same loop
```

## Why Fortran

In 1954 John Backus's group at IBM set out to let a scientist write a numerical procedure in "a concise language like that of mathematics" and still get a program as fast as one coded by hand. Within a generation Fortran's numerical community had its own habits: small kernels with a stated contract, shared openly (BLAS, LAPACK, Netlib).

That is the spirit this project borrows. Each kernel reads like its equation and agrees with a reference. The compiler gets to be clever so the source does not have to be. A run ends with a plain printed receipt, including cryptographic digests and parity status. The program stays small, standard, and free of dependencies, so one person can read it end to end, and so it still builds in twenty years.

The history, with sources and its limits, is in [docs/heritage.md](docs/heritage.md). For where a pure-Fortran engine genuinely fits real scientific/HPC Fortran projects today and where it is heading next, see [docs/use-cases-and-future.md](docs/use-cases-and-future.md).

## The language rule

**Standard Fortran 2018 only. No C, no OpenMP, no external libraries.**

- **Zero C calls in the default build.** No `iso_c_binding`, no `bind(c)`, no `mmap`. Model files are read with standard Fortran `access="stream"` I/O into memory.
- **No OpenMP or OpenACC directives in source.** No `!$omp`, no `!$acc`, no `use omp_lib`. Parallelism is standard `do concurrent` and coarrays only; compile-only flags that parallelize `do concurrent` (such as LLVM Flang's `-fopenmp -fdo-concurrent-to-openmp=host`) are allowed and documented because the source remains 100% standard Fortran.
- **Zero external dependencies and hand-written kernels.** Zero `[dependencies]` in `fpm.toml`, no BLAS, no vendored C/C++, and no library-routed `matmul` flags (`-fexternal-blas`, MKL, cuBLAS). Reference-path kernels do not even call `matmul`, `dot_product`, or `sum`. Enforced automatically in CI by [test/test_language_rule.f90](test/test_language_rule.f90).
- **Private and offline by construction.** Zero sockets, zero network calls, zero telemetry. Default `fpm test` runs 100% offline with zero committed model weights.

See [docs/architecture.md](docs/architecture.md) and [docs/math.md](docs/math.md) for the module graph, coding rules, and kernel-by-kernel equations.

## What it does (100% standard Fortran 2018)

| Layer | Capabilities | Reference |
|---|---|---|
| **Format & Crypto** | GGUF v3 LE/BE & multi-shard loader, Safetensors v1 stream inspector/reader (`info`), zero-daemon `models` inventory, `SHA-256`, CNSA 2.0 `SHA-512`, FIPS 202 `SHA3`/`SHAKE256`, NIST FIPS 205 `SLH-DSA-SHAKE-128f` signatures (`sign`/`verify`) | [docs/gguf.md](docs/gguf.md) |
| **Inference Engine** | Dense (`llama`, `qwen2`, `qwen3`, `smollm3`, `olmo2`), Sparse MoE (`olmoe`, `qwen3moe`), and Gated DeltaNet linear-recurrent attention kernels (`ft_deltanet`); 9 quant formats; `F32`/`F16`/`Q8_0` (`3.76x`) KV cache, `FTKV0001` & O(N) `SHA3-256` radix prefix cache (`--kv-dir`); YaRN RoPE; draft & draft-free `--lookup` speculative decoding; DRY, XTC, Top-N-Sigma, Typical-P, Mirostat v2, logit bias; constrained (`--choices`/`--json-object`/`--namelist`) decoding | [docs/math.md](docs/math.md) |
| **Parallel & Repro** | T0/T2-verified `--opt` & multi-core `do concurrent` (`--par`) kernels, `xoshiro128**` RNG, `<= 1 ulp` portable `exp` (`--deterministic`), cross-compiler CPU bit-identity (`gfortran 16 == flang 23`) | [docs/parity.md](docs/parity.md) |
| **Math/AI Workbench** | Perplexity (`ppl`), next-token probabilities & layer-by-layer `--logit-lens` (`probs`), attention heatmaps (`attn`), `imatrix` activation outlier calibration, embeddings (`embed`), KL-divergence quantization drift (`diff`), K18 roofline (`bench --compare`), `doctor` | [docs/guide.md](docs/guide.md) |
| **Agentic & Context** | ReAct `agent` (`real64` calc, `integrate`, `solve`, `fft`, `units`, epoch compaction), Planner/Executor/Verifier `team`, CSR Fortran ontology `graph`, `pi` DAG REPL, `stdio` JSON-RPC 2.0 `mcp` & `a2a` servers, `eval` harness | [docs/guide.md](docs/guide.md) |
| **Offline Companions** | Standalone `fpm` packages under `samples/` (keeping core `src/`/`app/` inference-only): [maintenance_extract](samples/maintenance_extract/README.md) (#42), [corpus_preflight](samples/corpus_preflight/README.md) (#52), [handoff_investigator](samples/handoff_investigator/README.md) (#53), and opt-in [model_foundry](samples/model_foundry/README.md) (#54) | [ROADMAP.md](ROADMAP.md) |

## Support matrix

Verified CPU rows were measured on an AMD Ryzen 9 5950X (Linux x86-64 WSL2) and the NVIDIA spike on an RTX 4090 from unchanged standard Fortran 2018 source; full flags, `nsys` receipts, compiler diagnostics, and vendor docs live in [docs/benchmarks.md](docs/benchmarks.md) and [docs/research.md](docs/research.md).

| Backend | Compiler | Compile/link flags only | Status |
|---|---|---|---|
| x86-64 CPU (1T) | `gfortran 16.2.0`, `flang 23.1.7` | `-std=f2018 -O3 -funroll-loops` / `-O3` | **verified** (`gfortran == flang == llama.cpp` R2) |
| Multi-core CPU (`do concurrent`) | LLVM `flang 23.1.7` | `-O3 -fopenmp -fdo-concurrent-to-openmp=host` | **verified** (up to 16T, `4.1x-6.2x` scaling) |
| NVIDIA GPU (`do concurrent`) | `nvfortran 26.3-0` | `-O3 -Mnofma -stdpar=gpu -gpu=cc89,mem:managed` | **verified F32 spike on RTX 4090** (`nsys` `2.10x` coalesced speedup; all 3 quantized blockers resolved in Wave 20 source, awaiting live re-run in [#13](https://github.com/pueo-labs/fortransformer/issues/13)) |
| macOS arm64 & Windows x86_64 CPU | `gfortran` (Homebrew GCC / MSYS2 UCRT64) | `-std=f2018 -O3 -funroll-loops` | **verified in Release CI** (`v1.0.0-rc6`, 32/32 offline suites + static Windows `.exe` & macOS arm64 binaries) |
| Coarrays | `gfortran 16`, `ifx`, `nvfortran` | `-fcoarray=lib -lcaf_shmem`; `-parallel`; `-stdpar=multicore` | spike tested (`-fcoarray=single`); multi-image runs planned |
| AMD / Intel GPU | `amdflang`, `ifx` | `-fdo-concurrent-to-openmp=device`; `-fopenmp-target-do-concurrent` | open hardware spikes ([#14](https://github.com/pueo-labs/fortransformer/issues/14), [#15](https://github.com/pueo-labs/fortransformer/issues/15)) |

## Measured highlights

Selected live results against pinned `llama.cpp` `b13043` R2 on the same GGUF files (Ryzen 9 5950X; full 11-model table, stdevs, SHA-256 digests, KL drift, and idle-host re-benchmark notes live in [docs/benchmarks.md](docs/benchmarks.md) and [docs/parity.md](docs/parity.md)):

| Model (real open-weight GGUF) | Quant / Arch | `fortransformer` 1T (pp / tg) | `flang 23` 16T (pp / tg) | `llama.cpp` R2 1T (pp / tg) | Parity vs R2 |
|---|---|---:|---:|---:|---|
| `stories260K.gguf` | F32 Llama | **43803.8 / 26909.4** | - | 4135.4 / 3429.0 | 48/48 exact (`KL=2.24e-13`) |
| `stories15M-q8_0.gguf` | Q8_0 Llama | **1649.2 / 351.7** | **4621.7 / 1462.6** | 742.8 / 318.8 | 48/48 exact (T0) |
| `Qwen3-0.6B-Q4_K_M.gguf` | Q4_K_M Qwen3 (QK-Norm) | **21.1 / 14.4** (`flang 1T`) | **48.6 / 28.7** | 4.26 / 3.09 | 32/32 exact greedy (T3) |
| `Qwen3-0.6B-Q8_0.gguf` | Q8_0 Qwen3 (QK-Norm) | **20.3** / 6.3 | **140.6 / 32.7** | 11.84 / 8.79 | 32/32 exact (T0) |
| `SwitchXL-Think-SmolLM3-3B.Q4_K_M.gguf` | Q4_K_M SmolLM3 (3.08B, NoPE) | - | **11.1 / 6.2** | - | 16/16 exact (`SHA-256` 64/64) |
| `OLMoE-1B-7B-0125-Instruct-Q4_K_M.gguf` | Q4_K_M OLMoE (6.92B / 1.18B active, 64x8 MoE) | - | **21.5 / 17.9** | - | T3 tie PASS (9/9 to `0.0158` tie) |

*Note: Interactive multi-core timing rows above were recorded on a busy development host and are tagged for clean idle-host re-measurement in [docs/benchmarks.md](docs/benchmarks.md); parity receipts are unaffected by host load.*

## Validation screenshots

Curated highlights (max 4 cards; vector SVGs rendered in pure Fortran 2018; full wave-by-wave gallery in [docs/screenshots.md](docs/screenshots.md)):

![fortransformer Wave 13 real open-weight GGUF parity and tokenizer conformance](docs/screenshots/wave13-real-models.svg)

![fortransformer Wave 13 K18 roofline, KL drift matrix and multi-core flang 23 scaling](docs/screenshots/wave13-bench-compare.svg)

![fortransformer v1.0.0-rc6 Wave 21 modern 2026+ CLI UI/X, zero-ceremony shorthand, typo suggestions and interactive chat REPL](docs/screenshots/wave21-modern-cli-rc6.svg)

![fortransformer v1.0.0-rc4 Wave 19 offline companions corpus_preflight, handoff_investigator and model_foundry verified in pinned llama.cpp](docs/screenshots/wave19-companions-rc4.svg)

## Quickstart

Pre-built Linux x86_64, macOS arm64, and standalone Windows x86_64 binaries with `SHA256SUMS.txt` are published on [GitHub Releases](https://github.com/pueo-labs/fortransformer/releases) (upstream `fpm-registry`, `conda-forge`, and Homebrew recipes live in [packaging/README.md](packaging/README.md)). To build from source, use a Fortran 2018 compiler (`gfortran 15+` or `flang 23+`) and [fpm](https://fpm.fortran-lang.org/) (`0.14.0+`):

```sh
fpm build
fpm test
fpm run
```

Common workflows (100% offline, `NO_COLOR`-aware ANSI styling, Levenshtein "Did you mean?" hints, and smart `--par` + auto chat-template defaults; full flag catalog in [docs/guide.md](docs/guide.md)):

```sh
# 1. Zero-ceremony chat or one-shot prompt (auto chat template, live streaming, multi-core)
fortransformer model.gguf
fortransformer model.gguf "Explain RMSNorm concisely."

# 2. Set a default model once, then just ask or chat
export FORTRANSFORMER_MODEL=model.gguf
fortransformer ask "Explain Fortran column-major layout in two sentences."
fortransformer chat                     # /help  /kv  /stats  /temp  /think  /save transcript.md

# 3. Structured & constrained decoding (JSON object, closed-set choices, or Fortran namelist)
fortransformer ask --choices "Paris,London,Berlin,Tokyo" --json "Capital of France:"
fortransformer ask --json-object "Return name and release year of Fortran."

# 4. Inspect, benchmark, or post-quantum sign/verify any local model
fortransformer info model.gguf          # also auto-inspects model.safetensors
fortransformer bench --compare model.gguf
fortransformer sign --passphrase-stdin model.gguf model.ftsig

# 5. Math/AI workbench & pure-Fortran agentic/protocol tools
fortransformer probs --logit-lens model.gguf "Fortran was created in"
fortransformer diff model_q8.gguf model_q4km.gguf "The quick brown fox"
fortransformer agent --no-think model.gguf "Compute sqrt(1957^2 + 2026^2)."
fortransformer graph --hops 2 --query ft_model src/engine/*.f90
fortransformer mcp [model.gguf]         # stdio JSON-RPC 2.0 (also: a2a --card, team, pi)
```

Use as a reusable `fpm` library in another Fortran project (see [samples/maintenance_extract](samples/maintenance_extract/README.md) for a full external consumer and [#35](https://github.com/pueo-labs/fortransformer/issues/35) for registry publishing):

```toml
[dependencies]
fortransformer = { git = "https://github.com/pueo-labs/fortransformer" }
```

## Documentation

- [ROADMAP.md](ROADMAP.md): ordered waves, parity ladder, exit criteria, and open hardware spikes.
- [docs/guide.md](docs/guide.md): complete CLI flag catalog, library cookbook, runnable examples, and equation-to-kernel tour.
- [docs/use-cases-and-future.md](docs/use-cases-and-future.md): where pure-Fortran inference fits real Fortran projects, honest boundaries, and near/long-term frontiers.
- [docs/architecture.md](docs/architecture.md): module graph, public API, memory/error contracts, fpm profiles, and language-rule enforcement.
- [docs/gguf.md](docs/gguf.md): GGUF v3 binary wire contract, endianness rules, and bounds checks.
- [docs/parity.md](docs/parity.md): pinned `llama.cpp` oracle, fixture registry, tolerance classes, and tie rule.
- [docs/math.md](docs/math.md): kernel-by-kernel equations, error bounds, and reference semantics.
- [docs/benchmarks.md](docs/benchmarks.md): K18 methodology, 11-model CPU matrix, host-load caveats, and coarray/GPU/oracle runbooks.
- [docs/research.md](docs/research.md): prior art, compiler matrix, post-quantum cryptography (CNSA 2.0 / FIPS 202-205), and agentic protocol research.
- [docs/heritage.md](docs/heritage.md): seven decades of numerical Fortran and the habits borrowed from it.
- [docs/screenshots.md](docs/screenshots.md): complete wave-by-wave vector SVG validation gallery.

## License

Apache License 2.0. See [LICENSE](LICENSE).
