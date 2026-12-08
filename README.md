# fortransformer

A transformer inference engine written in 100% standard Fortran: a deeply crafted passion project built to honor seven decades of numerical Fortran with a modern take. Verified against llama.cpp, run on every CPU and GPU its compilers can target, and kept small enough to read end to end.

**Status: Release candidate (`1.0.0-rc1`): full CPU engine, reusable `fpm` library with examples, pure-Fortran Math/AI evaluation workbench, multi-core `do concurrent`, and pinned `llama.cpp` oracle verification across 9 real GGUF models (260K to 3.08B).** Built in 100% standard Fortran 2018 with zero external dependencies, zero C, and zero OpenMP pragmas in source: GGUF v3 LE/BE & multi-shard split loader/inspector with `quant_mix` and pure-Fortran SHA-256 (`info --sha256`), SentencePiece & Byte-level BPE tokenizers with QoL utilities (`tokenize --ids|--count|--decode|--vocab|--file`), auto-detected ChatML & Llama-3 templates (`--chat auto`, `--no-think`), **Llama, Qwen2, Qwen3 (QK-Norm), SmolLM3 (NoPE), and OLMo-2/3 (post-norm + SWA)** inference across `F32`, `F16`, `BF16`, `Q8_0`, `Q4_0`, `Q5_0`, `Q4_K`, `Q5_K`, and `Q6_K` weights with `F32`/`F16` KV cache (`--kv-f16`) and SHA-256-verified binary KV snapshots (`--save-kv`/`--load-kv`), T2/T0-verified optimized (`--opt`) and multi-core `do concurrent` (`--par`) kernels, K18 roofline & KL-divergence benchmark suite (`bench --compare`), pure-Fortran Math/AI workbench (`ppl`, `probs --logit-lens`, `embed`, `diff`, `doctor`), `xoshiro128**` RNG and K14 sampling (presence/frequency/repeat penalties, stop sequences, live token streaming, TTFT telemetry, multi-turn REPL `chat` with KV prefix reuse and `/help` `/stats` `/kv` `/reset` `/save`, `--plain`), and `<= 1 ulp` portable `exp` (`--deterministic`). Verified offline in CI (20 test suites, 52 audited files) and live against pinned `llama.cpp` `b13043` R2 across 9 real open-weight GGUFs (`stories260K` through Dec 2026 `Qwen3-1.7B` and 3.08B `SwitchXL-Think-SmolLM3-3B`) on both `gfortran 16.2.0` and LLVM `flang 23.1.7` (1 to 16 threads). GPU offload spikes (Wave 10: `#13`, `#14`, `#15`) and package publishing (`#35`) remain open; see [ROADMAP.md](ROADMAP.md), [docs/guide.md](docs/guide.md), [docs/parity.md](docs/parity.md), and [docs/benchmarks.md](docs/benchmarks.md).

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

In 1954 John Backus's group at IBM set out to let a scientist write a numerical procedure in "a concise language like that of mathematics" and still get a program as fast as one coded by hand. Most listeners did not believe it. The compiler took more than two years to finish, and its authors were astonished at what it did to their loops.

Within a generation Fortran's numerical community had its own habits: small kernels with a stated contract, shared openly. The BLAS were specified as Fortran subprograms in 1979, 1988 and 1990, and Netlib began in 1985 so that a researcher could fetch one routine instead of a tape-sized package.

That is the spirit this project borrows. Each kernel should read like its equation and agree with a reference. The compiler gets to be clever so the source does not have to be. A run should end with a plain printed result, including whether it matches the reference. The program should stay small, standard and free of dependencies, so one person can read it end to end, and so it still builds in twenty years.

Whether you punched Fortran decks in the 1950s, spent a career with BLAS, LAPACK or weather codes in the decades since, or are opening a `.f90` file for the very first time, the goal is the same: honor that lineage with creative, meticulous, modern standard Fortran.

The history, with sources and its limits, is in [docs/heritage.md](docs/heritage.md).

## Pitch

Fortran has had whole-array math, column-major arrays and no-alias-by-default function arguments since before anyone said "tensor". Those are the exact things an LLM forward pass is made of. So: how far can plain, modern, standard Fortran go at running current, useful open-weight models on every CPU and GPU its compilers can target, with nothing else in the product? This is a craft-first experiment: verify correctness up the parity ladder against llama.cpp, push standard Fortran 2018 as cleanly and creatively as we know how, and publish honest side-by-side numbers across compilers, CPU and GPU backends (including llama.cpp and peers such as llm.f90 where they load the same file). See [ROADMAP.md](ROADMAP.md).

The plan:

- read open-weight model files directly as raw binary (`access="stream"`), no helper library
- do the matmul, RoPE, RMSNorm and attention in modern Fortran
- write the tokenizer and the sampler in Fortran
- build with [fpm](https://fpm.fortran-lang.org/), which is itself written in Fortran
- benchmark honestly against llama.cpp, and against llm.f90 where it can run the same file, on the same machine

The engineering is meant to be serious even if the README is not. Correct first, then fast. The source should stay small enough to read end to end.

## The language rule

**Standard Fortran 2018 only. No C, no OpenMP, no libraries. Optional extras live in one module, off by default.**

What that means in practice:

- **The default build makes zero C calls.** `iso_c_binding`, `bind(c)` and any other C-library access are allowed only inside a single optional extras module that is behind a build flag and off by default. Nothing in `fpm build`, `fpm test` or `fpm run` with default settings touches it.
- **No OpenMP in the source.** No `!$omp` directives, no `use omp_lib`. Parallelism is standard `do concurrent` and coarrays only. Compile-only flags that make a compiler parallelize standard `do concurrent` are allowed, even when they are spelled with OpenMP (for example Flang's `-fopenmp -fdo-concurrent-to-openmp=host`), because the source stays standard Fortran. Each such flag is documented where it is used. If a compiler runs `do concurrent` on its own threading runtime, that runtime belongs to the compiler and is fine.
- **Model files are read with standard stream I/O into memory.** No `mmap`. Loading is slower than a memory-mapped loader and that is accepted: it keeps the default build pure Fortran.
- **No libraries, and every kernel is hand-written.** No fpm dependencies, no BLAS, no vendored code, no borrowed kernels. Flags and modules that route `matmul` to a library (`-fexternal-blas`, MKL linking, `use cutensorex`, `-cudalib`) are not used. The kernel-by-kernel plan is in [docs/math.md](docs/math.md).
- **The standard version is checked, not assumed.** Everything in the tree today (`newunit=`, `error stop`, `access="stream"`, BOZ constants as arguments of `int`) is Fortran 2008 or earlier and compiles with `gfortran -std=f2018`. Two things to know: `do concurrent` locality specifiers (`local`, `local_init`, `shared`, `default(none)`) are Fortran 2018 but need gfortran 15 or newer, and the `reduce` locality specifier is **Fortran 2023**, so it is not used. If a feature ever genuinely needs Fortran 2023, this rule gets amended in the open instead of quietly bent. Sources are in [docs/research.md](docs/research.md).

## Coding rules for hot paths

- Prefer `pure` and `elemental` procedures where the work allows it.
- Dummy arrays on tight loops are `contiguous`, with explicit `intent(in)`, `intent(out)` or `intent(inout)`, so the compiler can assume the arguments do not alias and can vectorize.
- Explicit kinds from `iso_fortran_env`. `implicit none` is already required by the manifest.

## Goals

- **100% Fortran in the product.** No C, C++, Rust, Python or CUDA source in `src/`, `app/` or `test/`. Reference tools used to check results may be anything, but they are never shipped or required to build or run.
- **fpm is the only build system.** `fpm build`, `fpm test`, `fpm run`. No CMake, no Makefile.
- **Parallelism with standard Fortran only.** `do concurrent` and coarrays. Measure both, publish the result, including where they lose.
- **Every supported CPU and GPU, from one unchanged source.** GPU support comes only from compile-only flags that offload standard `do concurrent`: no CUDA Fortran, no OpenACC or OpenMP directives, no C, no vendor library. If a compiler cannot offload the source as written, that row of the table says so and the source is not bent for it. See the support matrix below.
- **Zero dependencies.** No fpm dependencies in the manifest, no vendored code.
- **Private by construction.** The program never opens a network connection and has no telemetry, crash reporting or update check. Prompts and outputs stay on the machine.
- **Deep craft and honest numbers.** Build something fans of Fortran from any decade can admire: verified parity against llama.cpp first, creative and idiomatic standard Fortran 2018 kernels, and a published compiler-matrix table comparing our builds with llama.cpp and peers such as llm.f90 on real open-weight models (starting on a large-RAM CPU machine, then each GPU backend). See [ROADMAP.md](ROADMAP.md).
- **Correct before fast.** A build gets a speed number only after its greedy output matches the reference token for token, with every divergence accounted for. See the parity ladder in [ROADMAP.md](ROADMAP.md).
- **Honest benchmarks.** Same model file, same machine, same thread count, pinned llama.cpp build, spread reported, parity status printed next to every number. Method lives in the repo.
- **Readable.** Each kernel states the equation it computes and the reference function it must agree with. The engine lives in `src/` as an fpm library and the command line is one thin client of it.
- **Runs on more than one compiler.** gfortran first, then LLVM Flang and LFortran as they allow. The codebase is small, standard Fortran 2018 with zero dependencies, so it can serve as a real-world test case for compilers such as Flang and LFortran, and compiler bugs found get reported upstream.

## Non-goals

- Training or fine-tuning.
- Memory-mapped model loading, OpenMP in the source, or any C interop in the default build.
- Multi-node runs. They need an MPI-based coarray library, which breaks the no-libraries rule.
- Being a drop-in replacement for llama.cpp or any other engine.
- Supporting every architecture or every quantization format.
- A server, an HTTP API or a plugin system.
- Telemetry of any kind.
- Winning on a public LLM leaderboard, or chasing every new model on release day. Learning where modern Fortran shines (and where it hits real compiler or language limits) through rigorous parity checks and honest benchmarks is the point.

## Support matrix

Verified CPU rows were measured on an AMD Ryzen 9 5950X (Linux x86-64 WSL2) with unchanged standard Fortran 2018 source; full methodology, SHA-256 hashes, spread, KL divergence, and parity receipts live in [docs/benchmarks.md](docs/benchmarks.md) and [docs/parity.md](docs/parity.md). Unmeasured backend flags come from vendor documentation (see [docs/research.md](docs/research.md), section 8).

| Backend | Compiler | Flags (compile and link only) | Status |
|---|---|---|---|
| x86-64 CPU (single-core) | `gfortran 16.2.0`, `flang 23.1.7` | `-std=f2018 -O3 -funroll-loops` (gfortran) / `-O3` (Flang) | **verified** (up to `10.6x pp / 7.85x tg` vs scalar `llama.cpp` R2 on F32; `2.22x pp / 1.10x tg` on Q8_0; `1.29x tg` on Qwen3 Q4_K_M) |
| Multi-core CPU (`do concurrent`) | LLVM `flang 23.1.7` | `-O3 -fopenmp -fdo-concurrent-to-openmp=host` (zero pragmas in source) | **verified** (`1462.6 tg / 4621.7 pp` `stories15M-q8_0`, `111.9 tg / 394.7 pp` `SmolLM2-135M`, `19.8 tg` `Qwen3-0.6B-Q4_K_M`, `29.7 tg / 127.2 pp` `Qwen3-0.6B-Q8_0`) |
| Multi-core CPU (coarrays / other) | `gfortran 16.2.0`, `ifx`, `nvfortran` | `gfortran -fcoarray=lib -lcaf_shmem`; `ifx -parallel`; `nvfortran -stdpar=multicore` | spike harness tested (`-fcoarray=single`); `libcaf_shmem`/vendor CPUs pending host |
| ARM64 CPU (Apple M-series, Grace, Ampere) | `gfortran`, `nvfortran`, `flang` | `-O3 -mcpu=native` | planned |
| NVIDIA GPU (including DGX Spark GB10) | `nvfortran` | `-stdpar=gpu`, `-gpu=mem:managed` or `-gpu=mem:unified` | open spike ([#13](https://github.com/pueo-labs/fortransformer/issues/13)) |
| AMD GPU (Instinct, Strix Halo gfx1151) | `amdflang` | `-fopenmp -fdo-concurrent-to-openmp=device --offload-arch=<gfx>`, `HSA_XNACK=1` | open spike ([#14](https://github.com/pueo-labs/fortransformer/issues/14)) |
| Intel GPU | `ifx` | `-fiopenmp -fopenmp-targets=spir64 -fopenmp-target-do-concurrent` | open spike ([#15](https://github.com/pueo-labs/fortransformer/issues/15)) |
| gfortran GPU offload of `do concurrent` | `gfortran` | none in GCC 16 | not available |
| Apple GPU | none supported | not a goal until a supported compiler can build the engine | not planned |

## Measured highlights (Ryzen 9 5950X, pinned `llama.cpp` `b13043` R2 oracle)

All numbers below are quoted verbatim from [docs/benchmarks.md](docs/benchmarks.md) (`r = 5` reps, sample stdev `n - 1`, same `.gguf` file and machine, 100% standard Fortran 2018):

| Model (real open-weight GGUF) | Quant / Arch | `fortransformer` 1T (pp / tg tok/s) | `flang 23` 16T `do concurrent` (pp / tg tok/s) | `llama.cpp` R2 1T (pp / tg tok/s) | Parity vs `b13043` R2 |
|---|---|---:|---:|---:|---|
| `stories260K.gguf` | F32 Llama (8:4 GQA) | **43803.8 / 26909.4** (`gfortran`) | - | 4135.4 / 3429.0 | 48/48 exact (`KL=2.24e-13`) |
| `stories15M-q4_0.gguf` | Q4_0+Q8_0 Llama | **208.0 / 204.6** (`gfortran`) | **3835.7 / 1396.7** | 263.0 / 198.8 | 48/48 exact (T0) |
| `stories15M-q8_0.gguf` | Q8_0 Llama | **1649.2 / 351.7** (`gfortran`) | **4621.7 / 1462.6** (`24.6 GB/s`) | 742.8 / 318.8 | 48/48 exact (T0) |
| `smollm2-135m-instruct-q8_0.gguf` | Q8_0 Llama (9:3 GQA) | 27.4 / 27.2 (`gfortran`) | **394.7 / 111.9** (`57.3 / 16.3 GB/s`) | 49.6 / 40.2 | 32/32 exact (T0) |
| `qwen2.5-0.5b-instruct-q4_k_m.gguf` | Q4_K_M Qwen2 (mixed Q5_0/K-quant) | **7.8** / 3.1 (`gfortran`) | **45.0 / 23.3** (`17.7 / 9.2 GB/s`) | 4.43 / 4.00 | 100% exact (`ref == opt == par == R2`) |
| `Qwen3-0.6B-Q4_K_M.gguf` | Q4_K_M Qwen3 (QK-Norm, 16:8 GQA) | **9.7** / **4.0** (`gf` / `flang`) | **20.7 / 19.8** (`8.3 / 8.0 GB/s`) | 4.26 / 3.09 | 32/32 exact (`gfortran == flang 1T/16T == R2`) |
| `Qwen3-0.6B-Q8_0.gguf` | Q8_0 Qwen3 (QK-Norm, 16:8 GQA) | **20.3** / 6.3 (`gfortran`) | **127.2 / 29.7** (`82.0 / 19.2 GB/s`) | 11.84 / 8.79 | **32/32 exact** (`-fa off -ctk f32 -ctv f32`) |
| `Qwen3-1.7B-Q4_K_M.gguf` (Dec 2026) | Q4_K_M Qwen3 (2.03B, QK-Norm) | - | **8.1 / 9.8** (`9.0 / 10.9 GB/s`) | - | T3 verified (`pos=0` & `l0..5` exact; `PPL=26.18`) |
| `OLMo-2-0425-1B-Instruct-Q4_K_M.gguf` (AllenAI) | Q4_K_M OLMo-2 (1.48B, post-norm) | - | **9.2 / 10.9** (`7.7 / 9.1 GB/s`) | - | T3 verified (10/10 exact to tie; `SHA-256` 64/64) |
| `SwitchXL-Think-SmolLM3-3B.Q4_K_M.gguf` (Dec 2026) | Q4_K_M SmolLM3 (3.08B, NoPE) | - | **3.7 / 5.0** (`7.1 / 9.5 GB/s`) | - | **16/16 exact** vs R2 (`SHA-256` 64/64) |
| `OLMoE-1B-7B-0125-Instruct-Q4_K_M.gguf` (AllenAI) | Q4_K_M OLMoE (6.92B / 1.18B active, 64x8 MoE) | - | **8.9 / 8.9** (`6.7 GB/s` active) | - | **T3 tie PASS** (9/9 exact to `0.0158` tie; `SHA-256` 64/64) |

## Latest validation screenshots

Curated highlights (max 4 cards; vector SVGs rendered in pure Fortran 2018; see [docs/screenshots.md](docs/screenshots.md) for the complete wave-by-wave gallery):

![fortransformer Wave 6 and 7 F16/BF16 weights, F16 KV cache and K-quants](docs/screenshots/wave7-kquants.svg)

![fortransformer Wave 13 real open-weight GGUF parity and tokenizer conformance](docs/screenshots/wave13-real-models.svg)

![fortransformer Wave 13 K18 roofline, KL drift matrix and multi-core flang 23 scaling](docs/screenshots/wave13-bench-compare.svg)

![fortransformer Math/AI workbench logit lens, diff, ppl, embed and Dec 2026 SmolLM3-3B parity](docs/screenshots/phase-c-workbench.svg)

## Build

You need a Fortran compiler and [fpm](https://fpm.fortran-lang.org/) (v0.14.0 or newer recommended for parallel builds and manifest profiles). Development and CI target Linux with GCC 16.2 (`gfortran`) and fpm 0.14.0; the scaffold also builds with gfortran 14, while the parallel waves require gfortran 15 or newer for `do concurrent` locality specifiers (and gfortran 16 for native single-node coarrays). Windows builds work through standard Fortran stream I/O with LF line endings preserved in Git.

```
fpm build
fpm test
fpm run
```

CLI subcommands (all 100% offline, zero network calls):

```
fortransformer info [--split] [--sha256] [--json] <model.gguf>
fortransformer tokenize [--bos|--no-bos] [--special] [--ids|--count] [--file] <model.gguf> <text|file>
fortransformer tokenize --decode [--special] <model.gguf> <id1,id2,...>
fortransformer tokenize --vocab <model.gguf> <id|substring>
fortransformer run [--max-tokens N] [--ctx C] [--temp T] [--seed S] [--draft M] [--draft-k K] [--chat auto|chatml|llama3] [--no-think] [--stop S] [--presence-penalty P] [--frequency-penalty F] [--save-kv F] [--load-kv F] [--kv-f16] [--opt|--par] [--deterministic] [--plain|--json] <model.gguf> <prompt>
fortransformer chat [--chat auto|chatml|llama3] [--no-think] [--system MSG] [--ctx C] [--temp T] [--seed S] [--kv-f16] [--opt|--par] [--plain] <model.gguf>
fortransformer bench [--pp N] [--tg M] [--reps R] [--kv-f16] [--opt|--par|--compare] <model.gguf>
fortransformer ppl [--file PATH] [--stride N] [--ctx C] [--kv-f16] [--opt|--par] <model.gguf> [text]
fortransformer probs [--top-k K] [--logit-lens] [--chat auto|chatml|llama3] [--no-think] [--opt|--par] <model.gguf> <prompt>
fortransformer embed [--pooling last|mean] [--ctx C] [--opt|--par] <model.gguf> <text1> [text2 ...]
fortransformer diff [--ctx C] [--kv-f16] [--opt|--par] <modelA.gguf> <modelB.gguf> <prompt>
fortransformer attn [--layer L] [--head H] [--ctx C] [--kv-f16] [--opt|--par] <model.gguf> <prompt>
fortransformer agent [--max-steps N] [--max-tokens M] [--ctx C] [--no-think] [--temp T] [--seed S] [--kv-f16] [--opt|--par] [--json] <model.gguf> <goal>
fortransformer eval [--suite FILE] [--ctx C] [--max-tokens M] [--no-think] [--kv-f16] [--opt|--par] <model.gguf>
fortransformer doctor
```

Use as a reusable `fpm` library in another Fortran project (see [#35](https://github.com/pueo-labs/fortransformer/issues/35) for registry publishing):

```toml
[dependencies]
fortransformer = { git = "https://github.com/pueo-labs/fortransformer" }
```

## Documentation

- [ROADMAP.md](ROADMAP.md): waves of work from GGUF inspection through multi-core CPU, GPU offload and useful models.
- [docs/guide.md](docs/guide.md): complete users' guide, CLI & library cookbook, runnable examples, and equation-to-kernel guided tour.
- [docs/architecture.md](docs/architecture.md): module graph, library API, memory and error-handling contracts, fpm profiles, language-rule enforcement and coding standards.
- [docs/gguf.md](docs/gguf.md): GGUF v3 binary wire specification, big-endian detection rule, allocation bounds and Wave 1 inspector contract.
- [docs/parity.md](docs/parity.md): pinned llama.cpp oracle, fixture registry, parity ladder, tolerance classes and tie rule.
- [docs/math.md](docs/math.md): kernel-by-kernel equations, error bounds, reference semantics and standalone Fortran check programs.
- [docs/research.md](docs/research.md): prior art, December 2026 compiler status, verified llama.cpp numerics and backend flag table.
- [docs/heritage.md](docs/heritage.md): Fortran history and the engineering habits borrowed from it.
- [docs/benchmarks.md](docs/benchmarks.md): K18 benchmark methodology, CI baseline numbers, and CPU/coarray/GPU/oracle runbooks.
- [docs/screenshots.md](docs/screenshots.md): complete wave-by-wave CI validation screenshot gallery.

## License

Apache License 2.0. See [LICENSE](LICENSE).
