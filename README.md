# fortransformer

A transformer inference engine written in 100% standard Fortran: a deeply crafted passion project built to honor seven decades of numerical Fortran with a modern take. Verified against llama.cpp, run on every CPU and GPU its compilers can target, and kept small enough to read end to end.

**Status: Release candidate (`1.0.0-rc1`): full offline engine, library and verification suite complete.** All core waves (Waves 1 through 9, 11, and 12, plus Wave 10/13 offload and library harnesses) are implemented and verified in 100% standard Fortran 2018 with zero external dependencies: GGUF v3 LE/BE & split inspector (`info`), UTF-8, SentencePiece & Byte-level BPE tokenizers (`tokenize`), ChatML & Llama-3 templates, Llama & Qwen2 inference across `F32`, `F16`, `BF16`, `Q8_0`, `Q4_0`, `Q4_K`, `Q5_K`, and `Q6_K` weights with `F32` or `F16` KV cache (`--kv-f16`), T2-verified single-core optimized kernels (`--opt`), deterministic `do concurrent` multi-core and GPU-coalesced kernels (`--par`), K18 benchmark & STREAM bandwidth probe (`bench`), `xoshiro128**` RNG and K14 sampling (`run`, interactive `chat`, `--plain` screen-reader mode), and engine-owned `<= 1 ulp` portable `exp` (`--deterministic`). Every commit passes strict `-std=f2018 -Wall -Wextra -Werror`, static language-rule checks, out-of-tree `fpm` library consumer qualification, and `0` array-temporary warnings. Hardware oracle and GPU benchmark runs remain open for target Linux/GPU boxes; see [ROADMAP.md](ROADMAP.md) and [docs/benchmarks.md](docs/benchmarks.md).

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

Nothing below is implemented or measured yet. The flags come from each vendor's documentation as read on 6 December 2026, and they are starting points for per-backend spikes in [ROADMAP.md](ROADMAP.md), not claims. Sources and caveats are in [docs/research.md](docs/research.md), section 8.

| Backend | Compiler | Flags (compile and link only) | Status |
|---|---|---|---|
| x86-64 CPU (AVX2, AVX-512) | gfortran, ifx, nvfortran, Flang | `-O3`, plus `-march=native` or an `x86-64-v3`/`x86-64-v4` level; vendor equivalents | planned |
| ARM64 CPU (Apple M-series, Grace, Ampere) | gfortran, nvfortran, Flang | `-O3 -mcpu=native` (or `-mcpu=neoverse-v2` for Grace) | planned |
| Multi-core CPU | gfortran, ifx, nvfortran, Flang | per compiler, see the Wave 9 spike: for example ifx `-parallel`, nvfortran `-stdpar=multicore`, Flang `-fopenmp -fdo-concurrent-to-openmp=host` | planned |
| NVIDIA GPU (including DGX Spark GB10) | nvfortran | `-stdpar=gpu`, optional `-gpu=ccXY`, `-gpu=mem:managed` or `-gpu=mem:unified` | planned |
| AMD GPU (Instinct, and Strix Halo gfx1151 if it works) | amdflang (AMD pre-production Flang drops) | `-fopenmp -fdo-concurrent-to-openmp=device --offload-arch=<gfx>`, `HSA_XNACK=1` at run time for unified memory | planned, unverified |
| Intel GPU | ifx (2026.2) | `-fiopenmp -fopenmp-targets=spir64 -fopenmp-target-do-concurrent` | planned, unverified |
| gfortran GPU offload of `do concurrent` | gfortran | none in GCC 16; a patch series proposing one was posted in November 2026 | not available |
| Apple GPU | none supported; LFortran has an experimental `--gpu=metal` | not a goal until a supported compiler can build the engine | not planned |

## Latest validation screenshots

Highlights captured from CI runs on GCC 16.2.0 and fpm 0.14.0 (vector terminal cards; see [docs/screenshots.md](docs/screenshots.md) for the complete wave-by-wave gallery):

![fortransformer Wave 1 GGUF v3 inspector output](docs/screenshots/wave1-gguf-info.svg)

![fortransformer Wave 6 and 7 F16/BF16 weights, F16 KV cache and K-quants](docs/screenshots/wave7-kquants.svg)

![fortransformer Wave 8 T2-verified optimized kernels and K18 benchmark receipt](docs/screenshots/wave8-opt-bench.svg)

![fortransformer Waves 9, 11 and 12 parallelism, sampling and reproducibility checks](docs/screenshots/wave12-repro-full.svg)

## Build

You need a Fortran compiler and [fpm](https://fpm.fortran-lang.org/) (v0.14.0 or newer recommended for parallel builds and manifest profiles). Development and CI target Linux with GCC 16.2 (`gfortran`) and fpm 0.14.0; the scaffold also builds with gfortran 14, while the parallel waves require gfortran 15 or newer for `do concurrent` locality specifiers (and gfortran 16 for native single-node coarrays). Windows builds work through standard Fortran stream I/O with LF line endings preserved in Git.

```
fpm build
fpm test
fpm run
```

CLI subcommands (all 100% offline, zero network calls):

```
fortransformer info [--split] <model.gguf>
fortransformer tokenize [--no-bos] [--special] <model.gguf> <text>
fortransformer run [--max-tokens N] [--temp T] [--seed S] [--kv-f16] [--opt|--par] [--deterministic] [--plain] <model.gguf> <prompt>
fortransformer chat [--chat chatml|llama3] [--system MSG] [--temp T] [--seed S] [--plain] <model.gguf>
fortransformer bench [--pp N] [--tg M] [--reps R] [--kv-f16] [--opt|--par] <model.gguf>
```

## Documentation

- [ROADMAP.md](ROADMAP.md): waves of work from GGUF inspection through multi-core CPU, GPU offload and useful models.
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
