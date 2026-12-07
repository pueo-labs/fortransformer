# fortransformer

A transformer inference engine in 100% Fortran, built to be the best one: correct against llama.cpp, fast on CPU, and small enough to read end to end.

**Status: the code is still a scaffold.** It builds, it prints a banner, and it loads no models yet. The aim is the line above, and the path is in [ROADMAP.md](ROADMAP.md).

```
> be me
> 1957
> still doing your matmuls
> 69 years later
> still doing your matmuls
> now they are called "attention"
> mfw it is the same loop
```

## Why Fortran

In 1954 John Backus's group at IBM set out to let a scientist write a numerical procedure in "a concise language like that of mathematics" and still get a program as fast as one coded by hand. Most listeners did not believe it. The compiler took more than two years to finish, and its authors were astonished at what it did to their loops.

Within a generation Fortran's numerical community had its own habits: small kernels with a stated contract, shared openly. The BLAS were specified as Fortran subprograms in 1979, 1988 and 1990, and Netlib began in 1985 so that a researcher could fetch one routine instead of a tape-sized package.

That is the spirit this project borrows. Each kernel should read like its equation and agree with a reference. The compiler gets to be clever so the source does not have to be. A run should end with a plain printed result, including whether it matches the reference. The program should stay small, standard and free of dependencies, so one person can read it end to end, and so it still builds in twenty years.

The history, with sources and its limits, is in [docs/heritage.md](docs/heritage.md).

## Pitch

Fortran has had whole-array math, column-major arrays and no-alias-by-default function arguments since before anyone said "tensor". Those are the exact things an LLM forward pass is made of. So: how far can plain, modern, standard Fortran go at running current, useful open-weight models on a CPU, with nothing else in the product? The aim is to be the best pure-Fortran engine by a stated measure: parity with llama.cpp, and the highest tokens-per-second among pure-Fortran engines on the published compiler-matrix table, including llama.cpp and llm.f90, on a large-RAM CPU box. See [ROADMAP.md](ROADMAP.md).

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
- **No libraries.** No fpm dependencies, no BLAS, no vendored code.
- **The standard version is checked, not assumed.** Everything in the tree today (`newunit=`, `error stop`, `access="stream"`, BOZ constants as arguments of `int`) is Fortran 2008 or earlier and compiles with `gfortran -std=f2018`. Two things to know: `do concurrent` locality specifiers (`local`, `local_init`, `shared`, `default(none)`) are Fortran 2018 but need gfortran 15 or newer, and the `reduce` locality specifier is **Fortran 2023**, so it is not used. If a feature ever genuinely needs Fortran 2023, this rule gets amended in the open instead of quietly bent. Sources are in [docs/research.md](docs/research.md).

## Coding rules for hot paths

- Prefer `pure` and `elemental` procedures where the work allows it.
- Dummy arrays on tight loops are `contiguous`, with explicit `intent(in)`, `intent(out)` or `intent(inout)`, so the compiler can assume the arguments do not alias and can vectorize.
- Explicit kinds from `iso_fortran_env`. `implicit none` is already required by the manifest.

## Goals

- **100% Fortran in the product.** No C, C++, Rust, Python or CUDA source in `src/`, `app/` or `test/`. Reference tools used to check results may be anything, but they are never shipped or required to build or run.
- **fpm is the only build system.** `fpm build`, `fpm test`, `fpm run`. No CMake, no Makefile.
- **Parallelism with standard Fortran only.** `do concurrent` and coarrays. Measure both, publish the result, including where they lose.
- **Zero dependencies.** No fpm dependencies in the manifest, no vendored code.
- **Private by construction.** The program never opens a network connection and has no telemetry, crash reporting or update check. Prompts and outputs stay on the machine.
- **Be the best pure-Fortran engine, by a published measure.** Correct against llama.cpp, then the highest tokens-per-second among pure-Fortran engines on the compiler-matrix table (versus llama.cpp and llm.f90) for current, useful open-weight models on a large-RAM CPU box (a 192 GB machine is the design point). The ceiling and the waves that reach it are in [ROADMAP.md](ROADMAP.md).
- **Correct before fast.** A build gets a speed number only after its greedy output matches the reference token for token, with every divergence accounted for. See the parity ladder in [ROADMAP.md](ROADMAP.md).
- **Honest benchmarks.** Same model file, same machine, same thread count, pinned llama.cpp build, spread reported, parity status printed next to every number. Method lives in the repo.
- **Readable.** Each kernel states the equation it computes and the reference function it must agree with. The engine lives in `src/` as an fpm library and the command line is one thin client of it.
- **Runs on more than one compiler.** gfortran first, then LLVM Flang and LFortran as they allow. The codebase is small, standard Fortran 2018 with zero dependencies, so it can serve as a real-world test case for compilers such as Flang and LFortran, and compiler bugs found get reported upstream.

## Non-goals

- GPU support, including `do concurrent` offload.
- Training or fine-tuning.
- Memory-mapped model loading, OpenMP in the source, or any C interop in the default build.
- Multi-node runs. They need an MPI-based coarray library, which breaks the no-libraries rule.
- Being a drop-in replacement for llama.cpp or any other engine.
- Supporting every architecture or every quantization format.
- A server, an HTTP API or a plugin system.
- Telemetry of any kind.
- Chasing a public LLM leaderboard, or every new model on release day. "Best" is defined in [ROADMAP.md](ROADMAP.md): parity plus the published compiler-matrix table versus llama.cpp and llm.f90. Learning where the language is strong is part of that measurement, not a substitute for it.

## Build

You need a Fortran compiler and fpm. The scaffold builds with gfortran 14. The parallel waves will need gfortran 15 or newer for `do concurrent` locality specifiers; the exact floor is an open item in [ROADMAP.md](ROADMAP.md).

```
fpm build
fpm test
fpm run
```

## Prior art

Other people have already put LLM inference into Fortran. What exists, and how this project is meant to differ, is written up with sources in [docs/research.md](docs/research.md).

## Heritage

The Fortran history this project borrows from, with sources, and what each part means for the code, is in [docs/heritage.md](docs/heritage.md).

## License

Apache License 2.0. See [LICENSE](LICENSE).
