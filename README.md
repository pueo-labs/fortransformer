# fortransformer

A tiny transformer inference engine in 100% Fortran.

**Status: early idea.** It builds, it prints a banner, and it loads no models yet. See [ROADMAP.md](ROADMAP.md).

```
> be me
> 1957
> still doing your matmuls
> 69 years later
> still doing your matmuls
> now they are called "attention"
> mfw it is the same loop
```

## Pitch

Fortran has had whole-array math, column-major arrays and no-alias-by-default function arguments since before anyone said "tensor". Those are the exact things an LLM forward pass is made of. So: how far can plain, modern, standard Fortran go at running an open-weight language model on a CPU, with nothing else in the product?

The plan:

- read open-weight model files directly as raw binary (`access="stream"`), no helper library
- do the matmul, RoPE, RMSNorm and attention in modern Fortran
- write the tokenizer and the sampler in Fortran
- build with [fpm](https://fpm.fortran-lang.org/), which is itself written in Fortran
- benchmark honestly against llama.cpp on the same machine with the same model file

The engineering is meant to be serious even if the README is not. Fast, small, readable, correct first.

## Goals

- **100% Fortran in the product.** No C, C++, Rust, Python or CUDA source in `src/`, `app/` or `test/`. Reference tools used to check results may be anything, but they are never shipped or required to build or run.
- **fpm is the only build system.** `fpm build`, `fpm test`, `fpm run`. No CMake, no Makefile.
- **Standard Fortran for parallelism.** `do concurrent` and coarrays before compiler-specific directives. Directives only if measurement says the standard route loses.
- **Zero dependencies.** No fpm dependencies in the manifest, no vendored code.
- **Private by construction.** The program never opens a network connection and has no telemetry, crash reporting or update check. Prompts and outputs stay on the machine.
- **Correct before fast.** Greedy output is compared token for token against a reference before any speed number is published.
- **Honest benchmarks.** Same model file, same machine, same thread count, pinned llama.cpp build, spread reported. Method lives in the repo.
- **Runs on more than one compiler.** gfortran first, then LLVM Flang and LFortran as they allow.

## Non-goals

- GPU support.
- Training or fine-tuning.
- Being a drop-in replacement for llama.cpp or any other engine.
- Supporting every architecture or every quantization format.
- A server, an HTTP API or a plugin system.
- Telemetry of any kind.
- Winning on a leaderboard. Learning where the language is strong is the point.

## Build

You need a Fortran compiler (gfortran 14 or newer is what this is developed against) and fpm.

```
fpm build
fpm test
fpm run
```

## Prior art

Other people have already put LLM inference into Fortran. What exists, and how this project is meant to differ, is written up with sources in [docs/research.md](docs/research.md).

## License

Apache License 2.0. See [LICENSE](LICENSE).
