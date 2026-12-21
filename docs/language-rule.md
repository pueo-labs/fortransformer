# The language rule

**Standard Fortran 2018 only. No C, no OpenMP, no external libraries.**

- **Zero C interop in the default build.** No `iso_c_binding`, no `bind(c)`, no `mmap`. GGUF and Safetensors files are read with standard Fortran `access="stream"` I/O.
- **No OpenMP or OpenACC directives in source.** No `!$omp`, no `!$acc`, no `use omp_lib`. Parallelism uses standard `do concurrent` and coarrays only; compile-only flags that map `do concurrent` to threads or GPUs are allowed because the source stays 100% standard Fortran.
- **Zero external dependencies and hand-written kernels.** Zero `[dependencies]` in `fpm.toml`, no BLAS/MKL/cuBLAS, and no `matmul`, `dot_product`, or `sum` in reference-path kernels. Enforced automatically on every commit by [test/test_language_rule.f90](../test/test_language_rule.f90).
- **Private and offline by construction.** Zero sockets, zero network calls, zero telemetry, zero committed model weights.
