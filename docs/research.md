# Research notes

Updated 14 December 2026. See [local decision heads](decisions.md#related-systems) for Jev, related projects and the paired trial. The [three-runtime trial](runtime-trial.md) measures prefix reuse, incorrect tool choices and longer generation. [The CPU comparison and numerical tool experiment](inference-comparison.md) separate local observations from published results.

## 1. Prior art: LLM inference in Fortran

| Project | What it is | State (from its GitHub page) | Source |
|---|---|---|---|
| **qwen3.8-27B** | MLX 8-bit model, including a plain Fortran `do concurrent` backend compiled by LFortran for CUDA. | The authors report 119.0 tokens/s median decode on H200 NVL versus 120.5 for their CUDA backend. Different model, format and hardware. No local reproduction. | [Project and measurements](https://github.com/certik/qwen3.8-27B) |
| **FortInfer** (thirawat27) | "A modern LLM inference engine written from scratch in Fortran 2023." Runs GGUF files. CPU via OpenMP, NVIDIA GPU via the CUDA driver API with hand-written tensor-core kernels. Many quantization types, several architectures, tokenizers, chat templates, forward-only LoRA training, a C API. | Created 2 December 2026, last push 3 December 2026, GPL-3.0. Reports its own benchmarks against llama.cpp on a laptop RTX 4050 and a Ryzen 7 8845HS. | https://github.com/thirawat27/FortInfer |
| **llm.f90** (rbitr, formerly llama2.f90) | "Hackable large language model inference in pure Fortran." Its README claims a ~100 KB executable, zero external dependencies, and GGUF loading. It reports single-thread F32 speed on par with llama.cpp, tested on one Intel machine with a 1.1B TinyLlama-openhermes F32 file. That number was not reproduced here. A side branch reports 7.3 tok/s against llama.cpp's 7.4, but that branch calls a C SIMD routine, which its README says is "not actually pure Fortran". The `master` branch is single-core only. | MIT, last push 30 May 2024, about 68 stars. Built with a Makefile. | https://github.com/rbitr/llm.f90 |
| **ferrite** (rbitr) | "Simple, lightweight transformers in Fortran", the sibling of llm.f90. | MIT, last push 17 November 2023. | https://github.com/rbitr/ferrite |
| **llama2.f90** (certik) | Toy LLaMA2 in a single Fortran file, based on Karpathy's llama2.c (code circa July 2023), TinyStories checkpoint. | MIT, last push 7 September 2023. | https://github.com/certik/llama2.f90 |
| **fastGPT** (certik) | GPT-2 in Fortran, small and readable, greedy decoding only, model converted to GGUF by a Python script. Its matmul is either native Fortran or a C shim over the macOS Accelerate framework. | MIT, last push 14 February 2026. | https://github.com/certik/fastGPT |
| **Fiats** (Berkeley Lab, formerly Inference-Engine) | Deep-learning library for HPC in modern Fortran. Most procedures are `pure`, so inference can run inside `do concurrent`. Feed-forward networks, no transformers. Its README runs the parallel example with `-fopenmp -fdo-concurrent-to-openmp=host`. | Last push 29 November 2026, license listed as "NOASSERTION" by GitHub. Has two fpm dependencies. | https://github.com/BerkeleyLab/fiats |
| **FTorch** | Calls PyTorch models from Fortran through LibTorch; used for ML parts of climate models. Needs LibTorch at build and run time. | JOSS 2025. | https://www.theoj.org/joss-papers/joss.07602/10.21105.joss.07602.pdf |
| **neural-fortran** (modern-fortran) | "A parallel framework for deep learning": dense, convolutional and other layers, training and inference, uses coarrays for parallelism. Not an LLM engine. | MIT, last push 30 October 2026, about 480 stars. | https://github.com/modern-fortran/neural-fortran |
| llama2.c (Karpathy) | The C reference many Fortran ports start from. Not Fortran. | n/a | https://github.com/karpathy/llama2.c |

The search included Fortran, GGUF, Qwen, transformer inference and compiler offload across GitHub and the public web. This is a sample of public work. It cannot establish priority or an absolute ranking.

### What this means for this project

Several other engines implement inference in Fortran. Here are the questions this project investigates.

1. **A parity ladder.** Track tokenization, intermediate activations, logits, KL divergence and greedy decisions, including numerical ties.
2. **The no-C rule, including the build and the fast path.** FortInfer's tree contains a CUDA C++ source file (`gpu/kernels.cu`), a C API, and CMake, make and PowerShell build paths next to its fpm manifest. llm.f90 builds with a Makefile and its fast branch calls C. Here the default build is standard Fortran only, and fpm is the only build system. **Unverified:** whether FortInfer's `.cu` file is needed to build the shipped binary or only to regenerate embedded PTX. Its README says the binary has "no CUDA runtime".
3. **A published compiler matrix.** The same GGUF, on the same machine, for gfortran, Flang, and ifx or nvfortran when they are available, compared with llama.cpp, with parity status on every row. That is something the existing projects do not appear to emphasize (**unverified**).
4. **Standard-language parallelism as the research question.** FortInfer uses OpenMP for the CPU, and Fiats' parallel example is also built with OpenMP-spelled flags. This project uses only `do concurrent` and coarrays in the source (compile-only flags that parallelize them are allowed) and measures what that costs. Compiler status makes this a real experiment rather than a foregone conclusion (see section 2).
5. **Readable, privacy-first, one source for every backend.** CPU and GPU from the same standard-Fortran source (GPU only through compile-only flags, section 8), no C API, no training. The source stays small enough that one person can read it end to end, with a hard rule of no network access and no telemetry. The spirit is deep craft and a modern take on Fortran that honors its history: verified up the parity ladder, creatively engineered, and honestly measured across compilers and backends.
6. **Embedding in numerical programs.** Keep arrays local, measure prefix reuse and check the selected operation independently from its arithmetic.

Things this project will **not** claim as new: parsing GGUF in Fortran, a Fortran BPE tokenizer, a Fortran sampler, or being close to llama.cpp on CPU. FortInfer already ships an NVIDIA GPU path; what this project adds is the same source on several vendors' GPUs through compiler flags only. llm.f90 in particular has already claimed single-thread F32 speed on par with llama.cpp.

## 2. Modern Fortran: language and compiler status

### The standard

- Fortran 2023 is ISO/IEC 1539-1:2023. The final standard is paywalled; the last public working draft is J3/23-007r1 (13 June 2023): https://j3-fortran.org/doc/year/23/23-007r1.pdf. The ISO catalogue page is https://www.iso.org/standard/82170.html. The standards committee's site is https://wg5-fortran.org/.
- **Stream access.** The OPEN statement's `ACCESS=` specifier takes `SEQUENTIAL`, `DIRECT` or `STREAM` (clause 12.5.6.3 of the draft). A file opened for unformatted stream access is read and written in file storage units with no record markers, and `POS=` positions the transfer (clause 12, "File connection"). That is the standard way to read a GGUF file as raw bytes. The standard has **no memory-mapping**, so loading means reading into arrays; this project deliberately does not call the C library's `mmap` in the default build. Byte order is not controlled by the standard (`CONVERT=` is a vendor extension and is not used), so byte order is handled in the program. **Unverified:** how fast a multi-gigabyte stream read is across compilers.
- **`do concurrent`.** Fortran 2018 added locality specifiers (`local`, `local_init`, `shared`, `default(none)`). The `REDUCE` locality specifier is new in **Fortran 2023**: the draft's Introduction lists it under "Execution control" as an extension to Fortran 2018. This project therefore does not use `reduce`; threads partition output rows and never an inner sum. The standard only says iterations may run in any order. Whether they run in parallel is up to the compiler.
- **Coarrays and `co_*` collectives** are in the language since Fortran 2008 and 2018.
- **Array intrinsics.** `matmul`, `dot_product`, `sum` and whole-array expressions are standard (the `reduce` intrinsic function is Fortran 2018, a different thing from the 2023 `do concurrent` locality specifier). Hand-written reference and optimized loops (`ft_kernels_ref`, `ft_kernels_opt`, `ft_kernels_par`) are used throughout the engine; `matmul`, `dot_product`, and `sum` are excluded from `ft_kernels_ref` and enforced by `test/test_language_rule.f90`.

### gfortran (GNU Fortran)

- Manual: https://gcc.gnu.org/onlinedocs/gfortran/. Status pages exist for Fortran 2008 and 2018: https://gcc.gnu.org/onlinedocs/gfortran/Fortran-2018-status.html. The manual has no Fortran 2023 status page.
- Latest stable release as of December 2026: **GCC 16.2** (7 August 2026, bug-fix release on **GCC 16.1** from 30 April 2026). According to the GCC 16 release notes and compiler-update summaries, gfortran 16 added native shared-memory multithreaded coarrays on a single node plus Fortran 2018 `TEAM` support, the Fortran 2018 `import` extensions, `reduce` and `generic`, the Fortran 2023 trigonometric functions (such as `sinpi`), the `split` intrinsic, and an optional lower bound for `c_f_pointer`: https://degenerateconic.com/fortran-compiler-updates-2026.html. Release notes: https://gcc.gnu.org/gcc-16/changes.html.
- The GCC 15 release notes say "Fortran 2018 and 2023 locality specifiers to do concurrent are now supported" and add `-funsigned`, an experimental unsigned integer type that follows J3/24-116, a proposal that is not part of Fortran 2023 (https://gcc.gnu.org/gcc-15/changes.html). Tested on 6 December 2026: gfortran 14.2 rejects `do concurrent (i = 1:10) local(t)` with a syntax error under `-std=f2018`, and rejects `reduce(+:s)` under both `-std=f2018` and `-std=f2023`. `-funsigned` is not used, because the language rule says standard only.
- Practical consequence: coarrays on a single machine no longer need an external library like OpenCoarrays from GCC 16 onward. CI runs the official `gcc:latest` container (GCC 16.x). The project started on gfortran 14.2, but the target development toolchain for December 2026 is gfortran 16.2 (with gfortran 15+ as the floor once `do concurrent` locality specifiers enter Wave 9).
- Coarray programming notes: https://gcc.gnu.org/onlinedocs/gfortran/Coarray-Programming.html.
- **Single observation, not a benchmark.** On gfortran 14.2 (8 cores), a `do concurrent` matrix-vector loop whose body is a call to the `dot_product` intrinsic was not parallelized by `-O3` alone or by `-O3 -ftree-parallelize-loops=4` (no parallelization in `-fopt-info-optimized`, no libgomp linked, no speedup). The same loop written with an explicit inner `do` loop and `-ffast-math` was parallelized by `-ftree-parallelize-loops=4` (`-fopt-info-all` reported "parallelizing outer loop"), linked `libgomp`, but the wall-clock change was small (0.257 s serial versus 0.224 s for an 8192 by 8192 F32 matrix that is mostly memory bound). The documented flag description says it "generates `#pragma omp parallel`" internally (https://gcc.gnu.org/onlinedocs/gcc/Optimize-Options.html). That is the compiler's own runtime and fits the language rule. Wave 9 (see [docs/benchmarks.md](benchmarks.md)) evaluated multi-core `do concurrent` under LLVM Flang 23.1.7 (`-fopenmp -fdo-concurrent-to-openmp=host`) and GCC 16 coarrays (`docs/spikes/coarray_tp_spike.f90`).
- Host `do concurrent` parallelism is not automatic on the compilers checked. ifx documents that `-parallel` together with `-O2` or `-O3` is required, and that the default is off; the compiler then inserts an OpenMP `PARALLEL DO` (https://www.intel.com/content/www/us/en/docs/fortran-compiler/developer-guide-reference/2025-0/parallel-qparallel.html). nvfortran requires `-stdpar=multicore` for CPU threads; bare `-stdpar` targets a GPU, which is a non-goal (https://docs.nvidia.com/hpc-sdk/compilers/hpc-compilers-user-guide/). Flang requires `-fopenmp -fdo-concurrent-to-openmp=host` (see below). None of these is "no flag needed."

### LLVM Flang

- Latest stable release as of December 2026: **LLVM 23.1.7** (early December 2026, maintenance release on **LLVM 23.1.0** from August 2026).
- Support table: https://flang.llvm.org/docs/FortranStandardsSupport.html. LLVM 23 lists most Fortran 2023 items as implemented or partial, aligns global/allocatable/pointer arrays to 64 bytes in its runtime allocator, deprecated `-Wopen-mp`/`-Wopen-acc` in favor of `-Wopenmp`/`-Wopenacc`, and added initial experimental multi-image coarray support via PRIF (non-allocatable `SAVE` coarrays and query intrinsics `ucobound`, `lcobound`, `coshape`, `image_index`). Parameterized derived types with length parameters and full coarray support remain incomplete.
- `do concurrent` can be mapped to OpenMP threads with `-fopenmp -fdo-concurrent-to-openmp=host`: https://flang.llvm.org/docs/DoConcurrentConversionToOpenMP.html. Support for the `local` specifier and partial `reduce` landed in LLVM 22 and continues in LLVM 23; on CPU, `do concurrent` and OpenMP gave "very similar acceleration" on the FIATS inference and training codes.
- The flag is spelled with `-fopenmp`. It is a compile-only mapping and the source stays standard Fortran, so the project owner has decided it is allowed under the language rule (6 December 2026). It is not used in the default build; it is verified in CI and in Wave 9 / Wave 15 benchmarks ([docs/benchmarks.md](benchmarks.md)), scaling cleanly up to 16 cores on `flang 23.1.7` with zero directives in source.
- Consequence: on Flang, `do concurrent` is the primary parallel path, while experimental PRIF coarrays can be re-evaluated in Wave 9 as LLVM 23+ matures. On gfortran 16.2, native shared-memory coarrays are built in. Testing both on both is the point of Wave 9.

### LFortran

- Tested [v0.70.0](https://github.com/lfortran/lfortran/releases) on Gorgon Halo. [HIP probe and full build blocker](inference-comparison.md#gpu-compiler-experiment).
- User guide: https://docs.lfortran.org/en/usage/. It describes itself as alpha. It documents partial Fortran 2023 support through `--std=f23`, including conditional expressions and conditional arguments. Releases: https://github.com/lfortran/lfortran/releases.
- Consequence: treat it as a stretch target. Success there means a note in the roadmap, not a blocker.

### fpm (Fortran package manager)

- Site: https://fpm.fortran-lang.org/. Manifest reference: https://fpm.fortran-lang.org/spec/manifest.html.
- The latest release at the time of writing is v0.14.0 (20 November 2026). Its release notes mention parallel builds via `--jobs`, better incremental builds, LLVM Flang jobs in its own CI, and Linux ARM64 and self-contained macOS binaries: https://fpm.fortran-lang.org/news.html and https://github.com/fortran-lang/fpm/releases.
- The 0.13.0 release (17 February 2026) introduced features and profiles for conditional compilation and compiler-specific settings, which is how per-compiler flags would be handled here.
- Registry: https://fpm.fortran-lang.org/registry/index.html. Publishing is permanent and needs a namespace, a semver version and an SPDX license. Registry publication and release packaging are tracked in Issue [#35](https://github.com/pueo-labs/fortransformer/issues/35). The repository license is Apache-2.0.
- fpm itself is written in Fortran, which keeps the "100% Fortran" claim honest for the build tool.

### Best-practice sources used

- Fortran best practices, community guide: https://fortran-lang.org/learn/best_practices/
- Fortran standard library, for reference only (it is **not** a dependency): https://github.com/fortran-lang/stdlib
- Fortran discourse for compiler questions: https://fortran-lang.discourse.group/

Rules adopted from these across the codebase: `implicit none` everywhere with implicit typing and implicit externals disabled in the manifest, modules for everything, `pure` and `elemental` where possible, `contiguous` and explicit `intent` on hot-path array arguments so the compiler can assume no aliasing and vectorize, explicit kinds from `iso_fortran_env`, structured `ft_status_t` returns in `src/` (never `error stop` in library modules), and `error stop` only in test programs.

## 3. Formats and the reference to measure against

- **GGUF** is the file format: https://github.com/ggml-org/ggml/blob/master/docs/gguf.md. It is a single binary file with a header, metadata key/value pairs and a tensor table, followed by aligned tensor data. This is the first input format because it carries the vocabulary and hyperparameters in the same file.
- **Safetensors**, a possible second format only: https://huggingface.co/docs/safetensors/index. Do not assume it has the same axis order as GGUF (see below).
- **llama.cpp as the speed and correctness reference.** For method ideas, its `llama-bench` tool is documented at https://github.com/ggml-org/llama.cpp/blob/master/tools/llama-bench/README.md, and its community performance thread for Apple silicon is https://github.com/ggml-org/llama.cpp/discussions/4167. Those community numbers are not comparable to a run on other hardware; this project will only publish ratios from runs it makes itself on one machine, never copy numbers from other people's machines.

### GGUF tensor layout, and why a transpose is not needed

Verified at llama.cpp commit `6606b17dd38199a6320ea788536ab14007ebe60c` (tag `b13043`). A common mistake is to treat GGUF weights as row-major matrices that must be transposed into Fortran's column-major order. That is not how GGUF is laid out.

- In ggml, `ne[0]` is the contiguous dimension: `nb[0]` is the element (or block) size, and `nb[i] = nb[i-1] * ne[i-1]` (`ggml/include/ggml.h` lines 526 to 529).
- The GGUF loader writes the file's `dimensions` array straight into `ne[j]`, first dimension first (`ggml/src/gguf.cpp` lines 668 to 679). Strides are then rebuilt from those `ne` values (same file, lines 754 to 756). When writing, the C code emits `ne[j]` in the same order (lines 1543 to 1547).
- The Python writer does the opposite of a NumPy shape: it stores `ti.shape[n_dims - 1 - j]` (`gguf-py/gguf/gguf_writer.py` lines 269 to 272), so the file lists the C-contiguous (last) NumPy axis first. The Python reader reverses the file dimensions again to rebuild a NumPy array (`gguf-py/gguf/gguf_reader.py` line 359).
- So a weight used as `y = W x` with PyTorch shape `[n_out, n_in]` is stored in GGUF as `dimensions = [n_in, n_out]`. In Fortran, declare it `W(n_in, n_out)` and sum over `i = 1, n_in` of `W(i, j) * x(i)` for each output `j`. The inner product walks contiguous memory. Do not transpose the bytes on load. (In the reference path this is a hand-written sequential loop with explicit parentheses, not the `dot_product` intrinsic; see [docs/math.md](math.md).)
- This matches `ggml_mul_mat`: "A: k columns, n rows => [..., n, k]" with `ne[0] = k` (`ggml/include/ggml.h` lines 1318 to 1324).

Safetensors is a possible later format only. Typical framework tensors in that format are C-contiguous (last index fastest). If it is ever added, it needs its own mapping; that must not be applied to GGUF.

## 4. Open questions to test early

1. How much slower is startup with a plain stream read of a large GGUF than with llama.cpp's memory-mapped loading? This is a measurement to publish; it is not a reason to add `mmap`.
2. Does the compiler's `matmul` intrinsic get close to a hand-written blocked matvec for the shapes a decoder needs?
3. Does `do concurrent` run on several threads at all under gfortran 15 and 16 and Flang, with which flags, and how does it scale on decode, where the work per thread is small?
4. Do native coarrays in gfortran 16 beat `do concurrent` on one machine, or is it a wash?
5. Which `-O` and `-march` flags are safe for bit-identical greedy output? `-ffast-math` changes results and belongs only in a labeled speed-only row, never in the reference or parity build.
6. What does the single-file quantized-block layout look like as Fortran derived types, without storing weights in a form llama.cpp could not read?

## 5. The language rule and what it costs

The rule (see the README): standard Fortran 2018 only, no C, no OpenMP in the source, no libraries, optional extras in one module that is off by default. Enforced automatically on every CI run by `test/test_language_rule.f90` across all 79 source, CLI, example, and test files:

- `iso_c_binding`, `bind(c)`, `mmap`, `omp_lib`, and OpenMP/OpenACC directives: none in `src/`, `app/` or `test/`. No OpenMP-spelled compiler flags in `fpm.toml` (only used on labeled `flang` compile-only `do concurrent` host runs in CI and benchmarks).
- `fpm test --profile strict` (`gfortran 16.2.0 -std=f2018 -Wall -Wextra -Werror=...`) and `fpm build --profile reference` (`-ffp-contract=off`): zero diagnostics, zero `-Warray-temporaries` warnings. Nothing in the tree requires Fortran 2023.
- What the rule closes off, and the plan:
  - **SIMD directives.** `!$omp simd` is OpenMP. Vectorization relies on simple loops and the compiler's vectorizer, with its report read each time (`-fopt-info-vec-missed` on gfortran).
  - **Fast loading by `mmap`.** Not available. Startup cost is measured and reported.
  - **Multi-node runs.** Multi-node coarrays need an external library (OpenCoarrays over MPI), so they are out of scope. Single-machine coarrays use gfortran 16's native shared-memory implementation, or whatever each compiler provides.
  - **Terminal graphics.** Standard formatted writes support text, ANSI color and standalone [SVG output](guide.md#lava).
  - **GPU offload through `do concurrent`.** Only by compile-only flags, never directives, CUDA Fortran or C. Which compilers can do it, and the design constraints that follow, are in section 8.
  - **Fortran 2023 `reduce` on `do concurrent`.** Not used. Row-partitioned loops need no reduction clause.
- `ieee_fma` is in the 2023 draft's `ieee_arithmetic` module and is not listed among its new features (so it predates 2023). Whether each compiler implements it, and whether contraction can be controlled without vendor flags, is untested (Wave 12).

## 6. llama.cpp numerics, verified at a pinned commit

Read on 6 December 2026 in a checkout of https://github.com/ggml-org/llama.cpp at commit `6606b17dd38199a6320ea788536ab14007ebe60c` (tag `b13043`, committed 7 December 2026 05:05 +0100). llama.cpp changes weekly, so these are facts about that commit only, and the parity work pins its own commit. File paths below are for that commit.

| Fact | Where |
|---|---|
| RMSNorm squares each element in float, widens the product to `ggml_float` (double), accumulates in double, divides by the element count into a float `mean`, then `scale = 1.0f/sqrtf(mean + eps)`. | `ggml/src/ggml-cpu/ops.cpp` lines 4263 to 4267 |
| RoPE builds its angles iteratively: `theta_scale = powf(freq_base, -2.0f/n_dims)` and `theta *= theta_scale` per pair, not one `pow` per pair. | `ops.cpp` lines 6347 and 6503 |
| The softmax vector kernel accumulates its sum in `ggml_float`. | `ggml/src/ggml-cpu/vec.cpp` line 704 |
| The KV cache defaults to F16 for both K and V, and flash attention defaults to auto. | `common/common.h` lines 365 to 366 and 528 |
| Each weight type has a dot-product activation type. F32 and **F16 weights use F32 activations** (the F16 row's `vec_dot` is `ggml_vec_dot_f16_f32`). Q4_0, Q5_0 and Q8_0 use Q8_0. Q4_1 and Q5_1 use **Q8_1**. K-quants use Q8_K. BF16 uses BF16. | `ggml/src/ggml-cpu/ggml-cpu.c` from line 218 |
| Q8_0 activation quantization: `d = amax/127`, `id = 1/d`, each value `roundf(x*id)` using the unrounded `d`, and `d` is stored as F16 afterwards. | `ggml/src/ggml-quants.c` lines 273 to 292 |
| Q4_0 dequantization: low nibbles are elements 0 to 15 of a block, high nibbles are elements 16 to 31, both minus 8, times `d`. | `ggml-quants.c` lines 462 to 476 |
| Block layouts: Q4_0 is F16 `d` plus 16 bytes. Q4_K is F16 `d`, F16 `dmin`, 12 bytes of scales and 128 bytes of quants (144 bytes). Q6_K is 128 + 64 + 16 bytes then F16 `d` last (210 bytes). Q8_K is F32 `d`, 256 int8 quants and 16 int16 block sums (292 bytes). | `ggml/src/ggml-common.h` lines 198, 337, 367, 375 |
| GGML type ids: F32 0, F16 1, Q4_0 2, Q4_1 3, Q5_0 6, Q5_1 7, Q8_0 8, Q8_1 9, Q2_K 10, Q3_K 11, Q4_K 12, Q5_K 13, Q6_K 14, Q8_K 15, BF16 30. | `ggml/include/ggml.h` lines 219 to 249 |
| The Llama converter permutes Q and K weights and Llama models use the adjacent-pair (NORM) RoPE layout. | `conversion/llama.py` line 177 and `src/llama-model.cpp` line 3982 |
| Split files carry the keys `split.no`, `split.count` and `split.tensors.count`. | `src/llama-arch.cpp` lines 419 to 421 |
| Tokenizer conformance data: paired `.inp` and `.out` files next to `ggml-vocab-*.gguf` (including `ggml-vocab-llama-spm`, `ggml-vocab-llama-bpe`, `ggml-vocab-gpt-2`), separated by the line `__ggml_vocab_test__`. | `models/`, `tests/test-tokenizer-0.cpp` line 83 |
| The tools used for the ladder exist: `llama-eval-callback` (`examples/eval-callback`), `llama-tokenize` (`tools/tokenize`), `llama-perplexity` with `--kl-divergence-base` and `--kl-divergence` (`tools/perplexity/README.md`), `gguf_dump.py` (`gguf-py/gguf/scripts`). | those paths |

GGUF specification points confirmed in https://github.com/ggml-org/ggml/blob/master/docs/gguf.md: little-endian by default; big-endian files exist and "there is no way to determine if a model is big-endian"; tensor names are at most 64 bytes; at most 4 dimensions currently; tensor offsets are relative to the start of the tensor data section and must be multiples of the alignment; `general.alignment` defaults to 32 when absent.

Quantized blocks are unpacked with the standard bit intrinsics (`ibits`, `ishft`, `iand`) and `transfer` for F16 and integer reinterpretation. There are no unsigned types in standard Fortran: widen a byte with `iand(int(b, int32), 255)` before shifting, and do not use gfortran's `-funsigned` extension.

## 7. Test fixtures

Models are named here only as test fixtures, each for a stated reason. None is a recommendation to run.

| Fixture | Why | Notes |
|---|---|---|
| stories260K (1,185,376 bytes) | Smallest Llama-architecture GGUF in the llama.cpp ecosystem; runs in milliseconds, so end-to-end parity can run on every commit. | Hosted in https://huggingface.co/ggml-org/models under `tinyllamas/`. Big-endian variant and an infill variant exist. |
| stories15M (98,357,920 bytes F32) with Q8_0, Q4_0, big-endian and 3-part split variants | One family that exercises SentencePiece tokenizing, quantized types, byte order and split files. | Same repository. |
| SmolLM2-135M | A small grouped-query-attention model with a byte-level BPE tokenizer, needed for Wave 5. | Apache-2.0 per its Hugging Face metadata. Older than 30 days, so it is a fixture only. |

Licensing of the stories GGUFs is not stated on the Hugging Face model card (its license field is empty); they derive from the MIT-licensed llama2.c training release (https://github.com/karpathy/llama2.c). Model weights are never committed to the repository; offline tests generate synthetic GGUF fixtures in Fortran, and oracle runs fetch real models outside the tree and verify SHA-256/SHA-512/SHA3-512 digests before use (full 11-model list in [docs/benchmarks.md](benchmarks.md)).

## 8. CPU and GPU backends under the language rule

The table below was originally assembled from vendor documentation on 6 December 2026 as the starting point for Wave 9/10 spikes. Since then, x86-64 CPU builds (`gfortran 16.2.0` and `flang 23.1.7` 1T-16T) and the full NVIDIA RTX 4090 GPU engine (`nvfortran 26.11-0 -O3 -Mnofma -Mbackslash -stdpar=gpu -gpu=cc89,mem:separate,nofma`, all 41 modules, 29 `do concurrent` CUDA kernels, all 11 real open-weight GGUFs up to 6.92B Sparse MoE, `nsys`-verified) have been measured live in [docs/benchmarks.md](benchmarks.md) section 2. The [Gorgon Halo run](gorgon-halo.md) also verified AMD offload on the Radeon 8065S using the distribution compiler. AMD Instinct (#14), Intel (`ifx`, Issue #15), and NVIDIA DGX Spark GB10 (`cc121` unified memory) rows remain open hardware spikes. Items marked *unverified* were not confirmed from a primary source or live run.

The rule: GPU support comes only from compile-only flags that make a compiler offload standard `do concurrent`. No directives, no CUDA Fortran, no C, no library.

### Flags table

| Backend | Compiler and version read | Flags | What the source says | Caveats and unverified items |
|---|---|---|---|---|
| NVIDIA GPU | nvfortran, HPC SDK `26.11-0` (CUDA `13.4`) | `-O3 -Mnofma -Mbackslash -stdpar=gpu -gpu=cc89,mem:separate,nofma` (or `-gpu=cc121,mem:unified` on GB10) | `do concurrent` is offloaded to the GPU, `-stdpar=multicore` is the CPU variant ([HPC Compilers User's Guide](https://docs.nvidia.com/hpc-sdk/compilers/hpc-compilers-user-guide/), [26.11 release notes](https://docs.nvidia.com/hpc-sdk/release-notes/index.html)); compilers accept compute capabilities 5.0 through 12.1 | **Verified full engine on RTX 4090 (`cc89`, Issue #13, Wave 22):** All 41 `src/` modules and all 29 `do concurrent` kernels (`ft_kernels_par.f90`, `ft_deltanet.f90`, `ft_math_portable.f90`) compile and run as native CUDA kernels with zero directives (`nsys`-verified across all 11 open-weight GGUFs up to 6.92B `OLMoE-1B-7B`; `Qwen3-0.6B-Q4_K_M` `92.4 pp64`, `Qwen3-0.6B-Q8_0` `89.4 pp64 / 58.14 GB/s`, `stories15M-q8_0` `1641.9 pp64`). On WSL2/WDDM, `-gpu=mem:separate,nofma` outperforms `-gpu=mem:managed` by `19x-38x` because WDDM lacks `concurrentManagedAccess`; `-gpu=mem:separate:pinnedalloc` crashed inside tight `allocate`/`deallocate` loops. Full receipts in [docs/benchmarks.md](benchmarks.md) section 2.7. |
| NVIDIA memory | same | `-gpu=mem:managed`, `-gpu=mem:unified`, `-gpu=mem:separate` | `unified` needs full CUDA Unified Memory: Grace Hopper, or x86-64 Linux with HMM in the kernel; `managed` covers dynamically allocated data; `unified` is not mix-and-match across object files, so every file with `do concurrent` must be compiled and linked with it (User's Guide 12.4.2, https://docs.nvidia.com/hpc-sdk/pdf/hpc261ug.pdf) | On coherent systems (GH200, GB200, GB300, Vera Rubin) CUDA 13.4 with driver R615 makes CDMM the default; NVIDIA warns of possible slowdowns for unified-memory apps in CDMM mode and recommends NUMA mode (26.11 release notes). |
| NVIDIA DGX Spark (GB10) | nvfortran | `-stdpar=gpu -gpu=cc121`, `-gpu=mem:managed` as the fallback | GB10 is compute capability 12.1 with 128 GB LPDDR5x shared by CPU and GPU, cache-coherent ([DGX Spark Porting Guide](https://docs.nvidia.com/dgx/dgx-spark-porting-guide/latest/overview.html), [GB10 whitepaper](https://www.nvidia.com/content/dam/en-zz/Solutions/dgx-spark/nvidia-gb10-superchip-whitepaper.pdf); from search summaries, the pages themselves were not read in full) | *Unverified:* whether `-gpu=mem:unified` is accepted and fast on GB10 (the guide lists only Grace Hopper and HMM x86-64 by name), and which HPC SDK release first supports cc121 in `do concurrent`. |
| AMD GPU | amdflang from AMD's LLVM Flang drops (pre-production, "AFAR"); newest read: drop 24.4.0, 11 November 2026, "multiarch" package for all supported gfx targets ([release notes](https://repo.radeon.com/rocm/misc/flang/therock-afar-24.4.0-multiarch-10.3.0-a71da8f.html)) | `-fopenmp --offload-arch=<gfx> -fdo-concurrent-to-openmp=device`; `-fopenmp-force-usm` forces unified shared memory; `HSA_XNACK=1` at run time ([AMD README](https://github.com/amd/InfinityHub-CI/blob/main/fortran/README.md), [Flang docs](https://releases.llvm.org/23.1.0/tools/flang/docs/DoConcurrentConversionToOpenMP.html)) | `device` maps loops to `omp target teams distribute parallel do` and needs `-fopenmp` on the command line, which is a compile-only flag here and no directive appears in the source. The paper "Portability of Fortran's `do concurrent` on GPUs II" ([arXiv:2608.20586](https://arxiv.org/abs/2608.20586), August 2026) reports offload working through AFAR or AOMP and not through the production ROCm releases, and says only data-center AMD GPUs and APUs (MI250X, MI300A) support unified shared memory, not consumer or professional cards. | That August result is historical. We observed offload using the Ubuntu ROCm 10.2 compiler on the specific device below. Flang docs say GPU support is "basic" and was validated on code without heavy use of user-defined types and allocatables (LLVM 23 docs). AMD staff said on the Fortran Discourse (October 2025) that polymorphic types are unsupported on the device (*forum post, not re-read*). |
| AMD Gorgon Halo (gfx1151) | Ubuntu `amdrocm-llvm10.2` 10.2.0-2, amdflang 24.0.0git | `-O3 -fsafe-trampoline -ffp-contract=off -fopenmp -fdo-concurrent-to-openmp=device --offload-arch=gfx1151` | [Measured on a Ryzen AI Max+ PRO 495](gorgon-halo.md) with mandatory GPU offload. | Explicit runtime copies observed. XNACK unavailable in the tested configuration. |
| AMD Strix Halo (gfx1151) | amdflang AFAR drop 23.2.1, 23 April 2026 | as above with `--offload-arch=gfx1151` | The 23.2.1 drop lists a `gfx1151` package ([drop notes](https://repo.radeon.com/rocm/misc/flang/therock-afar-23.2.1-gfxX-7.13.0-7357b5084b.txt)). | *Unverified:* that `do concurrent` offload works on this specific Strix Halo device, that the 24.4.0 multiarch package covers it, and that unified memory works there (the paper above says consumer cards do not support it, so per-loop implicit copies are the expectation). A spike on real hardware decides. |
| Intel GPU | ifx **2026.2** (30 October 2026; unified Intel oneAPI Toolkit; option reference read against 2025.2 and 2026.x release notes) | `-fiopenmp -fopenmp-targets=spir64 -fopenmp-target-do-concurrent`; `-fopenmp-target-do-concurrent` is on by default when `-fopenmp-targets` is given ([option reference](https://www.intel.com/content/www/us/en/docs/fortran-compiler/developer-guide-reference/2025-2/fopenmp-qopenmp-target-do-concurrent.html), [oneAPI GPU Optimization Guide](https://www.intel.com/content/www/us/en/docs/oneapi/optimization-guide-gpu/2025-0/offloading-do-concurrent.html)) | `do concurrent` offload to Intel GPUs since ifx 2023.0, which added Data Center GPU Max support ([release notes 2023](https://www.intel.com/content/www/us/en/developer/articles/release-notes/fortran-compiler-release-notes-2023.html)). `ifx` 2026.2 ships in the unified Intel oneAPI Toolkit with full Fortran 2018 and growing Fortran 2023 support (`TYPEOF`/`CLASSOF`, `NOTIFY WAIT`, conditional expressions); unlike legacy `ifort`, `ifx` relies on LLVM `-O3` and explicit `-qmkl` rather than legacy `-qopt-matmul` (verify in the spike). Intel's guide calls flag-only offload the simplest route and the worst for performance, and an Intel staff reply on the Intel community forum (November 2023) says each `do concurrent` is treated separately, with no awareness of data movement outside it; its better routes (OpenMP `target data`, the OpenMP 6.0 `loop` directive) are directives and are **not allowed here**. | A user reports an Arc A750 running a `do concurrent` model slower than one CPU core (Intel community post, January 2025, anecdote). Intel's 2025 release notes describe OpenMP offload failures on Xe-LPG integrated GPUs (Meteor Lake, Lunar Lake) with certain directives; whether `do concurrent` on `ifx` 2026.2 is affected is *unverified*. Supported Intel GPU list for flag-only offload: *unverified*. |
| gfortran GPU offload | GCC 16.x | none | GCC 16 offloads OpenMP directives to NVIDIA and AMD GPUs, but its [release notes](https://gcc.gnu.org/gcc-16/changes.html) have no `do concurrent` offload. A patch series adding `-fdo-concurrent-to-openmp=none\|host\|device` was posted to the GCC lists on 25 November 2026 ([thread](https://www.mail-archive.com/fortran@gcc.gnu.org/msg08967.html)). | Not in a release as far as read. Re-check each GCC release. The only gfortran paths that exist need directives, which the rule forbids. |
| Apple GPU | none of gfortran, ifx, nvfortran, flang | none | No Fortran vendor compiler offloads `do concurrent` to an Apple GPU. LFortran has an experimental `--gpu=metal` (prototype merged 2 April 2026, [PR #10940](https://github.com/lfortran/lfortran/pull/10940); [GPU offloading design doc](https://docs.lfortran.org/en/gpu_offloading/) lists metal, cuda and hip backends), and Metal has no 64-bit float. | Not a goal until LFortran (or another supported compiler) can build this engine. The F32 and quantized paths would not need `real(8)` on the device, but that is an observation, not a test. |
| x86-64 CPU | gfortran (and ifx, nvfortran, Flang) | `-O3 -march=native`, or `-march=x86-64-v3` (AVX2 level) and `-march=x86-64-v4` (AVX-512 level) | GCC lists `x86-64-v2`, `v3` and `v4` as `-march` values ([x86 options](https://gcc.gnu.org/onlinedocs/gcc/x86-Options.html)). The AVX2 and AVX-512 correspondence is from the x86-64 psABI levels, not re-read. | Whether the vectorizer emits the dot-product instructions that llama.cpp's kernels use is untested; the vectorizer report is read each time (Wave 8). |
| ARM64 CPU | gfortran 9 or newer | `-O3 -mcpu=native`; Grace `-mcpu=neoverse-v2` (gfortran 12.3+), Ampere Altra `-mcpu=neoverse-n1` ([NVIDIA Grace guide](https://nvidia.github.io/grace-cpu-benchmarking-guide/developer/languages/fortran.html)); GCC's AArch64 options list `apple-m1` through `apple-m5` ([AArch64 options](https://gcc.gnu.org/onlinedocs/gcc/AArch64-Options.html)) | On Arm64 `-mcpu` sets both architecture and tuning, and NVIDIA recommends it over `-march` or `-mtune`. | Autovectorization quality on NEON or SVE for these kernels is untested. |

### What this means for the design (decisions, not findings)

1. **Require device evidence.** Each of NVIDIA, AMD and Intel gets a spike. A failed spike is published as a finding.
2. **Kernels live in the module that calls them,** as `pure` procedures. AMD staff's Discourse remark that external procedures called from a `do concurrent` loop need `!$omp declare target` (*forum post, not re-read*) would force a directive; the rule forbids it, so the engine avoids the situation. Whether each vendor's compiler offloads a loop with a same-module `pure` call is exactly what the spikes check.
3. **Flag-only offload may mean per-loop data movement** (Intel's own guide says so; AMD without unified memory is expected to behave the same way). On such hardware decode will likely be transfer-bound. The engine does not add directives to fix that, and the table reports it. On unified-memory hardware (NVIDIA Grace-class and GB10 with `-gpu=mem:managed` or `unified`, AMD data-center parts with `HSA_XNACK=1`) the loader's plain stream read into allocatable arrays should already be visible to the GPU (*unverified*).
4. **GPU parity is tolerance-based.** The reduction order on a GPU differs from the CPU reference. Tolerances come from measured CPU error against llama.cpp and are fixed before GPU rows are published (ROADMAP Wave 10).
5. **llama.cpp comparison builds exist at the pinned commit.** `ggml/src` contains `ggml-cuda`, `ggml-hip`, `ggml-sycl`, `ggml-vulkan` and `ggml-metal` backends at `6606b17` (checked in a clone of the pinned commit). Their build flags are read when Wave 10 starts.

## 9. Late-2026 Post-Quantum Cryptography and Agentic Standards

### Post-Quantum Cryptographic Hashing (Zero-Dependency Fortran 2018)

- **NSA CNSA 2.0 (Commercial National Security Algorithm Suite 2.0):** Mandates **SHA-384 or SHA-512** (NIST FIPS 180-4) for quantum-resistant integrity hashing, providing 192-bit to 256-bit preimage resistance under Grover's quantum search algorithm (compared to 128-bit quantum preimage security for SHA-256). Implemented in `src/core/ft_pqc_hash.f90` using overflow-free split-32-bit `int64` modular arithmetic (`add_u64`) so signed 64-bit overflow never occurs under `-fcheck=all` or `-fsanitize=undefined`.
- **NIST FIPS 202 (SHA-3 Standard: Permutation-Based Hash and Extendable-Output Functions):** Standardizes `SHA3-256`, `SHA3-512`, `SHAKE128`, and `SHAKE256` built on the `Keccak-f[1600]` sponge permutation. Implemented in `src/core/ft_pqc_hash.f90` using pure Fortran `ieor`/`iand`/`not`/`ishftc` lane operations (zero integer addition, zero overflow risk).
- **NIST FIPS 205 (`SLH-DSA-SHAKE-128f`) Post-Quantum Signatures (`src/core/ft_slh_dsa.f90`):** Built directly over `ft_pqc_hash`'s FIPS 202 `SHAKE256` sponge, `fortransformer` ships a complete zero-C implementation of stateless hash-based post-quantum signatures (`PK=32 B`, `SK=64 B`, `SIG=17,088 B`, FIPS 205 Algorithms 1-24) powering `fortransformer sign` and `fortransformer verify` for tamper-evident GGUF weights and audit receipts. The same `SHAKE256` foundation also leaves a clean path to future FIPS 203 (ML-KEM) and FIPS 204 (ML-DSA) support.

### Late-2026 Agentic, Context-Engineering, and Ontology Protocols

- **Model Context Protocol (MCP, Linux Foundation):** Standard JSON-RPC 2.0 `stdio` transport with `protocolVersion` negotiation, `tools`, `resources`, and `prompts` primitives (`src/engine/ft_mcp.f90`, zero sockets/daemons).
- **Agent2Agent Protocol (A2A, Linux Foundation Agentic AI Foundation):** Machine-readable `agent-card.json` capability discovery and stateful `Task` lifecycles with decoupled `Message` parts vs `Artifact` deliverables (`src/engine/ft_a2a.f90`).
- **Session-Tree Harnesses (`pi` pattern):** Minimal core paired with a Git-style branching DAG session tree (`/tree`, `/fork`, `/checkout`) and JSONL export of the complete tree to a new file so exploration branches stay isolated from main context (`src/engine/ft_pi.f90`).
- **Context Engineering & CSR Knowledge Graphs:** Discrete epoch-based compaction (preserving prompt KV prefix caching), deterministic head+tail tool output capping, and Compressed Sparse Row (CSR) property-graph k-hop BFS neighborhood retrieval for Fortran codebases (`src/engine/ft_graph.f90`, `src/engine/ft_agent.f90`, `src/engine/ft_team.f90`).
- **Logit-Level Constrained Decoding:** Exact multi-token closed-set sequence scoring (`--choices`), an RFC 8259 grammar for any object (`--json-object`), [typed fields from a schema](schema-output.md) (`--schema`), and a loose Fortran `&namelist ... /` check (`--namelist`) applied directly before sampling (`src/engine/ft_constrained.f90`).

### Local retrieval and teams

The [BM25 scaling study](https://arxiv.org/abs/2607.26497) motivates testing a
lexical baseline. The small [local experiment](agent-sessions.md#calibration-trial)
tests invented identifiers and missing subjects. It says little about paraphrases
or large collections. The graph follows named Fortran relationships in two hops.
[GraphRAG](https://arxiv.org/abs/2404.16130) studies a different problem,
global questions across a corpus using graph communities and summaries.

[Hermes delegation](https://hermesagent.com/docs/user-guide/features/delegation)
and its [Kanban board](https://hermesagent.com/docs/user-guide/features/kanban)
offer useful comparisons for isolated tasks and durable state.
[Grok Bot](https://grok.com/product/bot) includes workplace integrations.
Here three roles run sequentially in one offline process. A planner and
reviewer have no tool permissions. [Issue 97](https://github.com/pueo-labs/fortransformer/issues/97)
tracks checkpoint integrity and interrupted jobs.

## 10. Further reading

- NIST FIPS 180-4 (Secure Hash Standard, SHA-256 / SHA-512): https://csrc.nist.gov/pubs/fips/180-4/upd1/final
- NIST FIPS 202 (SHA-3 Standard, Keccak-f[1600] / SHAKE256): https://csrc.nist.gov/pubs/fips/202/final
- NIST Post-Quantum Cryptography Standards (FIPS 203 ML-KEM, FIPS 204 ML-DSA, FIPS 205 SLH-DSA): https://csrc.nist.gov/projects/post-quantum-cryptography
- NSA CNSA 2.0 Algorithm Suite: https://media.defense.gov/2022/Sep/07/2003071834/-1/-1/0/CSA_CNSA_2.0_ALGORITHMS_.PDF
- Thinking Machines, "Defeating Nondeterminism in LLM Inference" (10 September 2025), for batch invariance: https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/
- LLM-42, "Enabling Determinism in LLM Inference with Verified Speculation": https://arxiv.org/abs/2601.17768
- LFortran compiling fastGPT (2023): https://lfortran.org/blog/2023/09/lfortran-compiles-fastgpt/
- llm.f90 discussion on the Fortran discourse: https://fortran-lang.discourse.group/t/llama2-f90-fast-cpu-inference-on-llama-style-language-models/6595
- llama.cpp wiki, Tensor Encoding Schemes: https://github.com/ggml-org/llama.cpp/wiki/Tensor-Encoding-Schemes
