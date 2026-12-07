# Research notes

First written 5 December 2026; refined 6 December 2026 (Pacific time). Everything here is from public sources, linked inline. Things I did not verify are labeled **unverified**. This is a living document: wrong or stale claims should be fixed, not defended.

## 1. Prior art: LLM inference in Fortran

| Project | What it is | State (from its GitHub page) | Source |
|---|---|---|---|
| **FortInfer** (thirawat27) | "A modern LLM inference engine written from scratch in Fortran 2023." Runs GGUF files. CPU via OpenMP, NVIDIA GPU via the CUDA driver API with hand-written tensor-core kernels. Many quantization types, several architectures, tokenizers, chat templates, forward-only LoRA training, a C API. | Created 2 December 2026, last push 3 December 2026, GPL-3.0. Reports its own benchmarks against llama.cpp on a laptop RTX 4050 and a Ryzen 7 8845HS. | https://github.com/thirawat27/FortInfer |
| **llm.f90** (rbitr, formerly llama2.f90) | "Hackable large language model inference in pure Fortran." Its README claims a ~100 KB executable, zero external dependencies, and GGUF loading. It reports single-thread F32 speed on par with llama.cpp, tested on one Intel machine with a 1.1B TinyLlama-openhermes F32 file. That number was not reproduced here. A side branch reports 7.3 tok/s against llama.cpp's 7.4, but that branch calls a C SIMD routine, which its README says is "not actually pure Fortran". The `master` branch is single-core only. | MIT, last push 30 May 2024, about 68 stars. Built with a Makefile. | https://github.com/rbitr/llm.f90 |
| **ferrite** (rbitr) | "Simple, lightweight transformers in Fortran", the sibling of llm.f90. | MIT, last push 17 November 2023. | https://github.com/rbitr/ferrite |
| **llama2.f90** (certik) | Toy LLaMA2 in a single Fortran file, based on Karpathy's llama2.c (code circa July 2023), TinyStories checkpoint. | MIT, last push 7 September 2023. | https://github.com/certik/llama2.f90 |
| **fastGPT** (certik) | GPT-2 in Fortran, small and readable, greedy decoding only, model converted to GGUF by a Python script. Its matmul is either native Fortran or a C shim over the macOS Accelerate framework. | MIT, last push 14 February 2026. | https://github.com/certik/fastGPT |
| **Fiats** (Berkeley Lab, formerly Inference-Engine) | Deep-learning library for HPC in modern Fortran. Most procedures are `pure`, so inference can run inside `do concurrent`. Feed-forward networks, no transformers. Its README runs the parallel example with `-fopenmp -fdo-concurrent-to-openmp=host`. | Last push 29 November 2026, license listed as "NOASSERTION" by GitHub. Has two fpm dependencies. | https://github.com/BerkeleyLab/fiats |
| **FTorch** | Calls PyTorch models from Fortran through LibTorch; used for ML parts of climate models. Needs LibTorch at build and run time. | JOSS 2025. | https://www.theoj.org/joss-papers/joss.07602/10.21105.joss.07602.pdf |
| **neural-fortran** (modern-fortran) | "A parallel framework for deep learning": dense, convolutional and other layers, training and inference, uses coarrays for parallelism. Not an LLM engine. | MIT, last push 30 October 2026, about 480 stars. | https://github.com/modern-fortran/neural-fortran |
| llama2.c (Karpathy) | The C reference many Fortran ports start from. Not Fortran. | n/a | https://github.com/karpathy/llama2.c |

How this was searched: GitHub repository search for combinations of "fortran" with llm, llama, llama2, gguf, transformer, inference, language model, qwen, safetensors, mamba, gpt2, tinystories and llama.cpp, plus web search. Only the projects above turned up as relevant (fastGPT, Fiats and FTorch were added on 6 December from a second review of the literature). **Unverified:** private repositories, gists, forks, papers, and projects that never mention the word "Fortran" in their description cannot be ruled out. I read FortInfer's README and file tree and the llm.f90 README. I did not read their source code, build them, or reproduce any benchmark number.

### What this means for this project

The honest summary is that "an LLM engine in Fortran" is **not new**. FortInfer in particular is a serious, very recent, much larger project, and it already covers GGUF, quantization, OpenMP and GPU. Duplicating that would be pointless. What this project can still do differently:

1. **A certified parity ladder.** Tokenizer, per-op dumps, logits and KL divergence, then greedy decoding with an explicit numerical-tie rule, published next to every speed number. llm.f90 reports a single-machine F32 speed comparison and does not describe a protocol like this.
2. **The no-C rule, including the build and the fast path.** FortInfer's tree contains a CUDA C++ source file (`gpu/kernels.cu`), a C API, and CMake, make and PowerShell build paths next to its fpm manifest. llm.f90 builds with a Makefile and its fast branch calls C. Here the default build is standard Fortran only, and fpm is the only build system. **Unverified:** whether FortInfer's `.cu` file is needed to build the shipped binary or only to regenerate embedded PTX. Its README says the binary has "no CUDA runtime".
3. **A published compiler matrix.** The same GGUF, on the same machine, for gfortran, Flang, and ifx or nvfortran when they are available, compared with llama.cpp, with parity status on every row. That is something the existing projects do not appear to emphasize (**unverified**).
4. **Standard-language parallelism as the research question.** FortInfer uses OpenMP for the CPU, and Fiats' parallel example is also built with OpenMP-spelled flags. This project uses only `do concurrent` and coarrays in the source (compile-only flags that parallelize them are allowed) and measures what that costs. Compiler status makes this a real experiment rather than a foregone conclusion (see section 2).
5. **CPU-only, readable, privacy-first.** No GPU path, no C API, no training. The source should stay small enough that one person can read it end to end, with a hard rule of no network access and no telemetry. The aim is not a toy: it is the best pure-Fortran engine by the published parity-and-speed measure in the roadmap.
6. **Fun.** The README is allowed to be greentext. That is the one thing no prior project is competing on.

Things this project will **not** claim as new: parsing GGUF in Fortran, a Fortran BPE tokenizer, a Fortran sampler, or being close to llama.cpp on CPU. llm.f90 in particular has already claimed single-thread F32 speed on par with llama.cpp.

## 2. Modern Fortran: language and compiler status

### The standard

- Fortran 2023 is ISO/IEC 1539-1:2023. The final standard is paywalled; the last public working draft is J3/23-007r1 (13 June 2023): https://j3-fortran.org/doc/year/23/23-007r1.pdf. The ISO catalogue page is https://www.iso.org/standard/82170.html. The standards committee's site is https://wg5-fortran.org/.
- **Stream access.** The OPEN statement's `ACCESS=` specifier takes `SEQUENTIAL`, `DIRECT` or `STREAM` (clause 12.5.6.3 of the draft). A file opened for unformatted stream access is read and written in file storage units with no record markers, and `POS=` positions the transfer (clause 12, "File connection"). That is the standard way to read a GGUF file as raw bytes. The standard has **no memory-mapping**, so loading means reading into arrays; this project deliberately does not call the C library's `mmap` in the default build. Byte order is not controlled by the standard (`CONVERT=` is a vendor extension and is not used), so byte order is handled in the program. **Unverified:** how fast a multi-gigabyte stream read is across compilers.
- **`do concurrent`.** Fortran 2018 added locality specifiers (`local`, `local_init`, `shared`, `default(none)`). The `REDUCE` locality specifier is new in **Fortran 2023**: the draft's Introduction lists it under "Execution control" as an extension to Fortran 2018. This project therefore does not use `reduce`; threads partition output rows and never an inner sum. The standard only says iterations may run in any order. Whether they run in parallel is up to the compiler.
- **Coarrays and `co_*` collectives** are in the language since Fortran 2008 and 2018.
- **Array intrinsics.** `matmul`, `dot_product`, `sum` and whole-array expressions are standard (the `reduce` intrinsic function is Fortran 2018, a different thing from the 2023 `do concurrent` locality specifier). Whether a compiler's `matmul` is fast enough or must be hand-written is a Wave 2 measurement.

### gfortran (GNU Fortran)

- Manual: https://gcc.gnu.org/onlinedocs/gfortran/. Status pages exist for Fortran 2008 and 2018: https://gcc.gnu.org/onlinedocs/gfortran/Fortran-2018-status.html. The manual has no Fortran 2023 status page.
- According to a compiler-update write-up that quotes the GCC 16.1 release notes, gfortran 16 added native shared-memory multithreaded coarrays on a single node plus Fortran 2018 `TEAM` support, the Fortran 2018 `import` extensions, `reduce` and `generic`, the Fortran 2023 trigonometric functions (such as `sinpi`), the `split` intrinsic, and an optional lower bound for `c_f_pointer`: https://degenerateconic.com/fortran-compiler-updates-2026.html. Release notes: https://gcc.gnu.org/gcc-16/changes.html.
- The GCC 15 release notes say "Fortran 2018 and 2023 locality specifiers to do concurrent are now supported" and add `-funsigned`, an experimental unsigned integer type that follows J3/24-116, a proposal that is not part of Fortran 2023 (https://gcc.gnu.org/gcc-15/changes.html). Tested on 6 December 2026: gfortran 14.2 rejects `do concurrent (i = 1:10) local(t)` with a syntax error under `-std=f2018`, and rejects `reduce(+:s)` under both `-std=f2018` and `-std=f2023`. `-funsigned` is not used, because the language rule says standard only.
- Practical consequence: coarrays on a single machine no longer need an external library like OpenCoarrays from GCC 16 onward. The runner toolchain's gfortran version decides what the multi-core wave (Wave 9) can test. This project was started on gfortran 14.2.
- Coarray programming notes: https://gcc.gnu.org/onlinedocs/gfortran/Coarray-Programming.html.
- **Single observation, not a benchmark.** On gfortran 14.2 (8 cores), a `do concurrent` matrix-vector loop whose body is a call to the `dot_product` intrinsic was not parallelized by `-O3` alone or by `-O3 -ftree-parallelize-loops=4` (no parallelization in `-fopt-info-optimized`, no libgomp linked, no speedup). The same loop written with an explicit inner `do` loop and `-ffast-math` was parallelized by `-ftree-parallelize-loops=4` (`-fopt-info-all` reported "parallelizing outer loop"), linked `libgomp`, but the wall-clock change was small (0.257 s serial versus 0.224 s for an 8192 by 8192 F32 matrix that is mostly memory bound). The documented flag description says it "generates `#pragma omp parallel`" internally (https://gcc.gnu.org/onlinedocs/gcc/Optimize-Options.html). That is the compiler's own runtime and fits the language rule. It is **not** established that `-ftree-parallelize-loops` is the only way gfortran 15 or 16 will parallelize `do concurrent`; that is part of the multi-core spike (Wave 9).
- Host `do concurrent` parallelism is not automatic on the compilers checked. ifx documents that `-parallel` together with `-O2` or `-O3` is required, and that the default is off; the compiler then inserts an OpenMP `PARALLEL DO` (https://www.intel.com/content/www/us/en/docs/fortran-compiler/developer-guide-reference/2025-0/parallel-qparallel.html). nvfortran requires `-stdpar=multicore` for CPU threads; bare `-stdpar` targets a GPU, which is a non-goal (https://docs.nvidia.com/hpc-sdk/compilers/hpc-compilers-user-guide/). Flang requires `-fopenmp -fdo-concurrent-to-openmp=host` (see below). None of these is "no flag needed."

### LLVM Flang

- Support table: https://flang.llvm.org/docs/FortranStandardsSupport.html. At the time of reading it lists most Fortran 2023 items as implemented or partial, and names coarrays and parameterized derived types with length parameters as the two major missing features. Conditional expressions, `at` edit descriptor, and a few more are listed as not implemented.
- `do concurrent` can be mapped to OpenMP threads with `-fopenmp -fdo-concurrent-to-openmp=host`: https://flang.llvm.org/docs/DoConcurrentConversionToOpenMP.html. The page says that, as of LLVM 22, extra support landed (the `local` specifier, partial `reduce`) and that on CPU, `do concurrent` and OpenMP gave "very similar acceleration" on the FIATS inference and training codes.
- The flag is spelled with `-fopenmp`. It is a compile-only mapping and the source stays standard Fortran, so the project owner has decided it is allowed under the language rule (6 December 2026). It is not used in the default build yet; it is evaluated in the Wave 9 spike, and any flag adopted is documented where it is used.
- Consequence: on Flang, coarrays are the weak spot and `do concurrent` is the promising path. On gfortran it may be the other way around. Testing both on both is exactly the point of Wave 9.

### LFortran

- User guide: https://docs.lfortran.org/en/usage/. It describes itself as alpha. It documents partial Fortran 2023 support through `--std=f23`, including conditional expressions and conditional arguments. Releases: https://github.com/lfortran/lfortran/releases.
- Consequence: treat it as a stretch target. Success there means a note in the roadmap, not a blocker.

### fpm (Fortran package manager)

- Site: https://fpm.fortran-lang.org/. Manifest reference: https://fpm.fortran-lang.org/spec/manifest.html.
- The latest release at the time of writing is v0.14.0 (20 November 2026). Its release notes mention parallel builds via `--jobs`, better incremental builds, LLVM Flang jobs in its own CI, and Linux ARM64 and self-contained macOS binaries: https://fpm.fortran-lang.org/news.html and https://github.com/fortran-lang/fpm/releases.
- The 0.13.0 release (17 February 2026) introduced features and profiles for conditional compilation and compiler-specific settings, which is how per-compiler flags would be handled here.
- Registry: https://fpm.fortran-lang.org/registry/index.html. Publishing is permanent and needs a namespace, a semver version and an SPDX license. **This project does not currently plan to publish to the fpm registry.** The repository license is Apache-2.0.
- fpm itself is written in Fortran, which keeps the "100% Fortran" claim honest for the build tool.

### Best-practice sources used

- Fortran best practices, community guide: https://fortran-lang.org/learn/best_practices/
- Fortran standard library, for reference only (it is **not** a dependency): https://github.com/fortran-lang/stdlib
- Fortran discourse for compiler questions: https://fortran-lang.discourse.group/

Rules adopted from these, as of the scaffold: `implicit none` everywhere with implicit typing and implicit externals disabled in the manifest, modules for everything, `pure` and `elemental` where possible, `contiguous` and explicit `intent` on hot-path array arguments so the compiler can assume no aliasing and vectorize, explicit kinds from `iso_fortran_env`, and `error stop` for failed checks.

## 3. Formats and the reference to measure against

- **GGUF** is the file format: https://github.com/ggml-org/ggml/blob/master/docs/gguf.md. It is a single binary file with a header, metadata key/value pairs and a tensor table, followed by aligned tensor data. This is the first input format because it carries the vocabulary and hyperparameters in the same file.
- **Safetensors**, a possible second format only: https://huggingface.co/docs/safetensors/index. Do not assume it has the same axis order as GGUF (see below).
- **llama.cpp as the speed and correctness reference.** For method ideas, its `llama-bench` tool is documented at https://github.com/ggml-org/llama.cpp/blob/master/tools/llama-bench/README.md, and its community performance thread for Apple silicon is https://github.com/ggml-org/llama.cpp/discussions/4167. Those community numbers are not comparable to a run on other hardware; this project will only publish ratios from runs it makes itself on one machine, never copy numbers from other people's machines.

### GGUF tensor layout, and why a transpose is not needed

Verified at llama.cpp commit `6606b17dd38199a6320ea788536ab14007ebe60c` (tag `b13043`). A common mistake is to treat GGUF weights as row-major matrices that must be transposed into Fortran's column-major order. That is not how GGUF is laid out.

- In ggml, `ne[0]` is the contiguous dimension: `nb[0]` is the element (or block) size, and `nb[i] = nb[i-1] * ne[i-1]` (`ggml/include/ggml.h` lines 526 to 529).
- The GGUF loader writes the file's `dimensions` array straight into `ne[j]`, first dimension first (`ggml/src/gguf.cpp` lines 668 to 679). Strides are then rebuilt from those `ne` values (same file, lines 754 to 756). When writing, the C code emits `ne[j]` in the same order (lines 1543 to 1547).
- The Python writer does the opposite of a NumPy shape: it stores `ti.shape[n_dims - 1 - j]` (`gguf-py/gguf/gguf_writer.py` lines 269 to 272), so the file lists the C-contiguous (last) NumPy axis first. The Python reader reverses the file dimensions again to rebuild a NumPy array (`gguf-py/gguf/gguf_reader.py` line 359).
- So a weight used as `y = W x` with PyTorch shape `[n_out, n_in]` is stored in GGUF as `dimensions = [n_in, n_out]`. In Fortran, declare it `W(n_in, n_out)` and compute `y(j) = dot_product(W(:, j), x)`. The inner product walks contiguous memory. Do not transpose the bytes on load.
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

The rule (see the README): standard Fortran 2018 only, no C, no OpenMP in the source, no libraries, optional extras in one module that is off by default. Checked against the tree on 6 December 2026:

- `iso_c_binding`, `bind(c)`, `mmap` and OpenMP directives: none in `src/`, `app/` or `test/`. No OpenMP-spelled compiler flags in `fpm.toml` or the CI workflow either (these would be allowed if they only make the compiler parallelize standard `do concurrent`).
- `gfortran -std=f2018 -Wall -Wextra -fsyntax-only` on every source file (gfortran 14.2): no diagnostics. The features used are Fortran 2008 or earlier. Nothing in the tree needs Fortran 2023.
- What the rule closes off, and the plan:
  - **SIMD directives.** `!$omp simd` is OpenMP. Vectorization relies on simple loops and the compiler's vectorizer, with its report read each time (`-fopt-info-vec-missed` on gfortran).
  - **Fast loading by `mmap`.** Not available. Startup cost is measured and reported.
  - **Multi-node runs.** Multi-node coarrays need an external library (OpenCoarrays over MPI), so they are out of scope. Single-machine coarrays use gfortran 16's native shared-memory implementation, or whatever each compiler provides.
  - **Terminal graphics through C.** Not available. Plain text output only.
  - **GPU offload through `do concurrent`.** A non-goal.
  - **Fortran 2023 `reduce` on `do concurrent`.** Not used. Row-partitioned loops need no reduction clause.
- `ieee_fma` is in the 2023 draft's `ieee_arithmetic` module and is not listed among its new features (so it predates 2023). Whether each compiler implements it, and whether contraction can be controlled without vendor flags, is untested (Wave 11).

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

Licensing of the stories GGUFs is not stated on the Hugging Face model card (its license field is empty); they derive from the MIT-licensed llama2.c training release (https://github.com/karpathy/llama2.c). **Check before committing any fixture to the repository.** The default plan is to fetch fixtures in CI by hash, never to commit them. The roadmap does not name a larger flagship model: that is chosen when Wave 4 finishes, from models that are current at that time.

## 8. Further reading

- Thinking Machines, "Defeating Nondeterminism in LLM Inference" (10 September 2025), for batch invariance: https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/
- LLM-42, "Enabling Determinism in LLM Inference with Verified Speculation": https://arxiv.org/abs/2601.17768
- LFortran compiling fastGPT (2023): https://lfortran.org/blog/2023/09/lfortran-compiles-fastgpt/
- llm.f90 discussion on the Fortran discourse: https://fortran-lang.discourse.group/t/llama2-f90-fast-cpu-inference-on-llama-style-language-models/6595
- llama.cpp wiki, Tensor Encoding Schemes: https://github.com/ggml-org/llama.cpp/wiki/Tensor-Encoding-Schemes
