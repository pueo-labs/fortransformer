# Research notes

Checked on 5 December 2026. Everything here is from public sources, linked inline. Things I did not verify are labeled **unverified**. This is a living document: wrong or stale claims should be fixed, not defended.

## 1. Prior art: LLM inference in Fortran

| Project | What it is | State (from its GitHub page) | Source |
|---|---|---|---|
| **FortInfer** (thirawat27) | "A modern LLM inference engine written from scratch in Fortran 2023." Runs GGUF files. CPU via OpenMP, NVIDIA GPU via the CUDA driver API with hand-written tensor-core kernels. Many quantization types, several architectures, tokenizers, chat templates, forward-only LoRA training, a C API. | Created 2 December 2026, last push 3 December 2026, GPL-3.0. Reports its own benchmarks against llama.cpp on a laptop RTX 4050 and a Ryzen 7 8845HS. | https://github.com/thirawat27/FortInfer |
| **llm.f90** (rbitr, formerly llama2.f90) | "Hackable large language model inference in pure Fortran." About 100 KB executable, zero external dependencies, loads GGUF, CPU. Its README reports single-core speed on par with llama.cpp for F32. A side branch reports 7.3 tok/s against llama.cpp's 7.4, but that branch calls a C SIMD routine, which its README says is "not actually pure Fortran". | MIT, last push 30 May 2024, about 68 stars. Built with a Makefile. | https://github.com/rbitr/llm.f90 |
| **ferrite** (rbitr) | "Simple, lightweight transformers in Fortran", the sibling of llm.f90. | MIT, last push 17 November 2023. | https://github.com/rbitr/ferrite |
| **llama2.f90** (certik) | Toy LLaMA2 in a single Fortran file, based on Karpathy's llama2.c (code circa July 2023), TinyStories checkpoint. | MIT, last push 7 September 2023. | https://github.com/certik/llama2.f90 |
| **neural-fortran** (modern-fortran) | "A parallel framework for deep learning": dense, convolutional and other layers, training and inference, uses coarrays for parallelism. Not an LLM engine. | MIT, last push 30 October 2026, about 480 stars. | https://github.com/modern-fortran/neural-fortran |
| llama2.c (Karpathy) | The C reference many Fortran ports start from. Not Fortran. | n/a | https://github.com/karpathy/llama2.c |

How this was searched: GitHub repository search for combinations of "fortran" with llm, llama, llama2, gguf, transformer, inference, language model, qwen, safetensors, mamba, gpt2, tinystories and llama.cpp, plus web search. Only the projects above turned up as relevant. **Unverified:** private repositories, gists, forks, papers, and projects that never mention the word "Fortran" in their description cannot be ruled out. I read FortInfer's README and file tree and the llm.f90 README. I did not read their source code, build them, or reproduce any benchmark number.

### What this means for this project

The honest summary is that "an LLM engine in Fortran" is **not new**. FortInfer in particular is a serious, very recent, much larger project, and it already covers GGUF, quantization, OpenMP and GPU. Duplicating that would be pointless. What this project can still do differently:

1. **Actually 100% Fortran, including the build.** FortInfer's tree contains a CUDA C++ source file (`gpu/kernels.cu`), a C API, and CMake, make and PowerShell build paths next to its fpm manifest. llm.f90 builds with a Makefile and its fast branch calls C. Here the rule is: Fortran only in the product, fpm only for building. **Unverified:** whether FortInfer's `.cu` file is needed to build the shipped binary or only to regenerate embedded PTX. Its README says the binary has "no CUDA runtime".
2. **Standard-language parallelism as the research question.** FortInfer uses OpenMP for the CPU. This project will try `do concurrent` and coarrays first and measure what it costs. Compiler status makes this a real experiment rather than a foregone conclusion (see section 2).
3. **Multiple Fortran compilers as a first-class goal.** Tracking what gfortran, LLVM Flang and LFortran each need, and which bugs show up, is something the existing projects do not appear to emphasize (**unverified**).
4. **Small, CPU-only, readable, privacy-first.** No GPU path, no C API, no training. The target is a codebase one person can read in an afternoon, with a hard rule of no network access and no telemetry.
5. **A benchmark method written down first.** Pinned llama.cpp build, same file, same threads, reported spread, and a token-for-token correctness gate before any speed claim. FortInfer already publishes a method in its own docs; the aim here is not to claim novelty but to hold to the same bar from day one.
6. **Fun.** The README is allowed to be greentext. That is the one thing no prior project is competing on.

Things this project will **not** claim as new: parsing GGUF in Fortran, a Fortran BPE tokenizer, a Fortran sampler, or being close to llama.cpp on CPU. Others have done or claimed those.

## 2. Modern Fortran: language and compiler status

### The standard

- Fortran 2023 is ISO/IEC 1539-1:2023. The final standard is paywalled; the last public working draft is J3/23-007r1 (13 June 2023): https://j3-fortran.org/doc/year/23/23-007r1.pdf. The ISO catalogue page is https://www.iso.org/standard/82170.html. The standards committee's site is https://wg5-fortran.org/.
- **Stream access.** The OPEN statement's `ACCESS=` specifier takes `SEQUENTIAL`, `DIRECT` or `STREAM` (clause 12.5.6.3 of the draft). A file opened for unformatted stream access is read and written in file storage units with no record markers, and `POS=` positions the transfer (clause 12, "File connection"). That is the standard way to read a GGUF file as raw bytes. The standard has **no memory-mapping**, so loading means reading into arrays. Byte order is not controlled by the standard (`CONVERT=` is a vendor extension), so a little-endian check is needed. **Unverified:** how fast a multi-gigabyte stream read is across compilers.
- **`do concurrent`.** Fortran 2018 added locality specifiers (`local`, `local_init`, `shared`, `default(none)`); Fortran 2023 adds a `reduce` locality specifier (visible in the draft's DO CONCURRENT grammar and in Flang's support table). The standard only says iterations may run in any order. Whether they actually run in parallel is up to the compiler.
- **Coarrays and `co_*` collectives** are in the language since Fortran 2008 and 2018.
- **Array intrinsics.** `matmul`, `dot_product`, `sum`, `reduce` (2018) and whole-array expressions are standard. Whether a compiler's `matmul` is fast enough or must be hand-written is a Wave 2 measurement.

### gfortran (GNU Fortran)

- Manual: https://gcc.gnu.org/onlinedocs/gfortran/. Status pages exist for Fortran 2008 and 2018: https://gcc.gnu.org/onlinedocs/gfortran/Fortran-2018-status.html. The manual has no Fortran 2023 status page.
- According to a compiler-update write-up that quotes the GCC 16.1 release notes, gfortran 16 added native shared-memory multithreaded coarrays on a single node plus Fortran 2018 `TEAM` support, the Fortran 2018 `import` extensions, `reduce` and `generic`, the Fortran 2023 trigonometric functions (such as `sinpi`), the `split` intrinsic, and an optional lower bound for `c_f_pointer`: https://degenerateconic.com/fortran-compiler-updates-2026.html. Release notes: https://gcc.gnu.org/gcc-16/changes.html.
- Practical consequence: coarrays on a single machine no longer need an external library like OpenCoarrays from GCC 16 onward. The runner toolchain's gfortran version decides what Wave 5 can test. This project was started on gfortran 14.2.
- Coarray programming notes: https://gcc.gnu.org/onlinedocs/gfortran/Coarray-Programming.html.
- **Unverified:** whether gfortran turns `do concurrent` into parallel threads only with `-ftree-parallelize-loops=N`, and how well it does so on the transformer loops. This is a Wave 5 experiment.

### LLVM Flang

- Support table: https://flang.llvm.org/docs/FortranStandardsSupport.html. At the time of reading it lists most Fortran 2023 items as implemented or partial, and names coarrays and parameterized derived types with length parameters as the two major missing features. Conditional expressions, `at` edit descriptor, and a few more are listed as not implemented.
- `do concurrent` can be mapped to OpenMP threads with `-fopenmp -fdo-concurrent-to-openmp=host`: https://flang.llvm.org/docs/DoConcurrentConversionToOpenMP.html. The page says that, as of LLVM 22, extra support landed (the `local` specifier, partial `reduce`) and that on CPU, `do concurrent` and OpenMP gave "very similar acceleration" on the FIATS inference and training codes.
- Consequence: on Flang, coarrays are the weak spot and `do concurrent` is the promising path. On gfortran it may be the other way around. Testing both on both is exactly the point of Wave 6.

### LFortran

- User guide: https://docs.lfortran.org/en/usage/. It describes itself as alpha. It documents partial Fortran 2023 support through `--std=f23`, including conditional expressions and conditional arguments. Releases: https://github.com/lfortran/lfortran/releases.
- Consequence: treat it as a stretch target. Success there means a note in the roadmap, not a blocker.

### fpm (Fortran package manager)

- Site: https://fpm.fortran-lang.org/. Manifest reference: https://fpm.fortran-lang.org/spec/manifest.html.
- The latest release at the time of writing is v0.14.0 (20 November 2026). Its release notes mention parallel builds via `--jobs`, better incremental builds, LLVM Flang jobs in its own CI, and Linux ARM64 and self-contained macOS binaries: https://fpm.fortran-lang.org/news.html and https://github.com/fortran-lang/fpm/releases.
- The 0.13.0 release (17 February 2026) introduced features and profiles for conditional compilation and compiler-specific settings, which is how per-compiler flags would be handled here.
- Registry: https://fpm.fortran-lang.org/registry/index.html. Publishing is permanent and needs a namespace, a semver version and an SPDX license. **This project does not plan to publish**, so the missing license is not a blocker.
- fpm itself is written in Fortran, which keeps the "100% Fortran" claim honest for the build tool.

### Best-practice sources used

- Fortran best practices, community guide: https://fortran-lang.org/learn/best_practices/
- Fortran standard library, for reference only (it is **not** a dependency): https://github.com/fortran-lang/stdlib
- Fortran discourse for compiler questions: https://fortran-lang.discourse.group/

Rules adopted from these, as of the scaffold: `implicit none` everywhere with implicit typing and implicit externals disabled in the manifest, modules for everything, `pure` and `elemental` where possible, explicit kinds from `iso_fortran_env`, and `error stop` for failed checks.

## 3. Formats and the reference to measure against

- **GGUF** is the file format: https://github.com/ggml-org/ggml/blob/master/docs/gguf.md. It is a single binary file with a header, metadata key/value pairs and a tensor table, followed by aligned tensor data. This is the first input format because it carries the vocabulary and hyperparameters in the same file.
- **Safetensors**, a possible second format: https://huggingface.co/docs/safetensors/index.
- **llama.cpp as the speed and correctness reference.** For method ideas, its `llama-bench` tool is documented at https://github.com/ggml-org/llama.cpp/blob/master/tools/llama-bench/README.md, and its community performance thread for Apple silicon is https://github.com/ggml-org/llama.cpp/discussions/4167. Those community numbers are not comparable to a run on other hardware; this project will only publish ratios from runs it makes itself on one machine, never copy numbers from other people's machines.

## 4. Open questions to test early

1. How fast is a plain stream read of a large GGUF compared with mmap-based loaders, and does it matter for startup?
2. Does the compiler's `matmul` intrinsic get close to a hand-written blocked matvec for the shapes a decoder needs?
3. Can `do concurrent` match OpenMP on decode, where the work per thread is small, on gfortran and on Flang?
4. Do native coarrays in gfortran 16 beat `do concurrent` on one machine, or is it a wash?
5. Which `-O` and `-march` flags are safe for bit-identical greedy output? `-ffast-math` may change results.
6. What does the single-file quantized-block layout look like as Fortran derived types, without storing weights in a form llama.cpp could not read?
