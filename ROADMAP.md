# Roadmap

Waves of work, in order. Each wave has an exit criterion: something you can run or measure. A wave is not done until its criterion is met and written down in the repo. Everything here is a plan, not a promise.

Every kernel the waves need, with its reference semantics, precision, tests and GPU fit, is planned in [docs/math.md](docs/math.md), which also maps each kernel to its wave and issue. Module layout, library boundaries, error handling and coding standards live in [docs/architecture.md](docs/architecture.md); the GGUF v3 binary contract is in [docs/gguf.md](docs/gguf.md); the parity protocol and fixture registry are in [docs/parity.md](docs/parity.md).

All waves follow the [language rule](docs/language-rule.md): standard Fortran 2018, no C, no OpenMP in the source, no libraries, optional extras in one module that is off by default. Model files are never committed.

**Branch and merge discipline:** Work happens on focused branches, and after each wave of work all changes land cleanly on one CI-passing `main` with open PRs resolved and merged branches deleted.

**Quality, bug-hunt and security review gate (every wave):** No wave merges to `main` on "first working build." Before closing any wave, run a dedicated adversarial bug-hunt round (numerical corners, 0-based vs. 1-based boundaries, uninitialized state, compiler warnings under `--profile strict` and `-Warray-temporaries`) and a dedicated security review round (untrusted file/text bounds, `int64` overflow guards, allocation caps, truncation at every boundary, malformed UTF-8, zero network/telemetry, language-rule audit), fix every finding, add regression tests, and confirm CI passes green.

## North star

Build a local AI toolkit entirely in standard Fortran. A developer should
be able to load open weights, inspect and measure the inference path,
connect a model to local evidence and tools, and embed the same operations
in an existing Fortran program.

Measure the whole task as well as the kernels. For [retrieval and agents](docs/agent-sessions.md),
report correct answers with matching sources, incorrect approvals, missed
answers, tokens and elapsed time. For [numerical tools](docs/inference-comparison.md),
check the chosen operation and the computed value separately. Keep
application-specific workflows and experimental training in [standalone
examples](samples/).

**How progress is judged.** A build counts only if it passes the parity ladder against llama.cpp. Once parity is proven, we publish an honest compiler-matrix table for the same GGUF on the same machine, with columns for this engine across each compiler tested, llama.cpp, and peers such as llm.f90 where they can load the same file. If a peer engine cannot load a given file, that is noted neutrally and a shared comparison file is also reported so every comparison stays fair. The README quotes only numbers the published table supports.

**Where it has to run.** Current, useful open-weight models, chosen at the time of the work (licenses checked; names are not fixed here, because the field moves). The first design point is a large-RAM CPU box, such as a machine with 192 GB, where weights plus the KV cache must fit in host memory. The same source is then tested on every supported GPU backend (NVIDIA, AMD and Intel, each through its own compiler's compile-only flags), with the published table gaining GPU rows. The default build has no `mmap`, no C, and no GPU flags; GPU builds differ from it only in the flags passed to the compiler. The inference engine keeps transformer weights frozen. A separate [decision head](docs/decisions.md) learns from labeled features.

**How the waves get there.** Fixture models stay small, so parity can run on every commit. K-quant weights (Wave 7), single-core speed (Wave 8) and multi-core (Wave 9) make useful models practical to measure. The GPU spikes (Wave 10) find out which backends offload unchanged standard Fortran at all. Wave 13 brings everything together: a current useful model measured honestly across a large-RAM CPU box and every passing GPU backend.

## How correctness is measured (the parity ladder)

llama.cpp is a development-time reference only. It is never a dependency, never called by the program, and never needed to build or run it. Its source and tools are used to produce golden files that are checked against.

Every wave from 3 onward is checked up the same ladder, in this order. Comparing generated tokens first is the slowest way to find a bug.

1. **Tokenizer parity:** identical token ids on a corpus.
2. **Per-op tensor parity** on the small fixtures: a `--dump-ops` mode compared with the per-op dump of llama.cpp's `llama-eval-callback`, layer by layer.
3. **Final logits** for each prompt position: maximum absolute difference, relative L2 error, top-1 agreement, and KL divergence. llama.cpp's `llama-perplexity` can write and compare logit files (`--kl-divergence-base`, `--kl-divergence`), so the logit file format is matched where practical.
4. **Greedy decoding** for N prompts and M tokens, with every divergence classified. At the first differing position, compare the reference margin between its top two logits with a tolerance tied to the measured logit error. A divergence inside the tolerance is reported as a numerical tie; anything else is a parity failure. Ties are published, not hidden.

**Reference configuration** for parity runs: one thread (`-t 1`), F32 KV cache (`--cache-type-k f32 --cache-type-v f32`), flash attention off (`-fa off`), no BLAS, a pinned llama.cpp commit recorded in the repo. llama.cpp's defaults (F16 KV cache, flash attention on auto) come later as a second configuration. Bit-exact parity is only defined per CPU instruction set, because llama.cpp's own results vary between them.

**No speed number without its parity status next to it.**

## Completed waves

Waves 0 through 50 are recorded in the [development history](CHANGELOG.md#development-history).

## Next waves

Each of these has a measurable goal and a reason to stop in its issue.

1. **[Many decisions from one shared prompt](https://github.com/pueo-labs/fortransformer/issues/124).** Score an array of records in one call.
2. **[Replayable receipts](https://github.com/pueo-labs/fortransformer/issues/126).** Let another person repeat a run and see the first difference.
3. **[Schema-constrained output](https://github.com/pueo-labs/fortransformer/issues/127).** Guarantee the fields and types a program will read.
4. **[Expert models larger than memory](https://github.com/pueo-labs/fortransformer/issues/125).** Read experts on demand within a fixed byte budget.
5. **[LoRA adapters](https://github.com/pueo-labs/fortransformer/issues/128).** Apply a fine-tune without merging weights.

## Open items

- **Research workflows:** [measure work per node](https://github.com/pueo-labs/fortransformer/issues/117), [qualify one real workflow](https://github.com/pueo-labs/fortransformer/issues/115) and test the [solver checkout sample](https://github.com/pueo-labs/fortransformer/issues/112) with people who run solvers.

- **[CPU prefill](https://github.com/pueo-labs/fortransformer/issues/95):** Q4_K projections now reuse decoded blocks. Rerun the whole-model test on Gorgon Halo, where an earlier version of the idea was slower, then compare fused prompt projections.

- **[Qwen4-35B-A3B text inference](https://github.com/pueo-labs/fortransformer/issues/89)** has isolated text kernels. It still needs tokenizer parity, assembled blocks checked against an oracle layer dump, loading, and a measured comparison on the same weights.

- **NVIDIA DGX Spark (GB10, `cc121`) unified-memory run ([#13](https://github.com/pueo-labs/fortransformer/issues/13)):** Full-engine RTX 4090 (`cc89`) GPU validation is complete (`nvfortran 26.11-0`, CUDA `13.4`, all 11 GGUFs + `nsys`); an optional GB10 unified-memory (`-gpu=cc121,mem:unified`) run remains open to eliminate discrete-GPU PCIe decode transfers.
- **[AMD Instinct](https://github.com/pueo-labs/fortransformer/issues/14) and [Intel GPU](https://github.com/pueo-labs/fortransformer/issues/15)** are deferred pending access. On Gorgon Halo, reduce per-loop runtime copies and measure sustained throughput across longer prompts. Retain CPU and HIP controls.
- **External package registries ([#35](https://github.com/pueo-labs/fortransformer/issues/35)):** The stable tag and source checksum are verified. Registry listings require separate publication and acceptance. See [packaging](packaging/README.md).
- **Clean idle-host benchmark re-runs:** Re-measure the shared-host 16T rows in [docs/benchmarks.md](docs/benchmarks.md) on an idle machine for tight memory-bandwidth saturation numbers.

*(Resolved from earlier open items: compiler floor set to `gfortran 15+` / `flang 23+`; compile-only `do concurrent` host lowering verified on `flang 23.1.7` `-fopenmp -fdo-concurrent-to-openmp=host`; language rule enforced automatically on every commit by `test/test_language_rule.f90` across core, CLI, tests, examples and samples; parity oracle pinned and verified at `llama.cpp` `b13043` / `6606b17d`.)*

## Later, maybe

- A Homebrew tap or Spack package, if someone wants to maintain one.
- Full end-to-end hybrid linear-attention model loading once upstream GGUF metadata stabilizes for Gated DeltaNet / Per-Layer Embeddings.

*(Completed from this list: live token streaming with telemetry, per-layer logit-lens residual introspection in `probs --logit-lens`, the users' guide plus equation-to-kernel tour in [docs/guide.md](docs/guide.md), tagged GitHub Actions release binaries in `.github/workflows/release.yml`, Safetensors v1 stream inspector/reader in `src/format/ft_safetensors.f90`, and Gated DeltaNet recurrent attention kernels in `src/kernels/ft_deltanet.f90`.)*
