# Release notes

## Unreleased

- Add the standalone [decision distillation companion](samples/decision_distill/README.md)
  testing soft-target teacher distributions, explicit class alignment,
  central finite-difference gradients, versioned snapshot rollback, and
  continual retention across disjoint and conflicting families while keeping
  core `src/` inference-only and base weights untouched (#183).
- Keep decision probabilities normalized at large score offsets. The
  [distillation sample](samples/decision_distill/README.md#numerical-checks)
  now checks gradients on the same normalized targets it fits and rejects
  unsafe updates and inconsistent snapshots (#183).

## 1.12.1

- `graph --calls` returns a limit error when a distinct local name exceeds
  the USE ONLY table. Repeated names still update their existing entry.
  See [call resolution limits](docs/graph-index.md#trace-scoped-calls).
- The [measurement sample](samples/measurement_evidence/README.md#matched-three-arm-comparison)
  reports counts when coverage differs between the two model methods or
  when the pointer method has zero errors. A zero denominator no longer
  produces a finite reduction or qualifies for the 10x target.

## 1.12.0

`Q4_K` and `Q6_K` projections now include a pure Fortran 2018 8-bit byte-product kernel path selected at compile time via `compiler_options()` when targeting Arm64 `FEAT_DotProd`, keeping bit-exact (`T0`) parity with the existing 16-bit path.

- Add selectable pure-Fortran 2018 `int8` byte-product `Q4_K` (per-32-term group scaling) and `Q6_K` (per-16-term group scaling) matvec, batched matmul, and fused Gate+Up kernels in `ft_kernels_par`, staying on the 16-bit path for x86_64, generic Armv8-A, `+nodotprod`, and GPU offload builds (#143, #180).
- Add `test_kquant_i8_dot` (selector matrix, exhaustive 256-byte unpacking, `T0`/`T2` checks across widths 1..65 and odd rows, dense `Q4_K_M` and Sparse MoE `Q4_K` prefill, and planted negative controls), `--compare-i8` paired A-B timing mode in `measure_projection`, and Arm64 build and assembly documentation (#143, #180).

Library users should rebuild their module files.

## 1.11.0

CPU prefill feed-forward projections now pack activation panels with 4x2 tile blocking and fused Gate+Up sweeps, and linear-attention models keep an 8-slot in-memory tile snapshot bank, support speculative decoding rollback, and load `qwen35moe`.

- Speed up quantized CPU prefill FFN projections (up to 2.19x AVX2 / 1.69x SSE2 on Q4_K, Q5_K, Q6_K, and Q8_0) via packed activation panels, 4x2 tile blocking, and fused Gate+Up kernels (#95, #177).
- Add an 8-slot preallocated in-memory tile snapshot bank (`FT_RECURRENT_MAX_SNAPS = 8`) with gap-minimizing eviction, speculative `--draft` and `--lookup` snapshot rollback, and `qwen35moe` hybrid linear-attention MoE support with gated shared experts and `--expert-cache` compatibility (#144, #178).

Library users should rebuild their module files.

## 1.10.0

Agent, team and MCP runs now share a bounded in-memory KV prefix pool, record and replay run receipts, report typed stop reasons through a unified tool registry, index opt-in scoped call graphs, and compare measurement citation modes in a matched offline harness.

- Add typed agent stop reasons, call retry handling, and a unified tool registry across agent runs (#170).
- Add opt-in scoped call-graph extraction and hashed storage in `fortransformer graph` (#159, #171).
- Add record and replay run receipts for `agent` and `team` runs (#158, #172).
- Add a bounded in-memory KV prefix pool reused across `agent`, `team`, and `mcp` calls (#157, #173).
- Add a matched three-arm measurement citation comparison harness (`samples/measurement_evidence/measurement_compare.f90`) with negative controls (#163, #174).

Library users should rebuild their module files.

## 1.9.0

Closed-set choices and typed output can now start from a cached KV prefix, and the Fortran source graph distinguishes interfaces, submodules and explicit imports.

- Reuse a saved KV snapshot or `--kv-dir` prefix with `--choices`, `--json-object`, `--namelist` and `--schema`, using the same model, cache-type, LoRA and YaRN keys as plain `run`. `run --json` reports `cached_tokens`, and repeated masked requests on one workspace reuse the decoded token byte table instead of rebuilding it (#156).
- Pass optional `start_pos0` to `ft_generate_choices_constrained`, `ft_generate_json_constrained`, `ft_generate_namelist_constrained` and `ft_generate_schema_constrained` to reuse a prefix already in `kv` with bit-identical probabilities, tokens and logits on both standard and linear-attention models (#156).
- Distinguish interface declarations from implementations and connect submodules to their parent modules in `fortransformer graph` (#165).
- Trace explicit `use m, only: ...` imports and renames with `fortransformer graph --imports` (#167).
- Add the offline [measurement evidence sample](samples/measurement_evidence/README.md) verifying citations before unit conversion (#166).

Library users should rebuild their module files.

## 1.8.0

The Fortran source graph follows declarations across line breaks and points to the first line of each statement.

- Try `fortransformer graph --hops 1 --query ft_model_load src/engine/ft_model.f90`. Exact connected names now take priority over partial matches. A shorter query such as `model_loa` still works.
- Index free-form continuations and separate statements on one line. Quoted text and comments no longer create false procedures or hide later statements.
- Keep project dependencies in `use :: m` and `use, non_intrinsic :: m`, including names and renames containing `intrinsic`. Explicitly intrinsic modules stay out of the graph.
- Source and TSV readers now report input and graph limits. Check the returned status and discard a failed index. Rebuild library consumers with the new module files.
- Count statements with the optional `statement_count` argument to `ft_kg_index_fortran_file`. The optional `full` argument to `ft_kg_add_triple` reports capacity failures. See the [measurement example](example/measure_graph.f90) and [indexing limits and results](docs/graph-index.md).

Calls and individual imported names still have no edges. Model loading and inference are unchanged.

## 1.7.0

Prompts run about twice as fast on x86_64, more model files load, typed output can hold lists, and everyday use is clearer.

- Run [Qwen3.5 text models](docs/guide.md#linear-attention-models), which use linear attention in three of four layers. `--save-kv`, `--load-kv` and `--kv-dir` work with them.
- Open a chat reply as the file's own template does, with or without a block to think in.
- `chat` leaves the reasoning of earlier replies out of the next prompt, as the models' templates do. `/save` still writes it.
- `agent` no longer runs a tool call that a model writes inside a `<think>` block. It lets the model finish the thought first.
- Load `Q3_K`, `IQ4_XS`, `IQ4_NL` and `Q5_1` weights, so `Q3_K_S`, `Q3_K_M`, `Q3_K_L` and `IQ4_XS` files now run. They [save memory, not time](docs/inference-comparison.md#small-weight-types).
- Return [lists](docs/schema-output.md#lists) with `--schema`, of numbers, words or objects. A namelist sets each element and then the length, so Fortran reads it into an array.
- Load tensors whose shape ends in ones, such as `[1024, 2048, 1, 1]`.
- Every command now uses the parallel path by default. Only `ask` and `chat` did, and the `agent` line of the quickstart took minutes. Choose with `--par`, `--opt` or `--ref`, which every model command now accepts. `run --receipt` keeps the reference path unless you choose one.
- `embed --json` prints every value and `probs --json` the distribution, with `--logit-lens` too.
- `agent` and `team` report each step on standard error. `--quiet` turns that off.
- `<command> --help` lists every option with its default. A mistyped option gets a suggestion, and an option after the model an explanation.
- `FORTRANSFORMER_MODEL` works for every command that needs one model. `ask model.gguf` without a prompt used to send the path as a prompt when it was set.
- `ask` writes its speed line to standard error, so `ask ... > file` holds only the answer.
- `run` and `ask --raw` keep the first space of a continuation with SentencePiece models. "Once" used to continue as "upon a time".
- `--namelist` output now starts with a name and a value.
- Say how many tokens do not fit the context. `ask`, `run` and `chat` tell you when `--ctx` is more than the model allows.
- Refuse text that is not valid UTF-8. Only `tokenize --file` still reads any bytes.
- Add [chat_reply.f90](example/chat_reply.f90), a short program for the library.
- The threaded x86_64 builds process Q4_K_M prompts 1.7 to 2.2 times and generate 1.1 to 1.3 times as fast on hosted runners, with the same bits. See [whole registers](docs/inference-comparison.md#whole-registers).

## 1.6.1

Some supported models gave wrong results without a warning. If you use one of these, please upgrade.

- **Llama 3.1, 3.2 and 3.3.** The file's `rope_freqs.weight` was ignored, so positions were rotated wrongly and more so in long prompts. The begin token was also left out of plain prompts when the file does not mention it. Chat prompts always had it.
- **SmolLM3, OLMo-2 and the DeepSeek-R1 Qwen distills.** Text was split with the wrong tokenizer rule, so many words and most numbers became the wrong tokens. Files marked `minicpm5` had the same fault. So did files that name no rule, such as some early Llama 3 and Qwen 1.5 conversions.
- **Vietnamese, Tamil, Bengali and other scripts.** Words were cut at letters that the engine did not know. It now has the full Unicode 17 tables.
- **Falcon 3.** Plain prompts now start with the begin token, and line breaks and tabs are read. They used to become an unrelated token.
- Tokens a file marks as user-defined, such as `<think>` in Qwen 3, are now recognized in any text, as in llama.cpp. Control tokens in text still are not, unless you pass `--special`. Names that shape a chat or end a text, such as `<|im_end|>`, are always treated as control tokens, even when a file marks them as something else, so that text cannot forge them.
- **Qwen3 embeddings.** `embed` now adds the end token the file asks for and uses the file's own pooling unless you pass `--pooling`. Make stored vectors again.
- Refuse a model with a tensor, a tokenizer rule or a position scaling that this engine does not know. It used to load and run with that part missing. See [what a model must not contain](docs/gguf.md#what-the-model-loader-refuses).
- KV state saved by 1.6.0 or earlier for a model with `rope_freqs.weight` no longer loads, because its positions are wrong.

## 1.6.0

- Run [expert models larger than memory](docs/expert-cache.md) with `--expert-cache MIB`. Experts are read from the file when needed, and every logit keeps the same bits at any budget.
- Apply a [LoRA adapter](docs/lora.md) with `--lora FILE` in `run`, `ask`, `chat` and `ppl`. The base weights are not changed or copied. An adapter that does not fit the base file's normalization vectors is refused.
- Saved KV state now depends on `--yarn-scale` and `--yarn-orig-ctx`. State saved under one setting used to load under another. Files saved with either option must be made again.
- Add [threaded downloads](packaging/README.md#which-download-to-use) for Linux, macOS and Windows. On hosted runners they process prompts 1.7 to 4 times and generate 2 to 4.5 times as fast as the 1.5.0 files.
- Speed up Q4_K and Q6_K weights with [16-bit activations](docs/inference-comparison.md#wider-activations-in-160). A threaded Flang build generates 2.2 times as fast with the same bits. A single-threaded gfortran build with AVX2 processes prompts 7% slower.
- Measure how far [rounding alone moves logits](docs/parity.md#how-much-noise-a-quantized-model-has).
- Build with Flang on macOS and Windows.
- Fix memory corruption when a crafted GGUF file of a dense architecture declares more active experts than it has. Such files are now refused.
- Keep repetition penalties the same when part of the prompt comes from a KV cache. With `--load-kv`, `--kv-dir`, `chat` and `agent`, a penalty used to miss the cached tokens and could change the text.
- Fix `--receipt` for prompts longer than the token limit, and replay of runs that stopped early.
- Stop with an error when an option would be ignored, such as `--stop` with `--lookup`, or when a number is incomplete, such as `--temp 0,7`. See [options that do not combine](docs/guide.md#options-that-do-not-combine).
- `mcp` and `a2a` no longer let the model read files unless you add `--allow-files`. Models can no longer open names that start with a dot, or their Windows short names.
- Replace terminal escape codes in model names, error messages and generated text.
- Keep `chat` open when the context fills up, so the conversation can be saved. `ask` now fits its default reply into the remaining context.
- Read prompts from a file with `--prompt-file`. The Windows download now reads accented text and non-Latin scripts on the command line.
- Replace a damaged `--kv-dir` entry, refuse an existing `--save-kv` file before generating, and load files with very many tensors or control tokens quickly.
- Publish a signed build record for each download.

## 1.5.0

- [Save a receipt and repeat a run](docs/receipts.md) with `run --receipt` and `replay`. The result says whether every logit matched and names the first difference.
- Fill in [named, typed fields](docs/schema-output.md) with `--schema`, as JSON or as a Fortran namelist that a standard `read` accepts.
- Fix `--json-object`. It accepted text that is not JSON, such as `{"a":tre}`, `{"a" "b"}` and a trailing comma, and it could write control tokens as text. It now follows the RFC 8259 grammar.
- Report constrained output that reaches the token limit as an error with status 1. It used to return an unfinished object with status 0. In `run`, these modes now default to 256 tokens.
- Make `--deterministic` give the same bits on Windows, Linux and macOS. The rotary table used each system's own sine, cosine and power functions, so logits could differ in the last bit. Deterministic logits change slightly from 1.4.0.
- Turn off fused multiply-add contraction in the `release` profile. Results on arm64 change slightly and now follow the same rounding as x86_64.

## 1.4.0

- Process prompts faster. In [whole-model runs](docs/inference-comparison.md#whole-models-before-and-after-140) with equal logits, Qwen3-0.6B Q4_K_M rose from 15 to 33 tokens/s with the same kind of single-core GNU build as the downloads, and OLMoE-1B-7B from 14 to 32 with four Flang threads. Q4_K weights are now unpacked once per block.
- Restore the NVIDIA GPU build. The Q6_K prompt kernel in 1.1.0 through 1.3.0 did not compile with nvfortran 26.11. A hosted job now compiles the engine for that target.
- Run each selected [expert once per prompt tile](docs/inference-comparison.md#grouping-prompt-work-by-expert) in mixture-of-experts models.
- Share converted F16 cache rows between [grouped query heads](docs/attention-tiles.md#one-token-decode-with-grouped-queries) during decode.
- [Plan memory before a session starts](docs/architecture.md#memory-planning-and-recovery) with `ft_memory_plan`, set a budget, and recover from failed allocations.
- Add a [causal trace lab](docs/causal-trace.md), a [solver checkout sample](samples/solver_checkout/README.md) and isolated [Qwen4 reference kernels](docs/qwen4.md#reference-kernels). Qwen4 generation remains unsupported.

## 1.3.0

- Skip the vocabulary projection with `ft_prefill_features` or `decision_model --head-only` when only a learned decision is needed.
- Add the [local decision model API and batch example](docs/decisions.md). Fit an in-memory classifier over a frozen backbone, compare next-token probabilities and defer uncertain choices.

- Check one [Qwen4 BF16 layout and per-layer embedding lookup](docs/qwen4.md) without loading the whole table. Generation remains unsupported.

## 1.2.0

- Speed up [attention over longer contexts](docs/attention-tiles.md) in the parallel F32, F16 and Q8 cache paths. Expand projection checks across input tile boundaries.
- Add an [offline routing and continuation benchmark](docs/runtime-trial.md) with a matched CPU comparison against llama.cpp and Ollama.
- [Pause and resume local research](docs/agent-sessions.md#pause-and-resume). Inspect queued work, verify files before reattaching and review each branch's source labels and inference costs.
- Skip tied document matches in grounded mode. Graph imports in `pi` now use bounded relative paths.

## 1.1.0

- Add [local document and graph retrieval](docs/agent-sessions.md) to branching `pi` conversations. Inspect excerpts and team reviews, require evidence before generation and export the board.
- Restrict file access after imports, disable tools for planners and reviewers, and reject incomplete drafts and ambiguous verdicts.
- Reuse Q6_K coefficients across prompt columns. See [measurements and limits](docs/inference-comparison.md#q6_k-prompt-projections).
- Add the [Lava probability viewer](docs/guide.md#lava), plain text and a stationary SVG mode.
- Add scale-safe signal statistics and optional review in the numerical routing example.
- Accelerate Q8_K activation conversion and prevent reciprocal overflow
  for tiny blocks. Fused normalization and reference conversion now
  share the same cutoff. Extremely small inputs may change results.
- Add a [numerical tool example](example/route_numerics.f90) and
  [native CPU measurements](docs/inference-comparison.md).
- Display large token rates and standard deviations in scientific notation
  when fixed decimals would overflow a benchmark column.

## 1.0.2

- Benchmark labels describe what was checked. The comparison uses stable
  full-vocabulary KL and rejects nonfinite values. Decode timings carry
  no inferred parity verdict.
- Fix a host/device rounding difference in attention and prevent spurious
  overflow in SiLU and SwiGLU. Last-bit changes to softmax tails can affect
  close token choices. Regenerate saved caches for numerical comparisons.
- Add a standard Fortran example for comparing a matched prompt with an
  external logit fixture. See [Gorgon Halo measurements](docs/gorgon-halo.md)
  for the validated compiler flags, limitations and llama.cpp baselines.
  The downloadable binaries remain CPU builds.

## 1.0.1

- **Choose new output names.** KV saves, chat transcripts, team traces and
  session exports now fail if the destination already exists. Chat and pi
  discard input longer than 2048 bytes and accept the next command.
- Snapshot loads check the exact byte count and reject nonfinite values in
  F32 and F16 data and Q8_0 scales. A shorter prompt now discards stale
  cached positions before saving. Use trusted local caches only.
- KL diagnostics retain the log normalizer for large common logit offsets.
  Raw differences still count toward the parity gate. Invalid values and
  tolerances fail the comparison.
- The calculator returns an error on nonfinite intermediates, including
  when embedded in a program with IEEE traps enabled.
- The conda recipe uses the activated compiler and archiver. A separate
  Fortran program checks the installed module and library.

## 1.0.0

The first stable tag packages the standard Fortran 2018 library and CLI.
Build from source with fpm or use the [platform binaries](https://github.com/pueo-labs/fortransformer/releases/tag/v1.0.0).
The [installation guide](packaging/README.md) covers checksums, source,
compiler runtimes and module compatibility.

### Changes since RC6

- Speculative sampling now preserves small proposal probabilities and keeps
  both caches aligned on rejection, cancellation, end tokens and completion.
  Seeded continuations can change after this correction.
- Saturating the negative SwiGLU tail avoids an overflowing intermediate.
  Short prompts allocate only the active prefill columns. The default tile
  limit remains 64.
- Signature creation refuses to overwrite an existing file. Use a new output
  name. Offline tests include independent NIST key and signature digests.
- The investigator reconstructs verified actions and charges the saved budget
  once. Old journals are refused. Start a new session with the current format.
- The optional [workbench](samples/chat_workbench/README.md) adds local
  streaming chat, private transcript export, scoped review and citations.
- Linux x86_64, Windows x86_64 and macOS arm64 artifacts run a checked
  synthetic model in clean jobs. The [candidate run](https://github.com/pueo-labs/fortransformer/actions/runs/49315740510)
  also exercises the workbench on all three systems.

### Reading the evidence

The [numerical review](docs/review.md) links the new experiments and limitations.
[Oracle receipts](docs/parity.md) and [hardware measurements](docs/benchmarks.md)
retain their original models, compiler options and revisions. No new GPU family
or registry listing is claimed. No model weights are distributed.

# Development history

Completed waves, moved here from the [roadmap](ROADMAP.md). Entries keep the
wording and measurements recorded when each wave closed.

## Wave 0: scaffold (done)

- fpm project, hello-world app, one smoke test including an `access="stream"` round trip, CI that builds and tests.

**Exit:** `fpm build` and `fpm test` pass in CI.

## Pre-Wave 1 gate: guardrails and architecture (done)

- Adopt `AGENTS.md` and one-line `CLAUDE.md` ([#1](https://github.com/pueo-labs/fortransformer/issues/1)).
- Enforce the language rule in CI ([#10](https://github.com/pueo-labs/fortransformer/issues/10)): strict `-std=f2018 -Wall -Wextra`, `-Warray-temporaries` warning report on kernel modules, and an automated check (written in Fortran) that rejects `iso_c_binding`, `bind(c)`, `!$omp`, `!$acc`, `omp_lib`, library-routed `matmul` flags, and `matmul`/`dot_product`/`sum` in reference-path modules.
- Pin the parity oracle and document the reference build and fixture registry ([#7](https://github.com/pueo-labs/fortransformer/issues/7), [docs/parity.md](docs/parity.md)).
- Stand up the pure-Fortran synthetic fixture generator foundation ([#12](https://github.com/pueo-labs/fortransformer/issues/12)) so `fpm test` stays 100% offline with zero Python or network dependencies.

**Exit:** CI rejects deliberate language-rule violations, passes on `main`, and builds cleanly under strict Fortran 2018 flags.

## Wave 1: read the file (GGUF inspector) (done)

- Parse the GGUF header, metadata key/value pairs and tensor table with standard unformatted stream reads into memory. No `mmap`.
- Little-endian and big-endian files, and split files (`split.count`, `split.no`, `split.tensors.count`).
- No unsigned integers in standard Fortran: counts and offsets are held in 64-bit signed integers with a checked range, bytes are widened before shifting.
- `fortransformer info model.gguf` prints architecture, hyperparameters, vocabulary size, and the tensor table (name, shape, type, offset).

**Exit:** the output for the fixture family (stories260K, stories15M in F32, Q8_0 and Q4_0, the big-endian variants and the split variant) matches llama.cpp's `gguf_dump.py` field for field, and a truncated or corrupt file fails with a clear error instead of a crash.

## Wave 2: the tokenizer comes first (done)

- SentencePiece-style tokenizer read from the model file's own vocabulary: greedy score-ordered merges, byte fallback, BOS handling, detokenizer.
- Invalid UTF-8 is handled by a hand-written decoder.

**Exit:** 100% of the paired `.inp`/`.out` cases for `ggml-vocab-llama-spm` in the llama.cpp repository pass, and a fuzz run of random strings (mixed scripts, emoji, digits, whitespace runs, invalid UTF-8) shows zero mismatches against `llama-tokenize`.

## Wave 3: F32 forward pass, greedy decoding (done)

- RMSNorm, RoPE (normal adjacent-pair layout), attention with minimal grouped-query attention (GQA) mapping (`H` query heads, `H_kv` KV heads) and an F32 KV cache, SwiGLU feed-forward, residual adds, final norm, and output projection, F32 weights, greedy sampling only. Minimal GQA lands here rather than Wave 5 because `stories260K` already has 8 query heads and 4 KV heads.
- Plain, equation-readable sequential loops in the reference path with explicit parentheses and `real64` accumulation where the reference requires it ([docs/math.md](docs/math.md)). `matmul`, `dot_product` and `sum` are absent from the reference path and are measured only as labeled benchmark rows in Wave 8. Each kernel's header comment states the equation and the reference function it must agree with.
- Declare weight arrays in file/ggml order: `ne[0]` is the first Fortran index and is contiguous, so each matvec output walks contiguous column memory and no transpose is applied on load. The mapping and source cites are in `docs/research.md`.
- Each kernel lives in a clean module contract ([docs/architecture.md](docs/architecture.md)) with its own unit test against the reference, while keeping hot-path `pure` inner procedures in the same module as their `do concurrent` drivers so Wave 10 offload compilers do not require directives.
- A slow, obviously correct forward pass is kept as the test oracle for every later optimized path.
- Opt-in `--dump-ops` and one-token trace diagnostics allow inspecting token IDs, an intermediate checkpoint, and winning vs. runner-up logits from the same run while keeping default CLI output simple.
- Checked-in synthetic fixtures and small permitted goldens keep `fpm test` 100% offline with no copy of llama.cpp. llama.cpp remains a development-time source of reference goldens only.
- Every run ends with a plain-text summary: model file and hash, compiler version and rounding-relevant flags, token counts, parity status and timing (format sketched in [docs/heritage.md](docs/heritage.md)).

**Exit:** on `stories260K` (8:4 GQA, context 2048) and `stories15M` (6:6 MHA, context 128), per-op dumps and final logits meet stated T0/T1/T3 tolerances, an 8:4 GQA vs. explicitly duplicated KV property test passes, and greedy output over a fixed prompt/generation corpus within each fixture's declared context (no silent context shifting) is identical to llama.cpp in the reference configuration, with any ties classified and listed.

## Wave 4: Q8_0 and Q4_0 (done)

- Comes next because `stories15M` already has Q8_0 and Q4_0 variants and uses the SentencePiece tokenizer from Wave 2, so quantized models become usable without waiting for BPE or a full F16 weight path.
- F16-to-F32 elemental decode of block scales, using `ibits`, `ishft` and `transfer`, tested exhaustively across all 65,536 binary16 inputs (and boundary-complete Fortran encode coverage). This is only the scale codec, not an F16 weight or KV-cache path.
- Fused dequantize-and-dot kernels. Activations are quantized to Q8_0 the way llama.cpp does it (`nint` / round-half-away-from-zero), because "dequantize to float and multiply" does not compute what llama.cpp computes on quantized weights.
- Unpack blocks with `ibits`, `ishft`, `iand` and `transfer` over raw byte arrays using offset arithmetic (no `sequence` derived types). There are no unsigned types in standard Fortran: widen bytes before shifting, and do not use `-funsigned`.

**Exit:** greedy parity on `stories15M` Q8_0 and Q4_0 against llama.cpp in the F32-KV reference configuration, with the parity ladder and tie rule applied.

## Wave 5: byte-level BPE, NEOX RoPE and instruct-model features (done; plus Qwen3 QK-Norm)

- Byte-level BPE with hand-written pre-tokenizer scanners (no regex engine) and a generated Unicode category table pinned to the version llama.cpp uses.
- NEOX (split-half) RoPE variant, bias adds, tied embeddings (detected from the tensor table when `output.weight` is absent), and a hard-coded chat template for one instruct model.
- Exercises the Wave 3 GQA path on a BPE instruct model with non-2:1 head ratios (such as 15:5 on `SmolLM2-360M-Instruct` or `SmolLM2-135M`).

**Exit:** the paired vocabulary tests for each BPE family supported pass, and the Wave 3 parity table is published for one small BPE GQA fixture model.

## Wave 6: half-precision weights and KV cache (done)

- F16 and BF16 weights, F16 KV cache with round-to-nearest-even conversion, tested exhaustively. Reuses the Wave 4 scale decoder.

**Exit:** parity against llama.cpp's default configuration (F16 KV cache).

## Wave 7: K-quant weights (done; plus Q5_0)

- Q4_K together with Q6_K, because a `Q4_K_M` file contains several tensor types. Activations quantized to Q8_K for the K-quant dot-product type.

**Exit:** greedy parity on one K-quant model, and KL divergence against llama.cpp's own run of the same file reported.

## Wave 8: single-core speed (done)

- Vectorizable loops (compiler vectorization reports read each time), load-time repacking, cache blocking for prefill. Those standard-Fortran steps come before any compiler-specific flags or later extras.
- The reference and parity build does not use `-ffast-math`. `-O3` and `-march=native` may be used in speed measurements. A labeled speed-only row may add `-ffast-math` (or similar contraction flags) only if that row still prints its parity status; it is never the published default.
- The plain hand-written loop version of each kernel (the reference path in [docs/math.md](docs/math.md)) is the baseline. The `matmul`, `dot_product` and `sum` intrinsics are measured as separate labeled rows and are never the default, because they are compiler-supplied kernels. A tuned kernel is kept only if it beats the baseline by a margin stated in advance, on every supported compiler, with parity unchanged. Otherwise it is deleted and the result is reported. llama.cpp's hand-written SIMD is expected to stay ahead of naive loops; that is not a reason to relax the language rule or the parity gate.
- `fortransformer bench` prints prompt-processing and token-generation columns like `llama-bench`, plus the fraction of measured memory bandwidth achieved.

**Exit:** `docs/benchmarks.md` publishes a reproducible one-thread table: the same GGUF and the same machine, with a column for llama.cpp and a column for each of gfortran, Flang, and ifx or nvfortran when they are available. Every row carries its compiler, flags, file hash, llama.cpp commit, run-to-run spread and parity status. The README quotes only numbers that table supports.

## Wave 9: multi-core with standard Fortran only (done: verified on LLVM flang 23.1.7 up to 16 threads)

- Evaluated in Issue [#9](https://github.com/pueo-labs/fortransformer/issues/9) ([docs/benchmarks.md](docs/benchmarks.md) section 2.2): verified `do concurrent` thread scaling under LLVM `flang 23.1.7` (`-fopenmp -fdo-concurrent-to-openmp=host`) up to 16 threads and prototyped single-machine coarray tensor parallelism in `docs/spikes/coarray_tp_spike.f90`.
- Then threads partition output rows and never an inner reduction, so no `reduce` is needed.
- `do concurrent` and single-machine coarrays compared against each other.

**Exit:** the Wave 8 table is extended with threads-versus-tokens-per-second curves for both variants and for llama.cpp, with the share of llama.cpp shown at every thread count, and parity re-verified for each variant and compiler. The same write-up includes a fixed-size and a growing-size series, a single-thread baseline in absolute time, and spread.

## Wave 10: GPU backends from the same source (NVIDIA RTX 4090 full engine verified in #13 / Wave 22; AMD Gorgon Halo measured in Wave 31, GB10, Instinct and Intel open)

The language rule does not change. The source stays standard Fortran 2018 with `do concurrent` and coarrays. GPU support comes only from compile-only flags that make a compiler offload standard `do concurrent`: no CUDA Fortran, no OpenACC or OpenMP directives, no C, no vendor library. The flags and their sources, with what is verified and what is not, are in [docs/research.md](docs/research.md), section 8. One spike per vendor, each its own issue:

- **NVIDIA ([#13](https://github.com/pueo-labs/fortransformer/issues/13)):** **Verified full engine on RTX 4090 (`cc89`)** with `nvfortran 26.11-0 -O3 -Mnofma -Mbackslash -stdpar=gpu -gpu=cc89,mem:separate,nofma`: all 41 modules and all 29 `do concurrent` kernels compile cleanly to native CUDA kernels and pass across all 11 open-weight GGUFs up to 6.92B `OLMoE-1B-7B` (`nsys`-verified in [docs/benchmarks.md](docs/benchmarks.md) section 2.7). An optional DGX Spark (GB10, `cc121`, `-gpu=mem:unified`) run remains open.
- **AMD:** amdflang with `-fopenmp -fdo-concurrent-to-openmp=device`. The [Gorgon Halo run](docs/gorgon-halo.md) used Ubuntu's ROCm 10.2 distribution. Test Strix Halo and Instinct separately.
- **Intel:** ifx with `-fiopenmp -fopenmp-targets=spir64 -fopenmp-target-do-concurrent`, on whichever Intel GPU is available.
- **gfortran and Apple GPUs:** no supported path today (see research). Re-check each release; do not write code for either.

Design decisions, each stated up front so a spike can disprove it:

- **Kernels stay in the module that calls them.** Offload compilers constrain `do concurrent` bodies that call external procedures, and the usual fix is a directive, which the rule forbids. Hot-path kernels are `pure` procedures in the same module as the loop, with no polymorphism or pointers in the loop body. Unverified per vendor; the spikes decide.
- **Avoid host-device copies by using unified or managed memory** where the hardware has it: nvfortran `-gpu=mem:managed` or `-gpu=mem:unified`, AMD `HSA_XNACK=1` on parts that support it. Where the hardware has no shared memory, per-loop implicit copies are likely to dominate decode, and the table says so rather than hiding it.
- **Stream-I/O loader.** The loader reads into ordinary allocatable arrays, never `mmap`, so on unified-memory machines the weights are already visible to the GPU after a plain read, and on separate-memory machines the first offloaded loop pays the copy. The loader is the same code for every backend. Whether weights need to be allocated in a compiler-specific way to be GPU-visible is an open question for the spikes.
- **GPU parity is tolerance-based, not bit-for-bit.** Reduction order differs from the CPU reference, so the bit-identical rule stops at the CPU. The same ladder applies (per-op, then logits and KL divergence, then greedy), with tolerances derived from measured numbers and fixed before the GPU rows are published: first measure the CPU engine's per-op and logit error against llama.cpp at the pinned commit, then set the GPU tolerance as a stated multiple of that, and record the multiple. The tie rule is kept. The reference stays F32 KV, `-fa off`.
- **The published table gains GPU rows.** Columns for this engine per compiler and backend, and for llama.cpp's CUDA, HIP and SYCL or Vulkan builds on the same GGUF and machine, with parity status on every row. A backend whose spike fails gets a row that says why.

**Exit:** for each of NVIDIA, AMD and Intel, either a published row (same unchanged source, parity within the stated tolerance on stories15M, tokens per second next to llama.cpp's matching GPU build) or a written finding that the compiler cannot offload the source as written. Nothing in the default build changes.

## Wave 11: sampling and chat (done)

- Own seeded random number generator (the standard's `random_number` is processor dependent, so streams differ by compiler), temperature, top-k, top-p, min-p, repetition penalty, optionally Gumbel-max so that sampled runs reuse the greedy parity machinery.
- Interactive terminal chat for one instruct model.
- A plain output mode for screen readers: no cursor movement, no redraws, no spinners, no escape codes, and whole sentences printed at a time. It is selected by a flag, because standard Fortran cannot tell whether output is a terminal.
- Honest first run: when no model file is given, print one sentence saying which GGUF file to fetch and that the program never uses the network. A chat session starts with one line saying the model is small, makes things up, and should not be relied on for facts.

**Exit:** the same seed gives byte-identical output across two runs and two compilers, sampler unit tests check filtered distributions against exact expected values. Parity with llama.cpp's sampler chain is explicitly not a goal.

## Wave 12: reproducibility contract (done: verified cross-compiler gfortran 16.2 == flang 23.1 1T/16T)

- State exactly what is claimed: for a given model file, compiler and instruction set, output does not depend on thread count or batch composition. The claim covers CPU builds only; GPU builds are tolerance-based (Wave 10) and are never listed as bit-identical.
- Two labeled modes: a reproducible mode with fixed reduction order, which is the default for parity, and a labeled fast mode with documented tolerances. No speed number is published without its mode and its parity status.
- Fixed reduction order for dot products and sums, no fast-math, no uncontrolled fused multiply-add, own `exp` where the system math library differs.
- Every flag that affects rounding is recorded in the run summary.
- Publish the cost of fixed reduction order as its own measurement.

**Exit:** a CI matrix of thread counts and compilers with bitwise-identical outputs. No determinism claim is made for any configuration that is not in that matrix.

## Wave 13: useful models on every supported backend (CPU release complete; GPU rows & packaging #35 follow Wave 10)

- Choose at least one current, useful open-weight model at the time of the wave (license checked, file hash recorded). Do not rely on a model name written down earlier.
- Run it in a supported K-quant, multi-core, on a CPU machine with large RAM (192 GB is the design point), and on every GPU backend that passed its Wave 10 spike. Weights and the KV cache must fit in host memory (or GPU-visible memory).
- Apply the full parity ladder against llama.cpp. Publish the compiler-matrix table versus llama.cpp (CPU, and its CUDA, HIP and SYCL or Vulkan builds for the GPU rows) and, where it can run the same or a fair comparison file, llm.f90.

**Exit:** `docs/benchmarks.md` has that table, with parity status on every row, enough detail to reproduce every run, and honest side-by-side numbers across every compiler and backend tested. The README quotes only those numbers.

## Wave 14: Sparse Mixture-of-Experts and next-generation architectures (Sparse MoE & Gated DeltaNet kernels done)

Dense decoder models (`llama`, `qwen2`, `qwen3`, `smollm3` NoPE, and `olmo2` / OLMo-3 post-norm + SWA), Sparse Mixture-of-Experts models (`olmoe` and `qwen3moe`), and O(1)-memory Gated DeltaNet recurrent attention kernels (`ft_deltanet`) are implemented and verified in 100% standard Fortran 2018:

- **Done (Sparse MoE):** 3D stacked expert streaming loader (zero extra peak RAM copy across all 9 quant formats), `real64` softmax router + stable top-k selection + optional F16-clamped weight renormalization (`qwen3moe`) + active-vs-total K18 roofline accounting. Verified offline (`test_moe`: T0 bit-exact `ref == opt == par` on quantized `olmoe` and `qwen3moe`) and live on official AllenAI `OLMoE-1B-7B-0125-Instruct-Q4_K_M.gguf` (`6.92B` total / `1.18B` active, `64` experts top-8, `8.9 tok/s` Wave 14 baseline before Wave 15 lifted it to `21.5 pp / 17.9 tg` on `flang 23` 16T, 64/64 SHA-256, exact 9/9 match up to a `0.0158`-margin certified tie).
- **Done (Agentic, Ontology, Constrained Decoding & PQC Integrity):** Pure-Fortran ReAct agent (`ft_agent`), blackboard Planner/Executor/Verifier bot team (`ft_team`), CSR Fortran ontology/knowledge graph (`ft_graph`), `pi`-style DAG session-tree REPL (`ft_pi`), `stdio` JSON-RPC 2.0 MCP & A2A servers (`ft_mcp`, `ft_a2a`), logit-level `--choices` & `--json-object` constrained decoding (`ft_constrained`), CNSA 2.0 SHA-512 & NIST FIPS 202 SHA3-256/SHA3-512/SHAKE256 (`ft_pqc_hash`), and full 27-suite ASan/UBSan + `-fcheck=all` adversarial security audit (`test_security_fuzz`).
- **Done (Gated DeltaNet kernels in Wave 18):** Constant O(1)-memory recurrent delta-rule update (`ft_deltanet_step_ref`, head-parallel `do concurrent` `ft_deltanet_step_dc`, multi-token `ft_deltanet_chunk_ref`), causal short depthwise 1D convolution + SiLU (`ft_conv1d_causal_step`), and per-head L2 Q/K normalization (`ft_l2_norm_heads_ref`). Full hybrid-model GGUF graph wiring (such as Per-Layer Embeddings / `qwen4exp`) awaits finalized upstream GGUF metadata conventions.

## Wave 15: Ceiling performance, L1-tiled K-quants, operator fusion, and async streaming (done)

Pushed 100% standard Fortran 2018 to its practical CPU ceiling while keeping T0/T2 parity, zero C, and zero directives, guided by controlled A/B benchmarking:

- **L1-resident `int8` nibble tiles + scalar `int32` inner reductions (`Q4_K`, `Q5_K`, `Q6_K`):** Replaced 8-lane array accumulators (`s0_8`/`aux32(0:7)`) with 32-byte L1-resident `int8` tiles and clean scalar `int32` inner reductions in `ft_kernels_opt` and `ft_kernels_par` (matvec, fused QKV/Gate+Up, and batched prefill matmul), unlocking AVX2 `vpmaddwd` vectorization on both `flang 23` (`7.02x` kernel speedup) and `gfortran 16` (`2.30x` kernel speedup) while preserving T0 bit-identity across `opt == par == batched_prefill` and T2/T3 parity vs `ref`.
- **Operator fusion for decode (`tg`):** Fused `RMSNorm + Q8_0/Q8_K` activation quantization (`ft_rmsnorm_quant_q8_0`, `ft_rmsnorm_quant_q8_k`) and `RoPE + F32/F16 KV-cache store` (`ft_rope_kv_store_f32`, `ft_rope_kv_store_f16`) into single L1-hot passes, verified T0 bit-exact against reference and lifting `Qwen3-0.6B-Q8_0` by `+10%`.
- **Persistent single-handle stream loader & F2018 `asynchronous="yes"` I/O:** Upgraded `ft_model_load` to keep one persistent open `ft_stream_t` per shard with O(1) `ft_stream_seek` (cutting `OLMoE-1B-7B` open/close syscalls from `3,222` to `1`), and added standard F2018 `asynchronous="yes"` primitives (`ft_stream_open_async`, `ft_stream_read_async`, `ft_stream_wait_async`) ready for future out-of-core layer streaming.
- **Empirical negative result logged:** 5-array load-time SoA repacking on x86-64 CPU was implemented, benchmarked, found to regress both throughput (`-14%` to `-33%`) and cold-start (`+3.5s` on `OLMoE-1B-7B`) due to multi-stream prefetcher/TLB pressure, and deleted cleanly per Wave 8 discipline.

**Done:** All 28 offline test suites pass (`gfortran 16` default/strict/reference/ASan+UBSan and `flang 23` 4T, zero array temporaries); live `flang 23` 16T benchmarks lifted `Q4_K_M` `pp32` by `2.35x - 3.00x` (`Qwen3-0.6B` `48.6 tok/s`, `Qwen3-1.7B` `23.0 tok/s`, `OLMo-2-1B` `24.5 tok/s`, `SmolLM3-3B` `11.1 tok/s`, `OLMoE-1B-7B` `21.5 tok/s`) and `tg32` by `1.24x - 2.01x` (`Qwen3-0.6B` `28.7 tok/s`, `OLMoE-1B-7B` `17.9 tok/s`), with 32/32 exact greedy parity on `Qwen3-0.6B-Q4_K_M` (full tables and receipts in [docs/benchmarks.md](docs/benchmarks.md)).

## Wave 16: Post-Quantum FIPS 205 Signatures, Scientific Tool Pack, Radix KV Cache, Namelist Decoding, and RTX 4090 Spike (done)

Extended the 100% standard Fortran 2018 ecosystem with post-quantum cryptographic provenance, scientific numerical tools, persistent prefix caching, Fortran-native constrained output, and live NVIDIA GPU offload measurements:

- **NIST FIPS 205 `SLH-DSA-SHAKE-128f` signatures (`src/core/ft_slh_dsa.f90`):** Pure-Fortran stateless hash-based post-quantum digital signatures (`PK=32 B`, `SK=64 B`, `SIG=17,088 B`, FIPS 205 Algorithms 1-24 over `SHAKE256`) with CLI `sign` and `verify` subcommands for GGUF weights and receipts. Verified byte-for-byte against an independent Python FIPS 205 reference (`PK = 23af6491dffad4b2fdf35249a5694e2ac4997d78465287e48e9989b7c259ab26`) with tamper detection across message, context, FORS/HT signature bytes, and public key.
- **Native Scientific Numerical Tool Pack (`src/core/ft_sci_tools.f90`):** Pure-Fortran `real64` `integrate` (adaptive Simpson quadrature), `solve` (Gaussian elimination with partial pivoting and backward residual), `fft` (radix-2 Cooley-Tukey FFT with Parseval check), and `units` (SI/engineering dimensional converter), wired into both the `agent` ReAct loop and the `mcp` JSON-RPC 2.0 tool server.
- **Content-addressed `SHA3-256` Radix KV-Prefix Cache (`src/engine/ft_kv_cache.f90`, `--kv-dir`):** Automatic longest-prefix lookup and persistent disk caching keyed by `SHA3-256(model_id || token_prefix)` with T0 bit-identical logits on warm prefix reuse.
- **Fortran `&namelist ... /` Constrained Decoding (`src/engine/ft_constrained.f90`, `--namelist`):** Logit-level finite-state machine restricting generated output directly to valid Fortran namelist input blocks for scientific simulation drivers.
- **Wave 10 NVIDIA RTX 4090 GPU Offload Spike (`docs/spikes/gpu_offload_spike.f90`, Issue #13):** Measured live with `nvfortran 26.3-0 -stdpar=gpu -gpu=cc89,mem:managed` and Nsight Systems (`nsys`) on RTX 4090: all 4 F32 `do concurrent` spike kernels + 4 F32 engine kernels in `ft_kernels_par.f90` offloaded cleanly (`2.10x` kernel speedup from coalesced `W_gpu(n_out,n_in)` layout, T0 `0` bit diffs under `-Mnofma`, `cos=2/sin=2/exp=1` max ULP), and the 3 exact `nvfortran 26.3` compiler blockers on quantized/cross-module `do concurrent` loops are documented in [docs/benchmarks.md](docs/benchmarks.md) and #13.

**Done:** All 29 offline test suites pass across `gfortran 16` (`default`, `strict`, `reference`, `release -Werror=array-temporaries`, ASan/UBSan + `-fcheck=all`) and `samples/maintenance_extract`.

## Wave 17: Modern Sampling Suite, Q8_0 KV Cache, YaRN RoPE, Prompt-Lookup Speculation, Imatrix, and Security/UX Hardening (done)

Brought modern `llama.cpp`-class decoding utilities and a deep adversarial security/bug-hunt/UX audit into 100% standard Fortran 2018:

- **`Q8_0` quantized KV cache (`FT_KV_Q8_0`, `--kv-q8`):** Per-32-element block `int8` + F16 scale KV storage delivering exact `3.76x` memory reduction vs F32 (`1.88x` vs F16) with T0/T2 `ref == par` kernels (`ft_attention_gqa_q8kv_ref` / `ft_attention_gqa_q8kv_dc`), `FTKV0001` snapshots, and `SHA3-256` radix cache reuse. Live `Qwen3-0.6B-Q8_0` perplexity matched exact `43.48%` top-1 and `73.91%` top-5 accuracy with only `+0.8%` PPL delta (`17.9386 -> 18.0895`).
- **Modern sampling pipeline (`src/engine/ft_sampler.f90`):** Added **DRY** (`--dry-multiplier`, `--dry-base`, `--dry-allowed-length`), **XTC** (`--xtc-prob`, `--xtc-threshold`), **Top-N-Sigma** (`--top-n-sigma`, temperature-invariant pre-softmax truncation), **Locally Typical Sampling** (`--typical-p`), **Mirostat v2** (`--mirostat-tau`, `--mirostat-eta`), and per-token **logit bias** (`--logit-bias`), all deterministic under `xoshiro128**`.
- **YaRN RoPE long-context scaling (`ft_rope_table_yarn_ref`, `--yarn-scale`, `--yarn-orig-ctx`):** Peng et al. (2023) wavelength ramp + attention temperature mscale with GGUF metadata auto-detection and exact identity when `yarn_scale == 1.0`.
- **Draft-free Prompt Lookup self-speculative decoding (`ft_generate_prompt_lookup`, `--lookup`):** N-gram context-matching speculative decoding with zero extra model RAM and exact byte-for-byte parity vs greedy baseline.
- **Importance Matrix calibration (`imatrix` / `ft_eval_imatrix`):** Per-layer `real64` squared activation energy and peak-to-RMS outlier channel calibration (measured `31.76x` massive-activation outlier on `Qwen3-0.6B` channel #36 across layers 3-27).
- **Adversarial security, bug-hunt, and CLI UX hardening:** Fixed Fortran non-short-circuit hazards in `chat`, `diff`, `ft_fixture_gen`, `ft_eval`, and `ft_constrained`; eliminated full KV deep-copy in `ft_kv_radix_save`; fixed list-directed `/` truncation in `units` (`m/s -> km/h`), negative-base exponentiation & `int64` `floor`/`ceil`, leading-`NaN` argmax, subnormal `1/d` overflow, leading-whitespace & Windows device-name path sandbox bypasses, iterated 10,000-round SHAKE256 passphrase KDF + `--passphrase-stdin` + mandatory `<expected_pk_hex>` in `verify`, chunked 1 MiB stdio readers & JSON-RPC `id` echo in `mcp`/`a2a`, `a2a --opt`, constrained-decoding leading-whitespace stalling, and synced `--help` across all 22 subcommands.

**Done:** All 30 offline test suites pass (73 files audited by `test_language_rule`) across `gfortran 16.2.0` (`default`, `strict`, `reference`, `release -Werror=array-temporaries`, ASan+UBSan+`-fcheck=all`), LLVM `flang 23.1.7` 4T, `samples/maintenance_extract --profile strict`, and live real-model QA smoke checks.

## Wave 18: Round-2 Bug Hunt, Security Hardening, CLI QoL, Gated DeltaNet, Safetensors v1, and Automated Release Builds (done)

Completed a second full adversarial bug-hunt, security review, and CLI QoL overhaul while landing the remaining pure-Fortran roadmap foundations:

- **Gated DeltaNet hybrid linear-recurrent attention (`src/kernels/ft_deltanet.f90`):** Constant O(1)-memory recurrent state (`ft_deltanet_state_t`), causal depthwise 1D convolution + SiLU (`ft_conv1d_causal_step`), per-head L2 Q/K normalization, `real64` reference oracle (`ft_deltanet_step_ref`, `ft_deltanet_chunk_ref`), and head-parallel `do concurrent` fast path (`ft_deltanet_step_dc`).
- **Pure-Fortran Safetensors v1 inspector & reader (`src/format/ft_safetensors.f90`):** Standard `access="stream"` parser with 100 MiB header cap, `int64` overflow & file-bounds containment checks, overlap/duplicate rejection, F32/F16/BF16/F64 tensor decoding, and automatic `.safetensors` detection in `fortransformer info`.
- **Automated multi-platform Release workflow (`.github/workflows/release.yml`, Issue [#35](https://github.com/pueo-labs/fortransformer/issues/35)):** Tag-triggered Linux x86_64 (`gcc:latest`) and macOS arm64 (`macos-15`) release binary builds with `fpm test` verification and `SHA256SUMS.txt` attachment.
- **Round-2 bug, numerics, security, and CLI QoL fixes:** Fixed `attn --kv-q8` unallocated crash (`ft_eval_attn_map`), multi-step ReAct agent KV-cache prefix desync (`ft_agent_run`), `int32` `size(dst)` overflow on >2 GiB stream reads (`ft_bytes`), unary minus precedence (`-2^2 == -4`, `exp(-x^2)`) in both math parsers (`ft_sci_tools`, `ft_agent`), Peng et al. (2023) YaRN RoPE dimension-index ramp (`ft_kernels_ref`), subnormal/NaN guards in Q8_0 KV, fused RMSNorm+quant, Q5_0 quant, sampler, constrained decoding, speculative decoding, `ft_bench`, and `ft_eval_probs`, O(N) strict-UTF-8 `ft_json_escape` & string-aware JSON scanner (eliminating key smuggling, A2A bare `"-"` IDs, double-escaped string IDs, and MCP CRLF errors), O(N) incremental Keccak radix KV hashing + F32 NaN snapshot rejection, GGUF split shard cap + terminal escape sanitization, `samples/maintenance_extract` OOB substring & int32 overflow fixes, `sign`/`verify` secret zeroization & dynamic CRLF-safe stdin passphrase reading, intermediate Windows device-name sandbox checks, and CLI QoL (`mcp --kv-q8`, `-V`, subcommand `--help`, unknown-option & missing-value errors across all 22 subcommands).

**Done:** All 31 offline test suites pass (77 files audited by `test_language_rule`) across `gfortran 16.2.0` (`default`, `strict`, `reference`, `release -Werror=array-temporaries`, ASan+UBSan+`-fcheck=all`), LLVM `flang 23.1.7` 4T, and `samples/maintenance_extract --profile strict`.

## Wave 19: Standalone Offline Companions (#52, #53, #54) and Round-3 Companion Hardening (done)

Built and independently verified three standalone Fortran 2018 companion packages under `samples/` over the public `fortransformer` library API (keeping core `src/`, `app/`, and releases strictly inference-only), followed by an adversarial bug and security hardening pass:

- **Offline corpus preflight & reproducible receipt (`samples/corpus_preflight/`, Issue [#52](https://github.com/pueo-labs/fortransformer/issues/52)):** Strict TSV manifest validation before model loading (in-memory TOCTOU-free parser, UTF-8, size, non-empty splits, Windows reserved path names, cross-split exact digest and `group_id` leak checks across `train`/`val`/`test`), deterministic privacy-preserving JSON receipts (`not_run` without weights), and independent-sequence `ft_eval_perplexity` scoring aggregated strictly as `exp(sum_nll / sum_scored_tokens)` (verified on `Qwen3-0.6B-Q4_K_M`: `weighted_ppl=1154.51` vs naive `unweighted_doc_mean=5608.23`).
- **Offline maintenance handoff investigator (`samples/handoff_investigator/`, Issue [#53](https://github.com/pueo-labs/fortransformer/issues/53)):** Deterministic BM25 retrieval, bounded read-only packet IDs, provenance-backed typed graph (`part_of`, `supersedes`, `blocks`) with `as_of` temporal filtering, host-validated typed agent loop (`search`, `read`, `neighbors`, `submit`, `abstain`) with hard `authorization_granted=false` enforcement, versioned `FTAGJ001` stop/resume journal with corruption checks, ID-only context-budget logs, and separate host verifier vs fixture oracle. Live `Qwen3-0.6B-Q4_K_M` (`flang 23` 8T `--par`) passed `3/3` oracle cases (`p17_two_hop_hold` via 7-step `neighbors -> read -> submit`, `2/2` verified citations, `v04_zero_gain`, `p99_missing_abstain`), while confirming the deterministic `lexical_plus_graph` / `rules_baseline` route matches `3/3` in `< 1 ms` and stays the default.
- **Opt-in Fortran 2018 model foundry (`samples/model_foundry/`, Issue [#54](https://github.com/pueo-labs/fortransformer/issues/54)):** Zero trainer code in core `src/` or `app/`. Implements a 1-block causal Llama F32 micro-decoder (`N_VOCAB=574` SPM-mergeable weather vocab) with exact analytical F64 backpropagation (`grad_rel_err=2.435e-7` across all 12 tensors), CPU AdamW, `FTFND001` checkpoint/resume (`< 1e-12` diff + NaN/negative-`v`/corrupt guards), portable little-endian F32 GGUF v3 export (`u8_to_i8` safe), and held-out weather-replay intent benchmark (`0.456s` wall, `15/24` vs `0/24` untrained, `8/24` unigram, `24/24` rules). Independently verified in both fresh `fortransformer` (`max_abs_logit_diff=1.179e-6`) and pinned `llama.cpp` (`llama-tokenize` 1-to-1 IDs and `24/24` exact greedy agreement). Go/No-Go: GO as standalone opt-in companion; NO-GO for core inference library.

**Done:** All 31 core offline test suites + all 4 standalone `samples/` packages (`maintenance_extract`, `corpus_preflight`, `handoff_investigator`, `model_foundry`) pass `--profile strict`, ASan+UBSan+`-fcheck=all`, `test_language_rule`, and LLVM `flang 23`.

## Wave 20: GPU-Offload Purity Across All 9 Quant Formats, Windows Release Builds, and Turnkey Packaging (#13, #14, #15, #35) (done)

Eliminated every known compiler blocker from the engine's `do concurrent` offload path in 100% standard Fortran 2018 and completed all in-repo packaging and 3-OS release deliverables:

- **GPU-offload-pure `do concurrent` kernels (`src/kernels/ft_kernels_par.f90`, `src/kernels/ft_deltanet.f90`, Issues [#13](https://github.com/pueo-labs/fortransformer/issues/13), [#14](https://github.com/pueo-labs/fortransformer/issues/14), [#15](https://github.com/pueo-labs/fortransformer/issues/15)):**
  1. Replaced all cross-module `pure` calls inside `do concurrent` (`ft_f16_decode_bytes`, `ft_bf16_decode_bytes`, `ft_f16_bits_to_f32_fast`, `ft_decode_u32`, `ft_v_expf_sse2_ref`, and `ieee_is_finite`) with self-contained same-module pure bit-arithmetic helpers (`ft_f16_bits_to_f32_dc` with zero static LUT and zero `scale()`/`ldexpf`, verified bit-exact over all 65,536 binary16 patterns; `f16_decode_bytes_dc`, `bf16_decode_bytes_dc`, `decode_u32_dc`, `v_expf_sse2_dc`), eliminating `NVFORTRAN-S-1074` and cross-TU device-linking hazards across `nvfortran`, `amdflang`, and `ifx`.
  2. Replaced `integer(int8)` scratch tiles and `int(..., int8)` narrowing inside all `Q4_K`/`Q5_K`/`Q6_K` `do concurrent` loops and `row_dot_quant_any` with fused zero-tile nibble unpacking, eliminating `NVFORTRAN-S-1058` (`pgf90_int1`) and per-thread GPU local-memory scratch arrays while matching peak `flang 23` AVX2 throughput (`65.56 ms` vs `65.63 ms` in controlled A/B) and preserving T0 bit-identity.
  3. Refactored `ft_matvec_f32_gpu_dc` from a dynamically indexed local array `a(0:7)` to 8 explicit scalar accumulators `a0..a7` + `select case (r)`, eliminating `NVFORTRAN-F-0000 gen_llvm_expr()` and GPU local-memory register spills.
  4. Added an automated offline GPU-offload purity gate in `test/test_par_dc.f90` enforcing `default(none)`, zero cross-module/host-runtime calls, and zero `int(..., int8)` narrowing across all 24 `do concurrent` loops in `ft_kernels_par.f90` and `ft_deltanet.f90`.
- **3-OS Release CI & turnkey packaging recipes (`.github/workflows/release.yml`, `packaging/`, Issue [#35](https://github.com/pueo-labs/fortransformer/issues/35)):** Added a `build-windows` job (`windows-latest`, MSYS2 UCRT64 `gfortran` + `setup-fpm`) producing a static standalone `fortransformer-windows-x86_64.exe` alongside `fortransformer-linux-x86_64`, `fortransformer-macos-arm64`, and combined `SHA256SUMS.txt`. Added syntax-validated upstream submission recipes in `packaging/fpm-registry/registry-entry.toml`, `packaging/conda-forge/recipe.yaml` + `build.sh`, `packaging/homebrew/fortransformer.rb`, and `packaging/README.md`.

## Wave 21: Modern 2026+ CLI UI/X and Zero-Ceremony Ergonomics (`1.0.0-rc6`) (done)

Polished the CLI and README experience to modern 2026+ developer ergonomics in 100% standard Fortran 2018 (zero C, zero dependencies, zero terminal ioctls):

- **Pure-Fortran UI/X primitives (`src/core/ft_ui.f90`, `test/test_ui.f90`):** Standard Fortran `achar(27)` ANSI SGR styling strictly respecting `NO_COLOR`, `CLICOLOR=0`, `TERM=dumb`, `--no-color`, `--plain`, and `--json`; portable ASCII context meter (`ft_ui_meter`), human-readable byte formatter (`ft_ui_human_bytes`), case-insensitive Levenshtein "Did you mean?" command suggestions (`ft_ui_suggest_command`), and `FORTRANSFORMER_MODEL` env resolution via standard `get_environment_variable`.
- **Zero-ceremony CLI shorthand & `ask` command (`app/main.f90`):** Direct `fortransformer model.gguf` (interactive chat), `fortransformer model.gguf "<prompt>"` (streamed one-shot), `fortransformer model.safetensors` (inspector), and `fortransformer ask "<prompt>"` with smart `--par` + auto chat-template defaults, live streaming, and compact dim telemetry footers, while preserving 100% backwards-compatible `run` parity defaults.
- **Upgraded interactive `chat` REPL:** Framed session header, styled `you>` / `assistant>` prompts, per-turn speed/context footer, visual `/kv` progress bar + memory footprint, live `/think on|off` and `/top-p` controls, session totals in `/stats`, and Markdown transcript export via `/save transcript.md` (alongside `.ftkv` binary snapshots).
- **Categorized welcome/help & README quickstart:** Scannable 4-group command overview, per-subcommand `--help` examples, clean README quickstart, and pure-Fortran vector SVG card (`docs/screenshots/wave21-modern-cli-rc6.svg`).

## Wave 22: Live Full-Engine NVIDIA RTX 4090 GPU Validation, `nsys` Profiling, and Batched Prefill Optimization (#13) (done)

Completed five live hardware validation and refinement rounds on an **NVIDIA GeForce RTX 4090** (`cc89`, 24 GiB, CUDA `13.4`) with **`nvfortran 26.11-0`** and **Nsight Systems (`nsys`)** from 100% unchanged standard Fortran 2018 source (zero CUDA Fortran, zero OpenACC/OpenMP pragmas, zero C, zero cuBLAS):

- **Full-engine compilation & 29 CUDA kernels:** All 41 `src/` modules and all 29 `do concurrent` loops (`ft_kernels_par.f90`, `ft_deltanet.f90`, `ft_math_portable.f90`) compiled directly to native `cc89` CUDA kernels with zero errors (confirming all three `nvfortran 26.3-0` blockers are gone).
- **Live GPU bugs caught and locked into offline CI (`test/test_par_dc.f90`):** Refactored `ft_matvec_f32_dc`, `ft_matvec_qkv_f32_dc`, `ft_matvec_gate_up_f32_dc`, and `ft_matmul_f32_dc` to 8 scalar registers `a0..a7` + `select case (r)` (fixing a `nvfortran` local-memory thread-mapping bug on non-multiple-of-8 `n_in` such as `stories260K` `d_ff = 172`); replaced `ieee_is_nan`/`ieee_positive_inf` in `ft_math_portable.f90` with pure IEEE-754 bit patterns (fixing a `.rodata` D2H segfault in `ft_swiglu_portable`); replaced empty `ft_eval_suite_result_t()` in `ft_agent.f90` and nested-block `use` in `test_wave17_llama_utils.f90`.
- **`nsys`-guided batched prefill & GPU/CPU speedup:** Switched WSL2 builds from `-gpu=mem:managed` to `-gpu=cc89,mem:separate,nofma` (`19x-38x` faster on WDDM), raised `FT_PREFILL_TBLK` from `8` to `64`, and added 1-launch batched causal GQA prefill (`ft_attention_gqa_batch_{f32,f16kv,q8kv}_dc`), cutting `Qwen3-0.6B-Q4_K_M` CUDA launches `5.0x` (`7,850 -> 1,578`), H2D PCIe traffic `2.04x` (`9.06 GB -> 4.44 GB`), and prefill attention GPU time `17.3x` (`137.5 ms -> 7.93 ms`). Measured live across all 11 open-weight GGUFs (`stories15M-q8_0` `1641.9 pp64`, `smollm2-135m` `189.2 pp64`, `Qwen3-0.6B-Q4_K_M` `92.4 pp64`, `Qwen3-0.6B-Q8_0` `89.4 pp64 / 58.14 GB/s`, `OLMoE-1B-7B` 6.92B MoE `6.1 pp64 / 4.8 tg16`), all 4 KV/deterministic modes, and 4 GPU unit suites (`DeltaNet`, `MoE`, `Wave 17`, `Wave 15`). Simultaneously lifted 16-thread `flang 23` CPU on `Qwen3-0.6B-Q4_K_M` to `55.0 +- 1.3 pp32 / 32.3 +- 0.6 tg32`.

## Wave 23. Sampling correctness and file safety

- Exercise the [sampling law](docs/math/04-decoding.md#speculative-verification-and-the-sampling-grid) and compare post-rejection logits against replay (#72).
- Keep both caches synchronized on cancellation and completion. Check batch start positions before addition.
- Preserve the scalar eight-lane tree, byte detokenization and portable SHA diagnostics from the local portability pass. New device results require a new trace.
- Refuse signature output collisions and test end-to-end verification and changed input (#73).

## Wave 24. Evidence and independent oracles

- Validate SLH-DSA key generation and the complete deterministic signature digest against [NIST ACVP](https://github.com/usnistgov/ACVP-Server/tree/c719d09ba78c58c8a2083f0967c23fafb2e088bc/gen-val/json-files) samples (#75).
- Reconstruct exact read spans, budgets and stall decisions. Reject old checkpoints (#66).
- Check the [methods corpus and neutral agent study](samples/handoff_investigator/README.md) with frozen queries, full rendered prompts, ordering controls and an offline GGUF comparison (#67, #68).

## Wave 25. Activation range, prefill study and release qualification

- Guard [binary32 exponential saturation](docs/math/01-numbers.md#binary32-exponential-saturation-on-the-activation-path) in vector blocks, scalar tails and deterministic code (#77).
- Compare two real quantized models at four tile widths, with packed projection controls. Keep the default ceiling and size the scratch to the actual prompt ([study](docs/prefill-study.md), #71).
- Qualify downloaded release artifacts in fresh jobs on Linux, Windows and macOS, including a generated model, checksum and missing-input checks (#35).

## Wave 26. Local workbench and stable distribution

- Keep the default terminal experience single-agent. Add an opt-in [chat workbench](samples/chat_workbench/README.md) with scoped threads, explicit export and source checks (#69, #70).
- Exercise installable modules, compare a same-budget control, and run a scripted walkthrough on Linux, macOS and Windows.
- Link compiler runtimes into the binaries, ship source and checksums, and separate [release evidence](CHANGELOG.md) from package listings (#35).

## Wave 27. Device measurement checks and package receipts

- Keep the [standalone probe](docs/benchmarks.md#gpu-offload-spikes-from-unchanged-fortran-2018-issues-13-14-15) synchronized with the three production procedures. Reject nonfinite results and any bit difference. Exercise every tail and signed ULP distances under checked CPU execution (#80).
- Verify the 1.0.0 Git dependency, published assets and source archive. Record the digest in the draft [package recipes](packaging/README.md) (#35).

## Wave 28. Continuous coverage and offline package checks

- Measure executable lines under `src/` with a separate unoptimized GCC test build. Require at least 80% overall and verify that every library source has coverage notes.
- Declare the existing `ft_` module prefix and inspect the local [fpm archive](packaging/README.md#local-registry-preview-on-main) in CI. Compare the packaged manifest with the checkout and reject model weights (#35).

## Wave 29. Numerical and file safety for 1.0.1

- Keep KL stable under independent logit offsets and guard the binary64 margin test (#84).
- Refuse existing output paths, discard oversized interactive commands and validate the exact cache extent, values and scales (#83). Compare a resumed short prompt byte for byte with a cold run.
- Preserve the caller's IEEE environment while reporting calculator overflow, including nonfinite intermediates (#85).
- Build with the activated conda compiler and verify the installed library with an independent Fortran consumer (#35).

## Wave 30. Verify the published 1.0.1 archives

- Compare every source file with the tag, check all six downloads against the release digests, and run the Windows and Linux binaries on the same real fixture.
- Rebuild the named source, test installed modules and the public Git dependency, and refresh the [downstream recipes and verification results](packaging/README.md#upstream-package-manager-recipes) (#35).
- Build the Linux conda package directly from the published archive. Keep Homebrew audit and external registry acceptance separate from local package checks.

## Wave 31. Gorgon Halo and recent model comparisons

- Measure supported models on one machine with host and mandatory device builds, full prompt logits, greedy IDs, trace counts and comparable llama.cpp HIP timings. Keep the [December Qwen4 server baseline](docs/gorgon-halo.md) separate.
- Correct the softmax tail and guard activation overflow without weakening bit-level tests. Limit benchmark agreement claims to measured positions (#88).

## Wave 32. December 8B task evaluation and release checks

- Run the 11 December 8B Q4_K_M fine-tune on both Fortran paths and llama.cpp HIP. [Record the six routing cases](docs/gorgon-halo.md#a-task-check-on-recent-weights), including the effect of supplying Qwen4 the label list.
- Print unusually large benchmark rates and spreads in scientific notation within the existing table width.
- Verify the 1.0.2 distribution, pin the [named source digest](packaging/README.md#upstream-package-manager-recipes) and test a fresh Git dependency. Keep downstream registry publication separate (#35).

## Wave 33. CPU inference and local numerical tools

- Share Q8_K activation rounding, check representable boundaries and compare complete logits before and after optimization on two Q4_K_M models.
- [Measure native CPU inference](docs/inference-comparison.md) against llama.cpp and test a bounded one-token router over an in-memory Fortran array.
- Follow up on [LFortran HIP compatibility](https://github.com/pueo-labs/fortransformer/issues/92) and [matched service and routing trials](https://github.com/pueo-labs/fortransformer/issues/93).

## Wave 34. Prompt projections, numerical review and probability views

- [Measure Q6_K coefficient reuse](docs/inference-comparison.md#q6_k-prompt-projections) on two compilers. Keep Q4_K unchanged after its regression. Further profiling stays in [#95](https://github.com/pueo-labs/fortransformer/issues/95).
- Compare single and reviewed choices over 36 numerical requests. Report incorrect calls and missed calls separately. Add a fixed-order reduction for resident arrays.
- Render the same next-token probabilities as [a lamp, still graphic or plain text](docs/guide.md#lava) without passing token text to the renderer.

## Wave 35. Local research sessions

- Combine document search, two-hop Fortran graph retrieval and team review in [branching conversations](docs/agent-sessions.md).
- Test the same facts and missing subjects with one answer and a reviewed answer. Record incorrect approvals and require distinguishing terms in grounded mode.
- Keep source access under operator control. Separate tool permissions, check source labels in code and expose the review transcript.

## Wave 36. Qualify the 1.1.0 distribution

- Check the [published downloads](packaging/README.md#upstream-package-manager-recipes), compare the source tree to the tag and update the draft registry and package recipes.
- Build a separate Fortran consumer against the tag and test selective retrieval and rejection of stale labels.

## Wave 37. Resume local research

- [Preserve the branch tree and pending work](docs/agent-sessions.md#pause-and-resume), verify source fingerprints on reattachment and keep tool observations separate from generated text.
- [Compare direct, reviewed and paired answers](docs/agent-sessions.md#branch-and-conflict-trial) on missing and conflicting records. Require a clear top match for grounded document lookups.

## Wave 38. Compare local decisions and longer generation

- [Reproduce a fixed routing trial](docs/runtime-trial.md) across Fortran, llama.cpp and Ollama. Compare cache counts, wrong actions, correct declines, direct numerical work and latency.
- Check the Fortran driver in offline CI, compare fresh and replayed logits, then measure 512-token input and 128 decode steps separately.

## Wave 39. Reduce attention cost on longer prompts

- [Measure the attention stage and compare value traversal](docs/attention-tiles.md) at 4, 64 and 512 tokens. Preserve every logit and ID in each cache format.
- Verify odd head sizes and sliding windows against the scalar reference. Exercise Q4_K and Q6_K projection tails, including a second tile.
- Qualify pause, restore and reattachment on all three 1.2.0 release platforms.

## Wave 40. Verify 1.2.0 distribution

- [Verify the published binaries and source archive](packaging/README.md#upstream-package-manager-recipes), use the exact tag in a clean fpm consumer and refresh the package drafts.
- [Compare host settings](docs/gorgon-halo.md#120-release-check) on one grounded task and exercise checkpoint tests with mandatory Radeon offload.

## Wave 41. Check Qwen4 BF16 layout and gather text embeddings

- [Check the December file](docs/qwen4.md) without allocating the weights. Verify all 882 tensor descriptors and 16 row addresses per token, including sequence boundaries and corrupt metadata.

## Wave 42. Fit small local decision models

- [Score typed choices](docs/decisions.md) with a trained linear head and a training-free token control. Keep a deferral separate from a predicted decline.
- [Freeze requests and scoring](docs/decision-protocol.md), compare Brier score, wrong calls and coverage across two label orders and publish the measured outcomes.

## Wave 43. Skip vocabulary work on learned decisions

- [Use final normalized features directly](docs/decisions.md#feature-only-prefill) for training and decisions. Require bit equality for single-token extensions, prefix reuse and batched prefill. Check that generation scores are cleared.
- Ship the decision library, offline examples and Qwen4 layout check in 1.3.0.

## Wave 44. Check the installed decision API

- Verify the 1.3.0 assets, [test the public decision API](packaging/README.md#upstream-package-manager-recipes) from an external fpm project and qualify the installed library separately in the local Linux conda package.

## Wave 45. Shorten the front page

- Move detail from the README and roadmap into linked documents and this history.

## Wave 46. Measure near-duplicate retrieval

- Compare six routes while [linked copies of a retired rule](samples/handoff_investigator/README.md#near-duplicate-pressure-on-the-same-reads) grow from 0 to 16.

## Wave 47. Trace one activation

- [Patch one residual vector](docs/causal-trace.md) between matched prompts and report the logit margin with controls, on a generated model and on `stories260K`.

## Wave 48. Check a stopped solver

- [Inspect a toy solver and compare two run logs](samples/solver_checkout/README.md) without a model. Real WRF output and a user study remain open.

## Wave 49. Isolate Qwen4 text kernels

- Add [reference kernels](docs/qwen4.md#reference-kernels) for the text blocks. A second reading of the pinned source found and fixed one rotary position error.

## Wave 50. Reuse work and plan memory

- Decode Q4_K coefficients once, group experts per tile and share cache rows between query heads. Bits stay the same.
- Plan session memory and return a status when an allocation fails.
- Test with threaded Flang and with address and undefined behavior checks on every change. Compile for NVIDIA GPUs when source files change.

## Wave 63. Saved state for linear attention models

- [x] Save the recurrent state and its mark beside the keys and values, in a second file version with the same checks (#144)
- [x] Store shared prompt starts at the latest position that can be continued
- [x] Compare resumed runs with uninterrupted ones bit for bit, for each way to keep keys and values

## Wave 62. Lists in typed output

- [x] Accept `array` with one item type and a required `maxItems`, as JSON and as a namelist (#146)
- [x] Compare every output of small list schemas with a separately built list, at every byte. This found a fault in the first version.
- [x] Read random namelists with lists back through the compiler and rebuild the same text

## Wave 61. Small weight types

- [x] Read `Q3_K`, `IQ4_XS`, `IQ4_NL` and `Q5_1` on the reference, single-core, parallel and batched paths (#145)
- [x] Match the C code of llama.cpp bit for bit on random bytes, in both byte orders, as an offline test
- [x] Replace the table lookup of IQ4 codes with selections that compilers can vectorize, four times as fast
- [x] Compare three published files with llama.cpp

## Wave 60. Tools that check the tools

- Run every command that `--help` lists on small generated models, in CI and on each release file before it is published. A command without a case fails the check. Its first run on hosted machines found that `agent` and `team` crashed in the threaded macOS build of Wave 58, before any release.
- Damage eleven kinds of input in a repeatable way and read them back under the memory checks. Every number in a model header becomes each awkward value in turn. The first version missed an old defect that was put back on purpose, and this one finds it.
- Check array bounds and string slices in the strict profile.
- Test pull requests on Windows and macOS with the release flags.
- Add a security policy and a guide for contributors.

## Wave 59. Linear attention

- Load the Qwen3.5 layout, with gated linear attention in most layers and gated full attention in the rest.
- Keep one bounded state for each linear layer, and compare prompts processed in tiles with single tokens bit for bit on four paths.
- Refuse saved states, drafts and layouts that the state cannot support.

## Wave 58. A better first hour

- Read every command as a newcomer would, on a machine without earlier files, and fix what stopped or misled.
- Move the help text to its own module and check mistyped options against it.
- Compute every embedding before printing, so a failure leaves no half JSON object.

## Wave 57. Whole registers

- Choose the integer loops of the K-quant kernels by the compiler options, and tell LLVM to fill whole registers in the x86_64 downloads.
- Work on four output rows for each pass over the activations, and on eight tokens at once after the integer sums.
- Test both loops in CI.

## Wave 56. Threaded downloads and faster K-quants

- Hold K-quant activations as 16-bit integers, handle several prompt tokens per unpacked block, and sum decode blocks whole.
- Publish Flang builds that use every core, tested in the release job on each system.
- Ask for file sizes through open files and replace files in place, because the Flang runtime on Windows cannot do either by name.
- Measure rounding noise in Q4_K_M and Q8_0 models.

## Wave 55. A second look at every input

- Review the command line and library for behavior that differs from what an option says, and every file format for hostile content. Fix 14 behavior defects and 8 security defects.
- Fuzz about 17,400 damaged files under a checking build. One file type could write outside an array.
- Add `test_untrusted` and command-line checks for the findings.

## Wave 54. LoRA adapters beside the base weights

- Add `scale * B (A x)` to every adapted projection on all compute paths, with the same bits alone and in a batch. Scale 0 and `ft_lora_free` give the base model's bits.
- Check names, shapes, types and values of the whole file before attaching anything. Give the embedding and the output separate factors when they share a matrix.
- Match llama.cpp within 4e-5 on 151,936 logits with a public rank 64 adapter. Find that the adapter does not fit the publisher's own GGUF files, whose normalization vectors were rescaled.
- Tie saved KV state to the adapter, its scale and the YaRN options.

## Wave 53. Expert models larger than memory

- Keep only the place of each expert in the model and give each workspace a bounded cache with least-recently-used replacement.
- Compare every budget with the loaded model bit for bit, over seven tensor types and byte orders and four compute paths.
- Measure OLMoE-1B-7B from 10 to 100 percent of its expert bytes with the system file cache limited. Reading takes 55 percent of the time at half the bytes on a 432 MB/s disk.

## Wave 52. Output a program can read

- Compile a JSON Schema subset into a byte automaton with a JSON or namelist layout. Refuse every unsupported keyword by name.
- Replace the loose JSON checker with the exact grammar and run every masked mode through one loop with a token byte table.
- Compare both with complete lists of valid output at every byte, a separate parser and the compiler's namelist reader.
- Measure accuracy and time with and without the constraint on 48 generated notes.

## Wave 51. Repeat a run

- Record a generation in a bounded text file and replay it on another build. Compare digests of every logit.
- Replace the last system math calls on the greedy deterministic path and pin its logits for every platform.
- Point the package recipes at the 1.4.0 source archive.
- Close batched decisions ([#124](https://github.com/pueo-labs/fortransformer/issues/124)) after measuring at most 1.3x to gain on CPU.
