# Release notes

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
