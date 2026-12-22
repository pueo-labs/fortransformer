# Architecture and engineering standards

The [decision API](decisions.md#fortran-api) accepts ordinary feature matrices, including final normalized states from a frozen model. The separate head owns its fitted parameters. Token scoring uses a distinct vocabulary ID for each class. Neither route invokes tools.

This document defines how `fortransformer` is structured as a 100% standard Fortran 2018 library and CLI: the module dependency graph, public library contract, error handling, memory and workspace ownership, GPU-safe kernel placement, `fpm.toml` profiles, automated language-rule enforcement, and cross-platform rules for Linux and Windows.

Mathematical specifications live in [docs/math.md](math.md). Binary GGUF parsing rules live in [docs/gguf.md](gguf.md). Parity measurement and fixtures live in [docs/parity.md](parity.md).

## 1. Design principles

1. **100% Fortran across product, tests, fixture generation and rule auditing.** Everything under `src/`, `app/` and `test/` is standard Fortran 2018 (`-std=f2018`). Even the synthetic GGUF fixture generator (Issue [#12](https://github.com/pueo-labs/fortransformer/issues/12)) and the source-level language-rule checker (Issue [#10](https://github.com/pueo-labs/fortransformer/issues/10)) are written in standard Fortran and built by `fpm`. External reference tools (`llama.cpp`, `gguf_dump.py`) exist only as development-time oracles and are never required to build, test or run.
2. **Library first, thin CLI on top.** The inference engine is a reusable `fpm` library under `src/`. `app/main.f90` only parses CLI arguments, calls public library procedures, prints formatted summaries, and maps library status codes to process exit codes.
3. **Zero heap allocations in the token decode loop.** All activation buffers, attention scratch arrays and KV caches are allocated once when a session or workspace is initialized and reused across every decode step.
4. **No `error stop` in library code.** Library procedures under `src/` never abort the host process. Every fallible operation returns a structured `type(ft_status_t)` containing an integer status code and an actionable diagnostic message. Only `app/` and `test/` call `error stop` or exit non-zero.
5. **Two explicit compute paths, one oracle.** The slow, parenthesized sequential reference path (`ft_kernels_ref`) is kept permanently as the correctness oracle. Optimized CPU paths (`do concurrent`, blocked, multi-accumulator, coarrays) and GPU offload builds are verified against the reference path under class T2 before any throughput number is reported.
6. **Same-module `pure` kernels for directive-free GPU offload.** Offload compilers (`nvfortran`, `amdflang`, `ifx`) restrict or require directives for external procedure calls inside `do concurrent` loops. Hot-path inner routines stay `pure` inside the same module as their `do concurrent` driver, with no polymorphism (`class(*)`) or `pointer` variables in any kernel loop body.

## 2. Repository layout

```text
fortransformer/
  fpm.toml                     # Package manifest, zero dependencies, compiler profiles
  src/
    fortransformer.f90         # Public library facade (re-exports public API only)
    core/
      ft_kinds.f90             # Named iso_fortran_env kinds and numeric constants
      ft_status.f90            # Structured error codes and status_t helpers
      ft_bytes.f90             # K0: unsigned-safe byte/word/endian/stream + async I/O primitives
      ft_f16.f90               # K1: binary16/bfloat16 codecs and 65,536-entry LUT
      ft_sha256.f90            # FIPS 180-4 SHA-256 and compiler provenance helpers
      ft_pqc_hash.f90          # CNSA 2.0 SHA-512 and NIST FIPS 202 SHA-3 / SHAKE256
      ft_slh_dsa.f90           # NIST FIPS 205 SLH-DSA-SHAKE-128f post-quantum signatures
      ft_sci_tools.f90         # Real64 tools (integrate, solve, fft, units, signal statistics)
      ft_math_portable.f90     # <= 1 ulp portable exp / SiLU / SwiGLU / softmax
      ft_ui.f90                # NO_COLOR ANSI SGR styling, ASCII meter, typo suggestions, env lookup
    format/
      ft_gguf.f90              # GGUF v3 header, metadata, tensor table, split & 3D MoE loader
      ft_safetensors.f90       # Safetensors v1 binary inspector & F32/F16/BF16/F64 stream reader
      ft_utf8.f90              # Reference lead-byte UTF-8 table + strict decoder
      ft_unicode.f90           # Unicode letter, mark, number and punctuation ranges
      ft_bpe.f90               # Byte-level BPE pre-tokenizers and merge scanner
      ft_tokenizer.f90         # K16: SentencePiece & BPE tokenizers + UTF-8 streaming detok
      ft_chat.f90              # K17: auto-detected ChatML and Llama-3 chat templates
    kernels/
      ft_kernels_ref.f90       # K3, K4, K7-K13: exact reference path, YaRN RoPE, Q8_0 KV (zero intrinsics)
      ft_quant_ref.f90         # K2, K5: Q8_0, Q4_0, Q5_0 block decoders & fused dots
      ft_kquants_ref.f90       # K6: Q4_K, Q5_K, Q6_K, Q8_K super-block kernels
      ft_kernels_opt.f90       # Optimized CPU kernels (L1-tiled int8 K-quants, blocked matvec)
      ft_kernels_par.f90       # GPU-offload-pure do concurrent drivers, fused zero-tile K-quants, Q8_0 KV (zero pragmas)
      ft_deltanet.f90          # Gated DeltaNet O(1)-memory recurrent attention & causal conv1d
      ft_qwen4_ref.f90         # Isolated qwen4exp text kernels, not wired into the engine
    engine/
      ft_kv_cache.f90          # K10: F32 / F16 / Q8_0 KV cache, FTKV0001 and FTKV0002 snapshots, SHA3-256 radix cache
      ft_experts.f90           # Expert weights read on demand into a bounded cache
      ft_lora.f90              # LoRA adapters checked, loaded and kept beside the weights
      ft_model.f90             # Dense & Sparse MoE model weights, YaRN config, persistent stream loader
      ft_rng.f90               # K15: cross-compiler deterministic xoshiro128** RNG
      ft_receipt.f90           # Bounded text records of a run and step-by-step comparison
      ft_sampler.f90           # K14: DRY, XTC, Top-N-Sigma, Typical-P, Mirostat v2, logit bias, top-k/p/min-p
      ft_forward.f90           # Dense & Sparse MoE prefill/decode forward pass + trace hooks
      ft_speculative.f90       # Exact lossless draft+target & draft-free --lookup n-gram speculative decoding
      ft_schema.f90            # JSON Schema subset compiled to a byte automaton, JSON or namelist layout
      ft_constrained.f90       # Masked generation for --choices, --json-object, --schema and --namelist
      ft_agent.f90             # ReAct agent harness, real64 calculator, scientific tools, epoch compaction, eval
      ft_team.f90              # Blackboard Planner -> Executor -> Verifier bot team
      ft_graph.f90             # Compressed Sparse Row (CSR) Fortran ontology/knowledge graph
      ft_retrieval.f90         # Local UTF-8 passages, BM25 and citation checks
      ft_session_store.f90     # Bounded turn checkpoints, source approvals and receipts
      ft_pi.f90                # Branching terminal sessions, retrieval and team review
      ft_mcp.f90               # Zero-socket stdio JSON-RPC 2.0 MCP server (1 MiB chunked reader)
      ft_a2a.f90               # Linux Foundation A2A agent-card & stdio JSON-RPC 2.0 task server
    verify/
      ft_parity.f90            # T0-T3 metrics, flip-lemma tie classifier, parity summary
      ft_bench.f90             # K18: system_clock harness, STREAM probe, roofline, MoE active accounting
      ft_eval.f90              # ppl, probs --logit-lens, embed, diff, attn, imatrix, doctor, RFC 8259 JSON
      ft_fixture_gen.f90       # 100% Fortran synthetic dense & MoE GGUF fixture builder
      ft_terminal_svg.f90      # Pure-Fortran vector SVG renderer for validation screenshots
      ft_lava.f90              # CLI views of a read-only probability summary
  app/
    main.f90                   # CLI commands and direct shorthand
    ft_cli_stream.f90          # Streaming callback, kept out of the program so it needs no stack code
  example/
    minimal_generate.f90       # Minimal fpm library embedding example
    stream_and_probs.f90       # Streaming token callback and next-token probability example
    prefill_sweep.f90          # Prefill tile measurements
    release_fixture.f90        # Synthetic clean-host smoke model
  packaging/
    README.md                  # Draft fpm-registry, conda-forge, and Homebrew recipes (Issue #35)
  samples/
    maintenance_extract/       # Standalone external fpm consumer package (Issue #42)
    corpus_preflight/          # Offline corpus manifest validator & weighted PPL receipt (Issue #52)
    handoff_investigator/      # Offline maintenance handoff agent with BM25, graph & journal (Issue #53)
    model_foundry/             # Opt-in standalone F32 micro-decoder trainer & GGUF exporter (Issue #54)
    chat_workbench/            # Offline conversation and session workbench
    solver_checkout/           # Read-only checks for a stopped toy solver and two run logs (Issues #112, #115)
  scripts/
    verify_oracle.sh           # Development-time Linux llama.cpp R2 oracle verifier
  test/
    check.f90                  # Offline smoke and unit test driver (zero dependencies)
    test_language_rule.f90     # 100% Fortran static checker enforcing the language rule
    test_*.f90                 # 31 additional offline test suites (33 total, parity, PQC, MoE, GPU-purity, UI, fuzz)
  docs/
    spikes/                    # Standalone Fortran 2018 spikes (coarray_tp_spike.f90, gpu_offload_spike.f90)
    *.md                       # Design, math, research, parity, guide, heritage, benchmarks, screenshots
```

Modules are introduced only in the wave that needs them; no empty stub modules are committed ahead of their wave.

## 3. Module dependency DAG

Dependencies flow strictly downward from Layer 5 to Layer 0. No circular dependencies are permitted.

```mermaid
flowchart TD
  CLI["app/main.f90 (CLI)"] --> FACADE["fortransformer (Public API)"]
  FACADE --> ENGINE["Layer 3: ft_model, ft_kv_cache, ft_forward, ft_sampler, ft_speculative, ft_constrained, ft_agent, ft_retrieval, ft_team, ft_graph, ft_session_store, ft_pi, ft_mcp, ft_a2a"]
  FACADE --> FORMAT["Layer 1: ft_gguf, ft_safetensors, ft_utf8, ft_unicode, ft_bpe, ft_tokenizer, ft_chat"]
  FACADE --> VERIFY["Layer 4: ft_parity, ft_bench, ft_eval, ft_fixture_gen, ft_terminal_svg"]
  ENGINE --> KERNELS["Layer 2: ft_kernels_ref, ft_quant_ref, ft_kquants_ref, ft_kernels_opt, ft_kernels_par, ft_deltanet"]
  ENGINE --> FORMAT
  VERIFY --> FORMAT
  VERIFY --> ENGINE
  KERNELS --> CORE["Layer 0: ft_kinds, ft_status, ft_bytes, ft_f16, ft_sha256, ft_pqc_hash, ft_slh_dsa, ft_sci_tools, ft_math_portable, ft_ui"]
  FORMAT --> CORE
```

### Resolving the small-module vs. GPU-offload tension

`ROADMAP.md` calls for small, readable kernel contracts while Wave 10 targets directive-free `do concurrent` offload. Layer 2 separates reference, single-core optimized, and parallel kernels explicitly:

- `ft_kernels_ref` holds the slow, sequential reference kernels (K3, K4, K7 through K13, YaRN RoPE, and `Q8_0` KV attention) with zero calls to `matmul`, `dot_product`, or `sum`. `ft_quant_ref` and `ft_kquants_ref` hold the exact reference quantized block decoders and fused dots.
- `ft_kernels_opt` holds single-core SIMD-friendly CPU kernels (including L1-resident `int8` nibble tiles for `Q4_K`/`Q5_K`/`Q6_K`).
- `ft_kernels_par` holds all standard Fortran 2018 `do concurrent` parallel drivers (matvec, fused QKV/Gate+Up, batched prefill matmul, head-parallel GQA attention for F32/F16/Q8_0 KV, fused `RMSNorm+quant`, fused `RoPE+KV-store`, and scalar-register coalesced `W_gpu(n_out, n_in)` kernels) using self-contained same-module pure helpers and fused zero-tile K-quant unpacking with zero OpenMP/OpenACC pragmas, verified offline by `test_par_dc`'s GPU-offload purity gate.
- `ft_forward` selects `ref`, `opt`, `par`, or `deterministic` explicitly via logical flags, never by silent compile-time substitution.

## 4. Public fpm library API contract

To satisfy Issue [#12](https://github.com/pueo-labs/fortransformer/issues/12) (an embeddable Fortran library tested by an out-of-tree `fpm` consumer and [samples/maintenance_extract](../samples/maintenance_extract/README.md)), `src/fortransformer.f90` exports a cohesive, dependency-free public API:

- **Lifecycle and KV cache:**
  - `ft_model_load(path, model, status)` and `ft_model_free(model)`: bounded persistent-stream load of a single or multi-shard GGUF model (dense or Sparse MoE).
  - `ft_model_cache_init` makes the right cache for any model, with `ft_kv_cache_mark` and `ft_kv_cache_rewind` to return to an earlier token. Continue from the count that `ft_kv_cache_rewind` returns. A model with linear attention can only return to a mark or to the start.
  - `ft_kv_cache_init`, `ft_kv_cache_reset`, `ft_kv_cache_free`, `ft_kv_cache_bytes`, `ft_kv_cache_save`, `ft_kv_cache_load` (`FT_KV_F32`, `FT_KV_F16`, `FT_KV_Q8_0`), and `ft_kv_radix_key` / `ft_kv_radix_save` / `ft_kv_radix_load_longest`.
  - `ft_workspace_init(ws, hp, status, max_ctx)` and `ft_workspace_free(ws)`: single-shot allocation of all decode scratch buffers.
- **Format, cryptography, scientific tools, and terminal UI:**
  - `ft_gguf_inspect`, `ft_gguf_inspect_split`, `ft_gguf_free`, `ft_gguf_print_info`, `ft_safetensors_inspect`, `ft_safetensors_read_tensor_*`, and typed KV/tensor readers.
  - `ft_sha256_*`, `ft_sha512_*`, `ft_sha3_256_*`, `ft_sha3_512_*`, `ft_shake256_*`, and NIST FIPS 205 `ft_slh_keygen_*` / `ft_slh_sign*` / `ft_slh_verify*`.
  - `ft_sci_signal_stats`, `ft_sci_integrate*`, `ft_sci_solve*`, `ft_sci_fft*`, `ft_sci_convert_units` / `ft_sci_units_str`, `ft_deltanet_*` / `ft_conv1d_causal_step`, and `ft_ui_*` (`NO_COLOR` styling, ASCII meter, Levenshtein command suggestions, env model resolution).
- **Tokenization and chat formatting:**
  - `ft_tokenizer_load_gguf`, `ft_tokenizer_free`, `ft_tokenizer_encode`, `ft_tokenizer_detokenize`, `ft_tokenizer_is_eog`, `ft_detok_stream_init`/`push`/`flush`.
  - `ft_chat_detect_template`, `ft_chat_format_tokens` (`FT_CHAT_AUTO`, `FT_CHAT_CHATML`, `FT_CHAT_LLAMA3`), `ft_chat_opens_reasoning`, `ft_chat_drop_reasoning`, and `ft_chat_find_call` for the first tool call outside a thought.
- **Execution, sampling, speculative, and constrained decoding:**
  - `ft_forward_token_ref`, `ft_forward_batch_logits`, `ft_prefill_ref`, `ft_generate_greedy_ref`, `ft_generate_sampled_ref` (with `on_token` callback supporting cancellation and `ft_gen_stats_t` telemetry).
  - `ft_rng_seed` (`xoshiro128**`), `ft_sampler_params_t`, `ft_sampler_default`, `ft_sample_next_token` (DRY, XTC, Top-N-Sigma, Typical-P, Mirostat v2, logit bias, top-k/min-p/top-p, Gumbel-max).
  - `ft_generate_speculative`, `ft_generate_prompt_lookup`, `ft_generate_choices_constrained`, `ft_generate_json_constrained`, `ft_generate_namelist_constrained`, `ft_schema_compile`, `ft_generate_schema_constrained` ([typed output](schema-output.md)).
- **Evaluation, parity, roofline, and agentic harness:**
  - `ft_eval_perplexity`, `ft_eval_probs`, `ft_eval_logit_lens`, `ft_eval_embed`, `ft_eval_diff_logits`, `ft_eval_attn_map`, `ft_eval_imatrix`, `ft_print_doctor_report`.
  - `ft_compare_tensors`, `ft_compare_logits`, `ft_model_account`, `ft_stream_probe`, `ft_bench_print_table`.
  - `ft_documents_t`, `ft_documents_add`, `ft_documents_search`, `ft_documents_clear` and `ft_citations_valid` for [local retrieval](agent-sessions.md). The caller supplies the byte budget and can request selective matching.
  - `ft_agent_run`, `ft_eval_run_suite`, `ft_team_run`, `ft_kg_*` (CSR ontology graph), `ft_tree_*` / `ft_pi_repl`, `ft_mcp_*`, `ft_a2a_*`.

## 5. Error handling and safety boundaries

Untrusted or malformed GGUF files must never crash, hang or trigger an out-of-bounds read or absurd allocation.

```fortran
type, public :: ft_status_t
  integer(int32) :: code = FT_OK
  character(len=:), allocatable :: message
end type ft_status_t
```

Standard error codes (in `ft_status`):
- `FT_OK = 0`
- `FT_ERR_IO`: file open/read failure or unexpected EOF
- `FT_ERR_TRUNCATED`: file ended before the declared field or tensor span
- `FT_ERR_FORMAT`: bad magic, corrupt UTF-8 where strict decoding is required, misaligned offset, overlapping or out-of-bounds tensor span
- `FT_ERR_UNSUPPORTED`: unsupported GGUF version (e.g. v2), nested metadata array, unknown architecture, unsupported tensor type, or unsupported tokenizer pre-tokenizer
- `FT_ERR_LIMIT`: allocation cap exceeded, integer overflow in size calculation, or prompt plus generation exceeds declared context
- `FT_ERR_INVALID_ARG`: null/unloaded model, negative position, invalid sampler parameter
- `FT_ERR_CANCELLED`: caller requested clean stop between generation steps

Mandatory safety rules on all untrusted input:
1. Check `file_size` once via `inquire(unit=u, size=file_size)` in `int64` before allocating buffers.
2. Perform all element-count and byte-offset arithmetic in `int64` with explicit overflow guards before multiplying dimensions.
3. Verify `pos + needed_bytes <= file_size` before reading or allocating any string, metadata array or tensor buffer.
4. Reject any `uint64` field with bit 63 set (`val < 0_int64`) cleanly with `FT_ERR_LIMIT`.

### Memory planning and recovery

`ft_memory_plan` reports the bytes for weights, KV cache, workspace and prompt
scratch, plus the peak while loading, before the session allocates them. Load a
model with `header_only=.true.` to plan from its header alone. A `budget`
argument turns an oversized plan into `FT_ERR_LIMIT`. `ft_model_load` takes
`max_bytes` for the same check on weights. With [experts read on
demand](expert-cache.md), pass the cache size as `expert_cache`. An
attached [adapter](lora.md) counts as weights. Pass `all_logits=.true.` when prompt
lookup or `ft_forward_batch_logits` will score every position. The plan counts
array payloads. It
does not include the tokenizer, allocator overhead, thread stacks or the
program itself, so leave a margin.

Large allocations in the loader, workspace, cache and prompt path return
`FT_ERR_LIMIT` when memory runs out. The caller can free the session and
continue. Two limits remain. Linux may grant memory it cannot back and stop the
process later, and small temporary arrays still rely on the runtime.

CI runs the offline tests with address and undefined behavior checks. Two
broken programs must fail first, which shows that both checks work. The checks
cover only paths the tests reach.

A loaded model is read-only during inference, so sessions can share it. Each
session needs its own cache and workspace. With experts read on demand, only one
session at a time can use the model file. The library does not lock anything
and does not support two threads using one session.

### Cache and export boundaries

The native-endian `FTKV0001` header occupies exactly 100 bytes. It contains
eight magic bytes, six 32-bit integers (endian tag, format, layers, KV heads,
head width and used positions), a 64-byte model SHA-256 string and a 32-bit
prompt count. Exactly that many 32-bit IDs precede the K and V arrays.
For Q8_0, two binary16 scale arrays follow the signed bytes. The loader
checks the file length before allocating IDs and rejects exponent 31 in
half-precision values or scales. A failed payload read invalidates active
positions. Only positions in the matched prefix can be reused.

`FTKV0002` is for models with linear attention. After the same arrays come six
32-bit integers (layers, width, heads, channels, history length and marked
position), the state of each layer as binary32 values, and a second state if the
marked position is not -1. The loader requires the layout of the present model,
the exact file length and finite values.

The CLI checks the model digest. Library callers can disable this check by
passing a blank or all-zero digest. The digest identifies the model and
does not authenticate the cache contents. Explicit saves create new files.
Write and close failures return I/O errors and may leave a partial file.

The calculator saves the caller's IEEE environment while parsing an
expression, checks intermediate results for finiteness and restores the
environment before returning a status.

## 6. Fortran 2018 coding standards

Every file in `src/`, `app/` and `test/` follows these rules:

- **Strict typing and visibility:** `implicit none` in every module and program; `fpm.toml` enforces `implicit-typing = false` and `implicit-external = false`. Modules declare `private` at the top and list every exported symbol in `public :: ...`.
- **Explicit kinds:** all numeric declarations use `int8`, `int16`, `int32`, `int64`, `real32`, `real64` from `use, intrinsic :: iso_fortran_env`. Never use `real*4`, `double precision`, or bare `real`/`integer` for binary or numerical data.
- **Explicit `only:` imports:** every `use` statement uses an `only:` list so symbol origins are obvious at a glance.
- **Explicit `intent` and `contiguous`:** every dummy argument declares `intent(in)`, `intent(out)` or `intent(inout)`. Every hot-path array dummy argument uses assumed-shape `(:)` / `(:,:)` with `contiguous` so the compiler knows stride-1 layout and avoids copy-in/copy-out temporaries.
- **`pure` and `elemental` by default:** mark numerical helpers `pure` or `elemental`. Never add I/O inside a kernel; diagnostics flow out through optional buffers or caller-level callbacks.
- **No unsigned compiler extensions:** widen signed bytes with `iand(int(b, int32), 255_int32)` and mask 32-bit unsigned arithmetic in `int64` with `iand(x, z"FFFFFFFF"_int64)`. Never use `-funsigned`.
- **Explicit parentheses on reference sums and products:** preserve rounding order explicitly as specified in [docs/math.md](math.md).
- **Zero compiler warnings:** default CI builds must be clean under `gfortran -std=f2018 -Wall -Wextra -Wimplicit-interface -Wunused -Werror` (`--profile strict`). Kernel modules are also audited with `-Warray-temporaries` to catch hidden array copies.
- **Per-wave bug-hunt and security review rounds:** every wave undergoes an explicit adversarial bug-hunt pass (edge cases, rounding/tie boundaries, index conversions, memory ownership) and a security hardening pass (untrusted binary/text inputs, integer overflow, allocation caps, out-of-bounds offsets, strict error propagation) with regression tests committed before merging to `main`.
- **Documentation headers:** every module and kernel procedure starts with `!>` doc comments stating its contract, equation (for kernels), index convention (1-based Fortran vs. 0-based GGUF/llama.cpp), and pinned reference citation where applicable.
- **Clean attribution and typography:** no AI or tool attribution anywhere in source, comments, docs, commits, PRs or issues; no em dashes, en dashes or emoji in repository text.

## 7. Build profiles and language-rule enforcement

With `fpm` v0.13.0+ and v0.14.0 (`[features]` and `[profiles]`), compiler flags stay declarative in `fpm.toml` with zero Makefiles or CMake files for the Fortran product:

- **Default build (`fpm build` / `fpm test`):** standard Fortran 2018, zero dependencies, no C, no OpenMP directives, no extras module, no `-ffast-math`.
- **Strict profile (`--profile strict`):** `-std=f2018 -fcheck=all,no-array-temps -Wall -Wextra -Wimplicit-interface -Wunused -Werror`. Warnings stop the build, and a wrong array bound, a bad string slice or an unset pointer stops the program.
- **Reference profile (`--profile reference`):** `-std=f2018 -O2 -ffp-contract=off -Wall -Wextra -Wimplicit-interface -Wunused -Werror`. Used to generate and verify bit-exact/T0-T1 parity runs.
- **Release CPU profile (`--profile release`):** `-std=f2018 -O3 -Wall -Wextra` (still without `-ffast-math`; `-Warray-temporaries -Werror=array-temporaries` passes with 0 warnings).
- **Multicore and GPU builds** use explicit compiler flags, including `-fdo-concurrent-to-openmp=host` for Flang and `-stdpar=gpu` for NVIDIA. See the [compiler notes](research.md).
- **Optional extras module (off by default):** if an optional extras feature is ever added later, it lives in a single clearly isolated module (`src/extras/ft_extras.f90`) enabled only by an opt-in `fpm` feature that is never part of the default build.

### Optional extras module policy (Issue #10)

No extras module exists in the tree today. If one is ever introduced later, every addition follows these strict boundaries:

- **Single location and opt-in build:** All optional code lives in one module (`src/extras/ft_extras.f90`) excluded from the default `fpm build`, `fpm test` and `fpm run` targets via an off-by-default `fpm` feature. CI must build and test both without it (default) and with it enabled.
- **How to add to it:** Open an issue or PR stating why standard Fortran 2018 cannot express the capability, prove that the default build does not reference or link it, and document the opt-in build flag in `README.md`.
- **What must never go in it:** Anything required to load GGUF files, tokenize text, run the forward pass, verify parity, or pass `fpm test`; any network access, telemetry, or update check; any OpenMP/OpenACC directives; or any external BLAS, vendor linear-algebra library, or replacement compute kernel.

### Standards-flag note across compilers

The `-std=f2018` spelling in `fpm.toml` and CI is currently `gfortran`-specific (`[features.<name>.gfortran]`). When LLVM Flang and LFortran join the CI matrix in later waves, compiler-specific strictness flags will be added under their respective `fpm` feature subtables (or documented explicitly if a compiler has no Fortran 2018-only mode).

### Automated 100% Fortran language-rule auditor (Issue #10)

Instead of relying on shell regexes alone, `test/test_language_rule.f90` (standard Fortran 2018, zero dependencies, run automatically by `fpm test` and fed the full source tree in CI) audits `src/`, `app/`, `test/`, `fpm.toml` and `.github/workflows/*.yml` and exits non-zero on any violation:

1. **Banned in default source (outside any opt-in extras module):** `iso_c_binding`, `bind(c)`, `!$omp` / `!$acc` / `!$ ` directives, `omp_lib`, `cutensorex`, and vendor `convert=` in `open(...)`.
2. **Banned in `fpm.toml` and CI workflows:** `[dependencies]` table entries, `-fexternal-blas`, `-fexternal-blas64`, `-qmkl`, `-cudalib`, `-qopt-matmul`, `-funsigned`, and `cutensorex`. Documented compile-only `do concurrent` parallelization flags are permitted and explicitly logged when present.
3. **Banned in reference-path modules (`*ref*.f90` under `src/kernels/`):** calls to `matmul(`, `dot_product(`, `sum(`.
4. **Compiler strictness gate in CI:** CI runs `fpm test --profile strict`, `fpm build --profile reference`, and reports `-Warray-temporaries` warning counts on `src/` modules without blocking on temporaries initially.

## 8. 100% Fortran synthetic fixture generator (Issue #12)

Default `fpm test` must run completely offline with no Python, no network access, no downloaded GGUF weights and no llama.cpp binary. `src/verify/ft_fixture_gen.f90` (and its developer test driver) generates deterministic test artifacts directly in standard Fortran using `access="stream"`:

- **GGUF format fixtures:** valid miniature GGUF v3 files in both little-endian and big-endian byte order exercising all 13 metadata types (`0..12`), non-default alignments (`64`, `128`), asymmetric 2D tensors (`[5, 3]`) that immediately catch accidental transposition, multi-shard split metadata, and deterministic mutated copies truncated at every field boundary or injected with absurd counts/string lengths.
- **Numerical fixtures:** tiny hand-audited models and analytical inputs (exact binary16 all-65,536 decode table, binary32-to-binary16 rounding boundaries, exact small-integer asymmetric matvec test vectors `[1,2,4,8,16]`, `[-3,5,0,1,2]`, `[7,-1,3,0,-4]`, synthetic 8:4 and 15:5 GQA tests, exact SentencePiece equal-score tie tests).
- **Useful offline workload fixtures (Wave 13 / Issue #12):** deterministic synthetic maintenance notes generated from structured latent records using our own portable `xoshiro128**` PRNG (never compiler-dependent `random_number`), with separate development and held-out template families and separate answer keys.

## 9. Cross-platform development (Linux primary, Windows compatible)

Primary development, benchmarking and CI run on **Linux** (GCC 16.2 / LLVM Flang 23.1.7 / fpm 0.14.0), while checkouts and local editing also occur on **Windows**:

- **Line endings:** commit a `.gitattributes` file enforcing `text=auto eol=lf` for `.f90`, `.toml`, `.md`, `.yml`, `.sh` so Windows checkouts never introduce CRLF diffs or break text-scanning tests.
- **Stream I/O:** binary GGUF reads and writes use `access="stream", form="unformatted"` with explicit byte-level decoding, which behaves identically on Linux, macOS and Windows.
- **Paths and CLI:** avoid hardcoded `/` path construction inside `src/`; accept user-supplied file paths verbatim via `get_command_argument` and avoid shell assumptions in `src/`.
- **Compiler parity on Linux:** benchmarks, llama.cpp oracle comparisons and GPU offload spikes run on Linux where GCC 16.2, LLVM Flang 23.1.7, `nvfortran` 26.3-0 (tested on RTX 4090), `amdflang` 24.4.0 and `ifx` 2026.2 are first-class.
