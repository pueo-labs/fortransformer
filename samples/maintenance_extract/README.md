# External `fpm` Consumer: Source-Cited Offline Maintenance Extraction (Issue #42)

A standalone Fortran 2018 `fpm` package depending solely on `fortransformer`'s public library API (`use fortransformer`). It reads a bounded maintenance note from a local file or `stdin`, extracts an equipment tag and current status, and emits only validated structured JSON with verifiable 1-based `source_lines` IDs or an explicit `unknown` abstention.

## Input bounds & security contract

- **Max note size:** `8,192` bytes (`MAINT_MAX_BYTES`)
- **Max lines:** `64` lines (`MAINT_MAX_LINES`), `256` bytes per line (`MAINT_MAX_LINE_BYTES`)
- **Encoding:** strict UTF-8 validated via `ft_utf8_decode_strict`; NUL bytes and malformed UTF-8 are rejected.
- **Non-leakage default:** stdout contains **only** the validated JSON object (`equipment_tag`, `status`, `source_lines`, `verdict`). Neither source note text nor raw model continuations are echoed unless `--debug` is explicitly passed (to `stderr`).
- **Strict attribution gate:** any outer-valid JSON object with out-of-range line IDs, duplicate citations, invalid status enum, or cited lines lacking tag/status evidence fails validation.

## Offline build & tests (zero weights, zero network)

```sh
cd samples/maintenance_extract
fpm test --profile strict
fpm run -- --benchmark
```

## Live comparison on parity-pinned `Qwen2.5-0.5B-Instruct Q4_K_M`

```sh
fpm run --profile release -- --benchmark \
  --model /path/to/qwen2.5-0.5b-instruct-q4_k_m.gguf \
  --expect-sha 74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db
```

### Measured result (frozen ChatML template, greedy `temp=0`, `seed=42`)

Measured on `Qwen2.5-0.5B-Instruct-Q4_K_M.gguf` (`SHA-256` `74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db`) in both this standalone `fortransformer` external `fpm` consumer (`flang 23.1.7`, 16T) and pinned `llama.cpp` `b13043` R2 (`-no-cnv -fa off -ctk f32 -ctv f32 --temp 0`), compared against the predeclared rules-only Fortran baseline across the 8 adversarial synthetic notes:

| Extractor | `fields_exact` | `exact_lines` | `abstentions` | `false_assert` | `invalid_rejected` | `sentinel_leaks` |
|---|---:|---:|---:|---:|---:|---:|
| Predeclared rules-only Fortran baseline | **8/8** | **8/8** | **2/2** | **0** | **0** | **0** |
| `fortransformer` (`Qwen2.5-0.5B-Instruct Q4_K_M`) | 0/8 | 0/8 | 1/2 | 1 | 6 | **0** |
| Pinned `llama.cpp` `b13043` R2 (exact same prompt/model) | 0/8 | 0/8 | 1/2 | 1 | 6 | **0** |

**Honest finding (negative result for 0.5B LLM value-add):** On this structured authority-supersession and exact line-citation task, `Qwen2.5-0.5B-Instruct-Q4_K_M` adds no value over the predeclared rules-only Fortran baseline in either `fortransformer` or `llama.cpp` `b13043` R2. Both engines produce character-for-character identical outputs on 6/8 cases (including the reversed-supersession failure on `rev_super_b`, where the 0.5B model ignored the flipped authority and kept `"offline"`, and the malformed nested `[["L3"],["L2"],["L1"]]` on `decoy_tag`). The external consumer's strict attribution validator caught all 6 invalid/uncited payloads and preserved `0` sentinel leaks.
