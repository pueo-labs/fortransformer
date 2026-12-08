# corpus_preflight (Issue #52)

Standalone Fortran 2018 companion package validating explicit local corpus manifests before model loading and emitting deterministic, privacy-preserving evaluation receipts over the public `fortransformer` library API.

## Manifest contract (no format guessing)

UTF-8 TSV file with optional header `split<TAB>group_id<TAB>rel_path`. Blank lines and `#` comment lines are skipped. Every data row must have exactly 3 tab-separated fields:

1. `split`: one of `train`, `val`, `test`.
2. `group_id`: source-group identifier (`[A-Za-z0-9_.:-]+`).
3. `rel_path`: strictly relative path inside the manifest directory (no absolute paths, no `..`, no drive letters).

## Pre-model guarantees and explicit scope

Before loading any GGUF file, `cp_validate_manifest` rejects:

- Malformed manifest rows, invalid split names, or unsafe relative paths (`ERR_MALFORMED_MANIFEST`).
- Missing or unreadable files (`ERR_MISSING_FILE`, never treated as zero-valued observations).
- Empty or whitespace-only files (`ERR_EMPTY_DOC`) and any present split with zero usable documents (`ERR_EMPTY_SPLIT`).
- Non-UTF-8 files via strict `ft_utf8_decode_strict` (`ERR_INVALID_UTF8`).
- Documents exceeding `max_doc_bytes` (`ERR_OVERSIZED_DOC`).
- Exact document SHA-256 collisions spanning `train` and held-out (`val`/`test`) splits (`ERR_DIGEST_COLLISION`), even under renamed files.
- Source `group_id` collisions spanning `train` and held-out splits (`ERR_GROUP_COLLISION`), even when file bytes differ.

**Scope boundary:** This utility guarantees the structural, UTF-8, size, non-empty, exact-digest, and group-ID checks above. It does **not** perform semantic deduplication or external data provenance verification.

## Independent-sequence scoring and aggregation

When given `--model <path.gguf>`, each accepted document in `--split` is scored as an independent sequence via `ft_eval_perplexity` (resetting the KV cache between documents) and aggregated strictly as:

```
weighted_perplexity = exp(sum(total_nll) / sum(tokens_scored))
```

Never averaged across per-document perplexities, and never computed when `sum(tokens_scored) == 0` (`ERR_ZERO_DENOMINATOR`). Receipts contain zero volatile timestamps, zero absolute host paths, and zero raw document text. Without weights, `model_metrics` is `"not_run"`.

## Build and test

```sh
cd samples/corpus_preflight
fpm test --profile strict
fpm run -- --fixture
fpm run -- --fixture --json
# With a local BYO GGUF:
fpm run --profile release -- --manifest path/to/manifest.tsv --model /path/to/model.gguf --split test
```
