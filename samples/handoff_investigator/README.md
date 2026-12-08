# handoff_investigator (Issue #53)

Offline Fortran 2018 maintenance handoff investigator companion over the public `fortransformer` library API. Demonstrates BM25 lexical retrieval, explicit provenance-backed typed graph traversal (`part_of`, `supersedes`, `blocks`) with `as_of` temporal filtering, a host-validated typed agent loop (`search`, `read`, `neighbors`, `submit`, `abstain`), versioned checkpoint journaling (`FTAGJ001`), token-budgeted context construction with ID-only logging, and separate host-verifier vs fixture-oracle scoring.

**Advisory boundary:** This companion **never authorizes equipment operation** (`authorization_granted` is enforced `false` by the host verifier).

## Build and verify

```sh
cd samples/handoff_investigator
fpm test --profile strict
fpm run -- --compare
fpm run -- --json
# Offline BYO-GGUF comparison against deterministic rules baseline:
fpm run --profile release -- --compare --model /path/to/model.gguf --opt
```

## BYO packet format

Supply `--packet <dir>` containing:
- `packet_docs.tsv`: `doc_id<TAB>rev<TAB>doc_type<TAB>effective_date<TAB>rel_path` (UTF-8 files <= 64 KiB, strictly relative paths).
- `packet_edges.tsv` (optional): `src_entity<TAB>relation<TAB>dst_entity<TAB>evidence_doc<TAB>evidence_rev<TAB>evidence_line<TAB>effective_date`.

## Measured ablation (`benchmark_version=1.0`, `Qwen3-0.6B-Q4_K_M.gguf`)

Measured offline on `flang 23.1.7` (`-O3 -fopenmp -fdo-concurrent-to-openmp=host`, `OMP_NUM_THREADS=8`, `--par`, `max_steps=8`, model SHA-256 `ac2d97712095a558...780d524a`, peak RSS `537,288 KB`):

| Case | `one_shot_lexical` | `lexical_plus_graph` / `rules_baseline` | `bounded_agent_loop_gguf` (`Qwen3-0.6B`) |
|---|---|---|---|
| `p17_two_hop_hold` | FAIL (`0/0` cites, misses 2-hop hold) | **PASS** (`2/2` cites, `0.000s`, `315` tok) | **PASS** (`2/2` cites, `7` steps, `2213/7` tok, `70.9s`) |
| `v04_zero_gain` | **PASS** (`1/1` cite, `0.000s`) | **PASS** (`1/1` cite, `0.000s`) | **PASS** (`1/1` cite, `3` steps, `505/3` tok, `18.5s`) |
| `p99_missing_abstain` | **PASS** (abstain) | **PASS** (abstain) | **PASS** (abstain, `1` step, `138/3` tok, `7.9s`) |

**Default-route takeaway:** Because deterministic `lexical_plus_graph` / `rules_baseline` matches the bounded GGUF agent loop (`3/3` oracle, `3/3` verified citations) in `< 1 ms` with zero model weights, the deterministic route remains the default for structured handoff packets; the bounded GGUF loop is opt-in via `--model`.
