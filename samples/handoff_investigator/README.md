# handoff_investigator (Issue #53)

Offline Fortran 2018 maintenance handoff investigator companion over the public `fortransformer` library API. Demonstrates BM25 lexical retrieval, explicit provenance-backed typed graph traversal (`part_of`, `supersedes`, `blocks`) with `as_of` temporal filtering, a host-validated typed agent loop (`search`, `read`, `neighbors`, `submit`, `abstain`), versioned checkpoint journaling (`FTAGJ002`), token-budgeted context construction with ID-only logging, and separate host-verifier vs fixture-oracle scoring.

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

## Recovery and budget contract

A scripted checkpoint binds the packet, target, goal, as-of date and budget. Supply the same
committed prefix to resume. The harness reconstructs read-only observations, checks each
canonical step including its requested span, costs and observation digest, then continues
with the next action. Version 1 journals lack spans and are refused. Store checkpoints
locally as private data. They include action arguments and are neither encrypted nor
authenticated. An interrupted write can invalidate the file. Recovery rejects a partial file.

`hi_build_context` counts the whole rendered candidate including wrappers, labels, special
tokens and BOS with the live tokenizer. The scripted path labels estimates explicitly.
Contradictions take priority over current records, then superseded history. A conflict
that cannot fit stops the turn. The model gets a neutral list of choices, the number
of hits and neighbors and an unread ID. `hi_commit_action` executes and records a typed
action, with separate step, prompt and no-progress limits. Replay is for scripted actions.
The optional live model selects a route. The host still constructs and verifies the verdict.

## Neutral action selection (benchmark 2.0)

Windows x86_64, gfortran 16.2, fpm release, `--par`, context 512, default budgets,
model SHA-256 `ac2d97712095a558e31573f62f466a3f9d93990898b0ec79d7c974c1780d524a`,
template skeleton SHA-256 `56ff96b9a1dc16ea7902fdce0875bc10ccfce47be2a450e7912db8762027963e`.
The skeleton substitutes placeholders for the evidence context, ID and counts.
One local run of `--compare --model ... --par` gave these results.

| Query | Lexical | Rules with graph | GGUF result | Prompt / output tokens | Seconds |
|---|---|---|---|---:|---:|
| P-17 | Miss | 2 verified citations | False abstention | 119 / 3 | 17.459 |
| V-04 | 1 citation | 1 citation | False abstention | 230 / 2 | 33.323 |
| P-99 | Abstain | Abstain | Correct abstention | 107 / 3 | 16.543 |

The graph and rules rows share an implementation. Keep that deterministic default.
The older routing instructions below gave the model the next action, so those scores
cannot establish independent planning. The compiler also reported floating-point
overflow and underflow flags on process exit. This run measures decisions only.
Wave 25 traced the overflow to the [activation path](../../docs/math/01-numbers.md#binary32-exponential-saturation-on-the-activation-path).
After the fix, the three cases completed with invalid, divide-by-zero and overflow traps enabled.

## Numerical methods retrieval experiment

Run `fpm test test_methods --profile strict`. Six documents include the compiled
`hi_methods.f90` source, immutable notes, competing updates and a small outline.
At x=1 the centered sine derivative has leading truncation error proportional to h^2.
The test checks the error ratio when h goes from 0.01 to 0.005. At h=2^-56 both
abscissas round to 1 in binary64 and the computed derivative vanishes. This makes the
changed caveat testable. Only a supporting line counts. The oracle never drives retrieval.

Nine fixed probes cover historical and updated guidance, a same-date disagreement,
a paraphrase, duplicate headings, a changed condition reached by exact reference,
a lexical hit, a stale reference and an absent concept. Each route gets up to four
source-line reads per question. Separate simulated import dates and reversed input
orders produce identical decisions. Times below are a single Windows gfortran 16.2
strict run in both orders. Packet construction took 1.748 and 0.866 ms.

| Route | Correct / 9 | Supported stops / 3 | Reads | Evidence bytes | Estimated tokens | Query ms |
|---|---:|---:|---:|---:|---:|---:|
| BM25 | 4 | 2 | 8 | 445 | 112 | 1.098 / 1.052 |
| BM25 and outline | 5 | 2 | 9 | 487 | 122 | 1.173 / 1.169 |
| Outline and typed two-hop links | 9 | 3 | 15 | 930 | 233 | 1.284 / 1.314 |

Bytes count the consumed evidence lines before framing. Estimates divide by four and
round up. The index scan is included in query time. Local references suffice for the
within-document cases. The graph supplies time-sensitive cross-document support.
The fixture uses explicit rule lines and treats competing active rules conservatively
as conflict. It cannot establish general semantic retrieval quality. No embedding
checkpoint is assumed. None of the questions calls for corpus-wide summaries of the
kind studied in [GraphRAG](https://www.microsoft.com/en-us/research/publication/from-local-to-global-a-graph-rag-approach-to-query-focused-summarization/).

## Near-duplicate pressure on the same reads

Run `fpm test test_duplicates --profile strict`. The fixture adds 0 to 16 linked near-copies of
the old rule. It also has a correction, a binary32 caveat with the same rule text as the correction,
a forward-difference rule, a dissent dated while the copies were live and two conflicting current
records. Ten questions cover four dates, three evidence kinds and two absent topics. They were
committed before the first run and did not change. Each question gets four source-line reads and
512 rendered bytes, including the citation and newline. The expected claims only score results.
A conflict counts only when both disagreeing lines were read.

The first three routes are the ones above. Three more isolate what helps:

- **Guarded links** use the same packet calls with sixteen candidates and one hop per call.
  They require every query word in the document and abstain when evidence was left out.
- **Labeled links** also skip a linked line whose declared claim was already read.
- **Unit index** sorts declared rule, condition and change lines by method, precision and claim.
  It reads one live source line per claim. Every revision keeps its own entry.

Correct answers out of ten, shown as forward / reversed input order:

| Route | 0 copies | 2 | 4 | 8 | 16 |
|---|---:|---:|---:|---:|---:|
| BM25 | 3 / 3 | 3 / 3 | 3 / 3 | 3 / 3 | 3 / 3 |
| BM25 and outline | 8 / 8 | 8 / 8 | 6 / 6 | 6 / 6 | 6 / 6 |
| Outline and typed two-hop links | 10 / 10 | 7 / 8 | 5 / 6 | 5 / 6 | 5 / 6 |
| Guarded links | 10 / 10 | 8 / 9 | 8 / 9 | 8 / 9 | 4 / 5 |
| Labeled links | 10 / 10 | 10 / 10 | 10 / 10 | 10 / 10 | 4 / 5 |
| Unit index | 10 / 10 | 10 / 10 | 10 / 10 | 10 / 10 | 10 / 10 |

At eight copies, again forward / reversed. Eight questions have source lines to deliver:

| Route | Lines delivered / 8 | As-of correct / 4 | Unsupported | Reads | Rendered bytes | Query ms |
|---|---:|---:|---:|---:|---:|---:|
| BM25 | 2 / 2 | 0 / 0 | 0 / 0 | 15 / 15 | 593 / 593 | 10.8 / 11.6 |
| BM25 and outline | 4 / 4 | 1 / 1 | 2 / 2 | 11 / 11 | 650 / 650 | 12.3 / 10.8 |
| Outline and typed two-hop links | 4 / 5 | 0 / 1 | 1 / 1 | 15 / 15 | 978 / 988 | 12.7 / 12.3 |
| Guarded links | 7 / 8 | 2 / 3 | 0 / 0 | 19 / 19 | 1250 / 1260 | 15.2 / 15.6 |
| Labeled links | 8 / 8 | 4 / 4 | 0 / 0 | 16 / 16 | 1004 / 1004 | 16.8 / 14.7 |
| Unit index | 8 / 8 | 4 / 4 | 0 / 0 | 10 / 10 | 813 / 813 | 1.0 / 0.9 |

Index entries take 884, 1156, 1428, 1972 and 3060 bytes at the five levels. Sorting eight
copies took 1.8 / 2.4 ms. Times come from one strict gfortran 16.2 run on a shared Windows
machine and cover ten questions, averaged over ten passes. An earlier run was up to about
twice as fast. BM25 tokenizes the packet on every query, so these times do not measure a tuned index.

The existing links do not withstand this pressure. Two live copies already exhaust the reads or
look like a conflict. From four copies, retired records fill the four search hits. The correction
is then missed, and a condition question is answered from the binary32 caveat. Wider candidate
lists and guards remove the unsupported answers. Declared claim labels then recover every answer
through eight copies, without the index. At sixteen, the sixteen-entry packet lists fill and both
guarded routes abstain on more questions. The index avoids those lists and uses fewer reads.

The index therefore stays in the test as a comparator, and nothing was added to `src`. The label
does most of the work, and here it is correct by construction. A wrong label could hide a
disagreement, so labels guide reading and the answer still cites a source line. The absent-topic
questions did not separate the routes. This small synthetic fixture does not show that labels can
be extracted reliably or that the result holds for real notes.

The unit split follows the decouple-before-grouping idea in [xMemory](https://arxiv.org/abs/2602.02007).
Related work studies [overlapping document versions](https://arxiv.org/abs/2609.11572) and
[outdated evidence overriding correct answers](https://arxiv.org/abs/2609.31342). Neither method is
implemented here.

## Historical guided ablation (`benchmark_version=1.0`, `Qwen3-0.6B-Q4_K_M.gguf`)

Measured offline on `flang 23.1.7` (`-O3 -fopenmp -fdo-concurrent-to-openmp=host`, `OMP_NUM_THREADS=8`, `--par`, `max_steps=8`, model SHA-256 `ac2d97712095a558...780d524a`, peak RSS `537,288 KB`):

| Case | `one_shot_lexical` | `lexical_plus_graph` / `rules_baseline` | `bounded_agent_loop_gguf` (`Qwen3-0.6B`) |
|---|---|---|---|
| `p17_two_hop_hold` | FAIL (`0/0` cites, misses 2-hop hold) | **PASS** (`2/2` cites, `0.000s`, `315` tok) | **PASS** (`2/2` cites, `7` steps, `2213/7` tok, `70.9s`) |
| `v04_zero_gain` | **PASS** (`1/1` cite, `0.000s`) | **PASS** (`1/1` cite, `0.000s`) | **PASS** (`1/1` cite, `3` steps, `505/3` tok, `18.5s`) |
| `p99_missing_abstain` | **PASS** (abstain) | **PASS** (abstain) | **PASS** (abstain, `1` step, `138/3` tok, `7.9s`) |

**Default-route takeaway:** Because deterministic `lexical_plus_graph` / `rules_baseline` matches the bounded GGUF agent loop (`3/3` oracle, `3/3` verified citations) in `< 1 ms` with zero model weights, the deterministic route remains the default for structured handoff packets; the bounded GGUF loop is opt-in via `--model`.
