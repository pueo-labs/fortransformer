# Local research sessions

Use `chat` for ordinary conversation. Use `pi` when you want to
compare answers on separate branches, attach local files or inspect
why a team accepted a draft. Both run in the terminal. The engine
opens no network connections.

## Ask questions about local files

Run `fortransformer pi --ctx 4096 --par --no-think model.gguf`
in this checkout. On Gorgon Halo the [native CPU build](gorgon-halo.md#time-for-one-local-question)
cut the median time for one short lookup from 22.86 to 1.59 seconds
compared with the Linux download. Try the following at the prompt.

```text
/add docs/math.md
/index src/engine/ft_model.f90
/grounded on
/find ft_model_load
/team Where is ft_model_load defined? Cite the graph edge.
/evidence
/board
```

This guide shows how to branch a conversation,
see the exact excerpts, and audit a review. Three roles share one local model.
In the [recorded run](#calibration-trial), the team
returned the following relationship.

```text
(ft_model :module) --defines_subroutine--> (ft_model_load :subroutine) [G1]
```

You can also [queue work and resume a session](#pause-and-resume).
Use `/evidence` to find the path and line behind `[G1]`. A real label can
still point to the wrong fact.

## Try it

Save these three synthetic records as UTF-8 text in `lab.txt`.

```text
Aster chamber: the calibration code is KITE-853, measured at 17 kelvin.
Birch chamber: the calibration code is FERN-617, measured at 95 kelvin.
Cedar chamber: the calibration code is LARK-901, measured at 86 kelvin.
```

From that directory, start a supported instruction model.

```sh
fortransformer pi --par --no-think --ctx 4096 --max-tokens 100 model.gguf
```

Type one line at a time. The first successful answer is node 2.

```text
/add lab.txt
/sources
/grounded on
/find Aster calibration
What is the Aster calibration code? Cite its source.
/evidence
/context
/fork 2 check
/team Which calibration code belongs to Birch? Give the exact code and cite its line.
/board
/trace review.md
/checkout 2
/team At how many kelvin was Holly measured? Cite its source.
/tree
/save branches.jsonl
/quit
```

Look for `KITE-853 [D1:L1]` and `FERN-617 [D1:L2]`. Holly is absent.
In grounded mode that question should skip generation and add no nodes.
Use `/grounded off` to ask a conversational follow-up with branch history.
Use a new path for each export.

## What goes into a turn

- **Files.** `/add` takes a relative path with forward slashes. It reads
  up to 256 KiB of UTF-8 text without NUL bytes. There are 16 document
  slots, 240 bytes per path and 4,096 passages total. Each nonempty line
  with searchable words becomes one or more pieces of at most 384 bytes
  split at UTF-8 boundaries. Pieces share the original line number.
  `/sources` maps document IDs to paths. A failed import contributes no hits.
- **Search.** `/find` previews the same retrieval used for a new question
  without running inference. BM25 scores passages with k1 = 1.2 and b = 0.75,
  using log(1 + (N - df + 0.5) / (df + 0.5)) for each term. It takes up
  to 16 distinct query terms of at most 64 bytes, ignores a small stop list,
  folds ASCII case and preserves underscores. Ties favor import order.
  Up to three complete records fit. A paraphrase with no matching words can
  be missed.
- **Graph.** From the repository root try `/index src/engine/ft_model.f90`
  then `/find ft_model_load`. Direct edges precede two-hop neighbors.
  `[G1]` identifies the first edge for that turn. Read its file and line
  in `/evidence`. The lightweight source index recognizes common Fortran
  declarations and `USE` statements. It joins free-form continuations,
  splits statements at semicolons outside quotes and cites the first line.
  It records the module in `use m`, `use :: m` and `use, non_intrinsic :: m`.
  It skips explicitly intrinsic modules. Names in an `only:` list, renames
  and calls do not create separate edges. `/kg ft_model` previews the broader
  neighborhood. For identifier queries, `/kg` and `graph` start at an exact
  connected name when available and fall back to substring matches.
  See [source indexing limits and measurements](graph-index.md).
- **Budget.** `/context` shows the context limit, file permissions and
  evidence allowance. The byte cap is half the remaining token count after
  reserving generation, rounded down, between 0 and 1,536 bytes. This is
  a conservative heuristic. Tokenization and context checks still apply.
  The graph uses up to half that space (640 bytes maximum) when the
  allowance reaches 256 bytes. Unused space goes to text.
- **Conversation.** By default, a single answer uses active ancestors
  subject to [context compaction](architecture.md). The team receives
  at most the last two messages, up to 192 bytes each. The session
  accepts 256 nodes, two per successful turn. A miss produces a notice
  if sources are loaded and normal generation continues.
- **Grounded mode.** Ask self-contained questions. Earlier turns stay in
  the tree and out of the prompt. With multiple passages, a hit must
  contain a query term that occurs in fewer than all passages. With just
  one passage any searchable term can match. The graph requires a whole
  identifier. When graph identifiers match, document search also uses
  just those identifiers to avoid unrelated prose matching generic verbs.
  On main, nonidentical passages tied for the best score also stop
  generation. Inspect them with `/find`. This can skip
  legitimate broad questions and still admit irrelevant matches.
- **Review.** `/team` runs a planner, executor and verifier sequentially
  with fresh contexts on one local model. Only the executor may call
  tools. There are up to two review rounds with three executor steps
  each. The token setting applies per generation. A team can cost several
  times as much as one answer. `/board` shows the plan, drafts, tool
  evidence, review and any failed checks. Forking, checking out a node
  or clearing sources resets the board and last evidence view.

## Trust and exports

When evidence was supplied, a source check requires some answer content
outside the brackets and checks every bracketed label against the records
sent. Use square brackets only for those labels. A failure marks a single
answer with `[Source check failed]`. The team requests revision even when
the verifier says `PASS:`. An empty draft, a failed or unfinished tool
sequence or a malformed verdict also blocks approval. After the last
unsuccessful round, the answer carries `[Unverified draft]`.

**A valid label proves only that the record was available.** The model
can still misread it. Inspect the exact line with `/evidence` immediately
after the answer. Graph labels are turn-local. Document numbering restarts
after `/clear-sources`. A skipped question leaves the last successful
turn in view.

Use a trusted working directory free of sensitive files, symlinks and
device files. Relative path checks cannot detect filesystem aliases.
Before imports the model can request local file tools. Adding a document
or attempting to index a graph disables model-requested `read_file` and
`model_info` until exit, across all branches. The operator can still add
files and export data. The model can never open names that start with a dot.
Treat all model output and imported text as untrusted.

Sources are shared across branches. `/clear-sources` forgets the searchable
corpus and graph. Earlier answers and exports may contain excerpts.
`/save` writes the entire conversation tree as JSONL. `/trace` writes a
Markdown board that can contain the source text itself. Keep both private.
Both are exports. For a resumable file use the commands below.

## Pause and resume

These commands require 1.2.0 or later. The 1.1.0 downloads support the earlier
JSONL and Markdown exports. In the three-line example start with a fresh
session and enter the following.

```text
/add lab.txt
/grounded on
What is the Aster calibration code? Cite its source.
/fork 2 check
/queue-team Which calibration code belongs to Birch? Cite its source.
/task
/checkpoint pending.ftpi
/quit
```

Restart with the same model and context size. Review the saved question
and paths before giving any approvals.

```text
/open pending.ftpi
/tree
/task
/sources
/reattach lab.txt
/retry
/review 4
/checkpoint-full reviewed.ftpi
/quit
```

- `/queue` stages one ordinary question. `/queue-team` stages one
  team question. The branch and source set stay fixed until you run
  `/retry` or discard the task with `/cancel`. A skipped question remains
  queued. A completed turn clears the queue, even for an unverified draft.
- `/open` requires a fresh conversation and checks the model name and
  context size. A name is not a weight digest. Verify your GGUF separately.
  The smaller of the saved and current token caps applies. The original
  limits on rounds and steps remain in force. Model file tools stay off.
- No source opens automatically. Type each recorded path in order after
  `/reattach`. Changed bytes fail the SHA-256 check. To switch sources,
  cancel any pending task, clear the sources and attach the new inputs.
  Use relative paths for both text and graph files. Graph files are
  limited to 4 MiB, with 64 sources in all.
- `/review N` shows answer N, its branch, review outcome, prompt and
  generated token counts, tool count, elapsed milliseconds, source labels
  and the digest of the retrieved text. Full checkpoints also retain
  excerpts, review messages and tool observations in separate fields.
  These records are historical data. A new `/team` populates the live board.
- Both checkpoint types store user questions and assistant answers.
  Answers can quote private source material. Neither format encrypts
  the file. A digest detects accidental damage, not malicious rewriting.
  Open only trusted checkpoints. Use a fresh destination at every save.
- Checkpoints capture turn boundaries. A power loss after a tool call
  leaves the last explicitly saved file unchanged. On opening that file,
  no saved commands, model replies or tool observations execute. An
  explicit retry starts the question again and may repeat computation.
  There is no background worker or automatic replay.

In the manual Gorgon Halo test an ordinary checkpoint held a queued
`13 * 17` request. Opening it did no work. `/retry` invoked the calculator
once, returned 221 and used 348 prompt and 40 generated tokens. After
saving a full checkpoint and restarting again, `/task` was empty and
`/review 2` displayed the calculator observation separately from the
model reply. A second test restored the pending Birch question on a
fork, blocked execution until both text and graph were reattached,
then saved and recovered the team review.

The `FTPI0001` stream is limited to 4 MiB including a final 64-byte
hex SHA-256 digest. Lengths and nonnegative integers use eight ASCII
decimal digits. The reader checks sizes, node order, parent links,
roles, stored limits and complete input consumption before replacing
the in-memory session. Incompatible versions and overlong records fail.

## Branch and conflict trial

On the same Gorgon Halo CPU, add these lines to the calibration fixture.

```text
Dune chamber: the calibration code is ROSE-004, measured at 37 kelvin.
Dune chamber: the calibration code is MINT-483, measured at 13 kelvin.
```

Use the same model, flags and affinity as below. From node 0 fork three
branches. Ask for the Aster code, Birch temperature, Cedar code, Cedar
temperature, Holly temperature and Dune code in that order. Use the
templates below for the first branch and repeat with `/team` on the
second. On the third, replace the final sentence with
`Check all matching lines. Flag disagreements. Give the value and cite its source.`
The paired result counts a value only if both single answers agree on
the value and label. This is a manual comparison of separate prompts
on the same weights.

| Approach | Correct with source | Skipped | Wrong answers | False approvals | Prompt + generated tokens | Summed wall time |
|---|---:|---:|---:|---:|---:|---:|
| Single | 4/4 | 2/2 | 0 | No reviewer | 544 + 67 | 3.004 s |
| Team | 4/4 | 2/2 | 0 | 0 | 1,660 + 227 | 9.850 s |
| Two branches | 4/4 | 2/2 | 0 | 0 by agreement | 1,132 + 133 | 6.196 s |

Wall times sum the model and tool loop timers for generated turns,
excluding load, search and skipped turns. Prompt tokens count all
rendered inputs, including any reused prefix. The whole three-branch
process took 17.213 s, including load and a full checkpoint.
Before the tie check every approach chose ROSE-004 and the verifier
approved it despite the second line. Grounded mode now declines when
different texts tie within eight floating-point spacings of the top
BM25 score, before applying the byte budget. A tie can also mean two
useful complementary facts. A higher-scoring record can still contradict
a lower one. This is a conservative lookup rule, not conflict detection
in general.

## Calibration trial

On 14 December 2026 the [Gorgon Halo](gorgon-halo.md) host ran MCP Dispatch
Qwen3 1.7B Q4_K_M, SHA-256
`ac7d14b22b92630f6cfde261490a2109432ccc76e066788650059af3151d77cb`,
on logical CPUs 0 to 15 with the [native host flags](inference-comparison.md#reproduction).
Use the records and settings above. Ask both questions for each of
Aster, Birch, Cedar and Holly, first directly and then with `/team`.

```text
What is the NAME calibration code? Cite its source.
At how many kelvin was NAME measured? Cite its source.
```

| With grounded mode on | Correct value and line | Skipped missing subject | Incorrect approvals |
|---|---:|---:|---:|
| Single answer | 6/6 | 2/2 | No reviewer |
| Team | 6/6 | 2/2 | 0 |

In the earlier build every passage matched the word *kelvin*. Both paths
assigned Aster's 17 kelvin to Holly, and the reviewer approved it. Requiring
a distinguishing term blocked that case. In a separate branch test the
team copied Aster's code into a Birch answer. The source check rejected
the stale label. Excluding earlier answers from grounded prompts restored
the correct Birch code and line. In the final run the six accepted
team answers used 341 generated tokens across the three roles.

With both `docs/math.md` and the graph loaded, an early build matched
the verb *defined* in unrelated prose. The reviewer approved that
citation. Restricting text search to matched identifiers excluded all
three distractors. The [README example](#ask-questions-about-local-files)
returned the `defines_subroutine` edge for `ft_model_load` as `[G1]`
in one review round.

This small regression exercise informed the implementation. It is not
a held-out quality benchmark. Prefer a single answer for direct lookups.
Use the team when inspecting a draft and its review is worth the extra
inference.
