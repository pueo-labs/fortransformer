# Local research sessions

Use `chat` for ordinary conversation. Use `pi` when you want to
compare answers on separate branches, attach local files or inspect
why a team accepted a draft. Both run in the terminal. The engine
opens no network connections.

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
  declarations and USE statements. `/kg ft_model` previews the broader
  graph neighborhood separately.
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
  No qualifying evidence means no generation. This can skip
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
files and export data. Treat all model output and imported text as untrusted.

Sources are shared across branches. `/clear-sources` forgets the searchable
corpus and graph. Earlier answers and exports may contain excerpts.
`/save` writes the entire conversation tree as JSONL. `/trace` writes a
Markdown board that can contain the source text itself. Keep both private.
These are exports. [Resumable research sessions](https://github.com/pueo-labs/fortransformer/issues/97)
are separate work.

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
three distractors. The [README example](../README.md#ask-questions-about-local-files)
returned the `defines_subroutine` edge for `ft_model_load` as `[G1]`
in one review round.

This small regression exercise informed the implementation. It is not
a held-out quality benchmark. Prefer a single answer for direct lookups.
Use the team when inspecting a draft and its review is worth the extra
inference.
