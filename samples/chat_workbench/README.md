# Chat workbench

A plain terminal program in standard Fortran 2018. Use it from this directory.
The package depends on the neighboring handoff investigator and its public
fortransformer dependency by relative path. The main CLI stays unchanged.

## A first session without weights

Run `fpm test --profile strict`, then `fpm run --profile strict`. Paste these
lines or pipe them to the program. Choose a fresh filename each time.

```text
hello
/team P-17
/draft RETURN_TO_SERVICE
@researcher Find the blocking record.
/stop
/save review.tmp
/new
/open review.tmp
/resume
@verifier Check the original independently.
/show
/finish
/resolve
/finish
/quit
```

Expect a dispute. The first finish is refused. The newer work order
`WO-209@r2:L2` contains `HOLD ACTIVE`. The earlier clearance is superseded.
Only the lead can accept the common supported finding with `/resolve` and
finish the advisory handoff. A new draft or a direct instruction to a specialist
cannot clear a dispute. `/show researcher` and `/show verifier` each read the
versioned line from the original packet. `/status` prints the budget and next
action. `/history` displays all threads to the operator.

Use `/new` for a separate review. Try `/team V-04` and `/draft STANDBY_CLOSED`
for a positive control, or `/team P-99` for missing evidence. These are three
synthetic cases under a fixed date. No decision authorizes a real action.

## A local model

```sh
fpm run --profile release -- --model /absolute/path/to/Qwen3-0.6B-Q4_K_M.gguf
```

Start with ordinary conversation. Ask a follow-up, then run the same walkthrough.
The model is loaded once. ChatML and Llama 3 use the public chat formatter.
Other tokenizers get plain role labels. Greedy replies stream up to 64 tokens
in a context capped at 2,048 tokens or the model limit. Only a matching prefix
in the same thread reuses KV. The lead receives the shared cards. Each specialist
sees its own conversation and original evidence. Model output is text only.
The harness owns citations, decisions and read-only source actions.

Work pauses between complete turns. `/stop` and `/resume` operate at that boundary.
There is no raw-key interrupt or background worker. Lines over 2,048 bytes are
rejected. A session accepts 60 events. Save and use `/new` to start over.
There is no automatic file output. A save writes all threads, including any
quoted private text, to a new unencrypted local file. Keep it private.
Opening replaces the session only after validation. Use the same model bytes
and packet. The SHA-256 detects damage but supplies no proof of authorship.
Only reopen trusted transcripts. The bounded reader checks lengths and replays
accepted commands through the same read-only harness, checking observation
receipts and costs. It never executes file commands or asks a model to regenerate
a past reply. The session envelope is separate from standalone harness journals.

## What the control establishes

The single reviewer gets the same four source actions and 2,048 prompt-token
ceiling. It uses three actions for neighbors, read and submit. Splitting the
work uses four actions for two independent submissions. Both return
`HOLD_NOT_READY`. The verifier follows the original blocking edge and reads the
work order before comparing against the draft. Repeat messages reuse the
committed finding. These are deterministic fixture tests. The optional model
adds commentary, and its generation tokens are separate from the action budget.
The tests make no claim of superior multi-agent accuracy.
