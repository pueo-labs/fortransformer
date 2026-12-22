# Expert models larger than memory

A mixture-of-experts model uses only a few experts for each token. With
`--expert-cache`, the engine leaves the expert weights in the model file and
reads each one when it is needed, into a cache of the size you choose.

```sh
fortransformer run --par --expert-cache 1024 olmoe.gguf "Explain how a pump cavitates."
fortransformer ask --expert-cache 1024 olmoe.gguf "Explain how a pump cavitates."
```

The number is in MiB and covers expert weights only. The other weights, the KV
cache and the workspace are extra. **The result does not depend on the budget.**
Every logit has the same bits as with all weights loaded.

A budget too small for one token's experts is refused before generation starts,
and the message gives the smallest size that works.

## What it costs

OLMoE-1B-7B Q4_K_M is a 4.2 GB file, of which 3,720 MiB are experts. These runs
used 128 prompt tokens and 64 decoded tokens of this repository's README, F16
cache, and four Flang threads on a hosted runner. Its disk read 432 MB/s.

| Cache, share of expert bytes | Hit rate | Read per token | Decode, file already in memory | Decode, memory limited | Time spent reading, memory limited | Peak memory, limited |
|---:|---:|---:|---:|---:|---:|---:|
| all loaded | | | 6.93 tok/s | | | |
| 100% | 99.9% | 0.6 MiB | 7.07 tok/s | | | |
| 75% | 95.3% | 22 MiB | 6.69 tok/s | 5.49 tok/s | 21% | 3.44 GB |
| 50% | 85.3% | 69 MiB | 6.25 tok/s | 3.24 tok/s | 55% | 2.78 GB |
| 25% | 60.6% | 184 MiB | 5.17 tok/s | 1.37 tok/s | 81% | 1.65 GB |
| 10% | 0.0% | 465 MiB | 3.74 tok/s | 0.59 tok/s | 92% | 0.89 GB |

The operating system keeps recently read files in spare memory, which hides the
disk. In the "memory limited" columns a control group held the program and its
file cache together to about 1 GB above the cache size, starting from an empty
file cache. Those columns show what a model larger than memory costs. All ten
runs produced the same digest over every logit.

- **Reading dominates at 50% on this disk.** At 75% it takes a fifth of the time.
- A faster drive shifts these numbers. Read per token divided by your drive's
  speed gives the added time. A local NVMe drive has not been measured.
- Loading everything stays the best choice when it fits.
- With `--opt` or `--par`, prompts are grouped by expert, so each expert is read at most once for each
  layer and tile of 64 tokens. Limited runs processed prompts at about 6.5
  tokens per second against 10.9 when loaded.

This is one model, one text and one run for each row. Repeat it with
[`measure_experts`](../example/measure_experts.f90).

## From a program

```fortran
call ft_model_load(path, model, status, experts_on_demand=.true.)
call ft_workspace_init(ws, model%hp, status, max_ctx=2048)
call ft_expert_cache_init(ws%experts, model%experts, budget_bytes, status)
```

`ws%experts` counts hits, misses, bytes read and time spent reading.
`ft_expert_cache_min_bytes(model%experts)` gives the smallest budget, and
`ft_memory_plan` takes the budget as `expert_cache`. Call `ft_workspace_free`
when the session ends, because the cache keeps the model file open.

## Limits

- Fortran connects a file to one unit at a time, so a program can hold one
  expert cache for each model file. A second one is refused.
- The cache replaces the expert that was used longest ago. It does not read ahead.
- The file's size and header are checked again when the cache opens, and a short
  read stops with an error. **An edit to the weights that keeps the size and
  header is not detected.** Do not replace a model file while it is in use.
- `run` and `ask` have the option. Receipts, drafts and the other commands load every weight.
