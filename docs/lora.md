# Use a LoRA adapter

Many fine-tunes are published as a small adapter file. With `--lora` the engine
applies one beside the base model. It does not merge the two or write to the
base weights, so one copy of the model serves any number of adapters.

```sh
fortransformer run --par --lora adapter.gguf base.gguf "The capital of France is"
fortransformer chat --lora adapter.gguf --lora-scale 0.5 base.gguf
fortransformer ppl --par --lora adapter.gguf --file text.txt base.gguf
```

The adapter must be a GGUF file made for the same base model. llama.cpp's
`convert_lora_to_gguf.py` makes one from a PEFT adapter.

An adapter holds two thin matrices, A and B, for each projection it changes. The
engine adds `s * B (A x)` to that projection's output. The scale `s` is
`--lora-scale`, which defaults to 1, times the file's alpha over its rank. At
scale 0 every logit has the base model's bits.

## Check against llama.cpp

Qwen2.5-1.5B-Instruct in F16 with a public
[rank 64 adapter](https://huggingface.co/ggml-org/LoRA-Qwen2.5-1.5B-Instruct-abliterated-F16-GGUF)
that changes 198 weights: every projection, the embedding and the output. The
table shows the largest difference in any of the 151,936 logits after the prompt,
against llama.cpp b13043 built for plain x86-64. The largest logit is about 20.

| Prompt | Reference path | Parallel path |
|---|---:|---:|
| 5 tokens, no adapter | 3.3e-6 | 1.5e-5 |
| 4 tokens, adapter | 1.2e-5 | 2.6e-5 |
| 5 tokens, adapter | 1.1e-5 | 3.4e-5 |
| 25 tokens, adapter | 1.1e-5 | 3.8e-5 |

Without the adapter on one side only, the same comparison gives 26, so the test
would notice if it were ignored. The normalization vectors were removed from the
file for this comparison, for the reason below.

## Check the base file

The adapter above was made from the official weights. All 57 of its normalization
vectors equal the official ones bit for bit. A direct GGUF conversion of those
weights has the same 57. **The model publisher's own GGUF files share only one.**
Their other vectors were rescaled, and the factors do not fit weights changed in
that way.

| Base file | This engine | Answer to "Why is the sky blue?" |
|---|---|---|
| Direct conversion, Q8_0 | loads the adapter | "The sky is blue because of a process called Rayleigh scattering..." |
| Publisher's GGUF, F16 | refuses, naming the first vector that differs | none |
| Publisher's GGUF, F16, vectors removed from the adapter | loads the adapter | "bliffing more or less the same when dr. bliff..." |

llama.cpp skips these vectors without a message. It gives the same logits as in
the last row.

## What it costs

Qwen2.5-1.5B Q4_K_M with four Flang threads on a hosted x86-64 runner, 256 prompt
tokens and 48 decoded. Each value is the median of three interleaved runs.

| Rank | Adapter | Prompt tokens/s | Decode tokens/s |
|---:|---:|---:|---:|
| none | | 7.41 | 5.66 |
| 8 | 35 MiB | 7.11 | 5.55 |
| 32 | 141 MiB | 6.98 | 5.38 |
| 64 | 282 MiB | 6.79 | 5.12 |

These factors change every layer projection but not the embedding or output.
`example/measure_lora.f90` repeats the measurement on any model.

## What it accepts

| In the file | Result |
|---|---|
| Attention, feed-forward, router and output projections | applied. Output factors change only the output, also in a model that shares the matrix |
| Token embedding | applied to the embedding, also when the model shares that matrix with its output |
| F32 or F16 factors, rank 1 to 1024, over any supported base type | applied |
| A copy of a normalization vector, equal to the model's own | nothing to do |
| A different normalization vector | refused |
| Stacked expert weights | refused |
| Another architecture, a wrong shape, a missing factor or a value that is not finite | refused |

The whole file is checked before anything is attached, so a refused adapter
leaves the model as it was. **A matching shape does not prove a matching base
model.** Without normalization vectors in the file, the engine cannot tell that an
adapter was trained on other weights of the same shape.

## Saved state

Cached keys and values depend on the adapter. Files from `--save-kv` and
`--kv-dir` are tied to the adapter file and its scale, and will not load under
another one.

## From a program

```fortran
call ft_model_load(path, model, status)
call ft_lora_load(model, adapter_path, 1.0, status)
! generate as usual
call ft_lora_free(model)
```

`ft_lora_free` restores the base model exactly. A model holds one adapter at a
time, and no session may be generating while it changes. Discard or reset KV
caches after a change. When saving one, pass `ft_lora_state_id(model, model_sha256)`
as the model digest. `ft_memory_plan` counts an attached adapter as weights.

## Limits

- `run`, `ask`, `chat` and `ppl` have the option. The other commands do not.
- `run --receipt` and the trace lab refuse an adapter.
- With `--draft`, the adapter applies to the main model only.
