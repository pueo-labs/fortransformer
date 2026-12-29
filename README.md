# fortransformer

**A local AI toolkit written entirely in standard Fortran 2018.**

Load a model, inspect what it predicts, and build agents that search local
files and call numerical routines. Use the terminal or embed the same
engine in a Fortran application. The model reader, tensor kernels,
tokenizers, generation loop, retrieval, tools and agent protocols are
all Fortran. The core has no package dependencies and opens no network
connections.

**[Version 1.11.0](https://github.com/pueo-labs/fortransformer/releases/tag/v1.11.0)** includes single-core and [threaded](packaging/README.md#which-download-to-use) binaries for Linux x86_64, macOS arm64 and Windows x86_64, source archives and SHA-256 checksums. Read the [release notes](CHANGELOG.md) and [numerical review](docs/review.md).

![Terminal session showing the command overview, typo suggestions and interactive chat](docs/screenshots/wave21-modern-cli-rc6.svg)

## What you can do

| Task | Start here |
|---|---|
| Inspect weights and load a model | `models`, `info` and `tokenize`. Run [supported GGUF models](docs/guide.md). Safetensors support covers inspection. |
| Generate and chat | `ask`, `chat` and `run`. Stream tokens, reuse a KV cache, or constrain output to a choice, JSON object or Fortran namelist. |
| Look inside a prediction | `probs --logit-lens`, `attn`, `embed` and `diff`. Follow candidate tokens across layers, inspect attention or compare two models. |
| Retrieve evidence | [`pi` and `graph`](docs/agent-sessions.md). Search documents with BM25, follow Fortran relationships, branch a conversation and check source labels. |
| Make a typed decision | [Fit a small decision head](docs/decisions.md) on a frozen transformer. Compare class probabilities with token scores, handle ambiguity and defer a request. Use the library or source example. |
| Build agents and teams | `agent` calls local tools. `team` runs a planner, executor and reviewer with separate contexts on one model. Inspect the draft, evidence and verdict. |
| Connect local applications | `mcp` exposes tools and resources. `a2a` exchanges tasks and results. Both use JSON-RPC over standard input and output. |
| Work with scientific data | [Route a request to a numerical procedure](example/route_numerics.f90) on an array already in memory. The values stay in the application. |
| Run a large expert model | [`--expert-cache`](docs/expert-cache.md). Read mixture-of-experts weights from disk as needed, within a memory budget and with identical results. |
| Use a fine-tune | [`--lora`](docs/lora.md). Apply a small GGUF adapter beside the base model, without merging or storing a second copy. |
| Fill in typed fields | [`--schema`](docs/schema-output.md). Get JSON or a Fortran namelist with exactly the fields, types, ranges and lists your program reads. |
| Repeat a run | [`run --receipt` and `replay`](docs/receipts.md). Save a small record, then check every logit again on another compiler or machine. |
| Evaluate and verify | `ppl`, `eval`, `bench` and `doctor`. Measure quality and throughput, check [numerical parity](docs/parity.md), and use `sign` and `verify` for model provenance. |

## Quickstart

1. **Get the program.** Take a `-threads` file from [GitHub Releases](https://github.com/pueo-labs/fortransformer/releases) ([which download to use](packaging/README.md#which-download-to-use)), or build it with `gfortran 15+` or `flang 23+` and [fpm](https://fpm.fortran-lang.org/). Always pass a profile, because the default build is a slow debugging build.

   ```sh
   fpm test && fpm install --profile release
   ```

2. **Get a model** in GGUF format. A good first one is [Qwen2.5-1.5B-Instruct Q4_K_M](https://huggingface.co/bartowski/Qwen2.5-1.5B-Instruct-GGUF/blob/main/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf) (1 GB, Apache 2.0). See the [supported architectures](docs/guide.md#1-what-fortransformer-computes-and-its-limits).

3. **Ask.** Replace `model.gguf` with the path of your model.

```sh
# 1. Chat, ask a question or call a local tool
fortransformer model.gguf
fortransformer model.gguf "Explain RMSNorm concisely."
fortransformer agent --no-think model.gguf "Use the calculator to evaluate sqrt(1957^2 + 2026^2)."

# 2. Set a default model once, then just ask or chat
export FORTRANSFORMER_MODEL=model.gguf
fortransformer ask "Explain Fortran column-major layout in two sentences."
fortransformer chat                     # /help  /kv  /stats  /temp  /think  /save transcript.md

# 3. Constrained output (closed-set choices, JSON object, or Fortran &namelist)
fortransformer ask --choices "Paris,London,Berlin,Tokyo" --json "Capital of France:"
fortransformer ask --json-object "Return name and release year of Fortran."
fortransformer ask --schema fields.json --namelist "Fill in the run card."   # exact fields and types

# 4. Inspect, benchmark or sign a model, or use its numbers in a script
fortransformer info model.gguf          # also auto-inspects model.safetensors
fortransformer bench --compare model.gguf
fortransformer embed --json model.gguf "first text" "second text"
fortransformer sign --passphrase-stdin model.gguf model.ftsig
```

On Windows, in PowerShell:

```powershell
Rename-Item fortransformer-windows-x86_64-threads.exe fortransformer.exe
$env:FORTRANSFORMER_MODEL = "C:\models\model.gguf"
.\fortransformer.exe ask "Explain RMSNorm concisely."
```

`fortransformer <command> --help` lists every option. Options go before the model.

Embed directly as a zero-dependency `fpm` library in any Fortran codebase (start from [chat_reply.f90](example/chat_reply.f90), or see [samples/](samples/maintenance_extract/README.md)):

```toml
[dependencies]
fortransformer = { git = "https://github.com/pueo-labs/fortransformer", tag = "v1.11.0" }
```

Try a [source review](samples/chat_workbench/README.md) without downloading weights. The lead proposes a draft, a verifier checks the original record, and you decide how to resolve the challenge.

```sh
cd samples/chat_workbench
fpm run --profile strict
```

## The language rule

Standard Fortran 2018 only. No C interop, no OpenMP or OpenACC directives, no
external libraries, no network connections and no committed weights. Parallel
loops use `do concurrent`. CI checks every source file. Read the
[full rule](docs/language-rule.md) and [why Fortran](docs/heritage.md#why-this-project-uses-fortran).

## Documentation

- **Use it.** [Guide](docs/guide.md) to flags and the library, [local research sessions](docs/agent-sessions.md#ask-questions-about-local-files), [small decision models](docs/decisions.md) and [installation](packaging/README.md).
- **Take part.** [How to contribute](CONTRIBUTING.md) and [how to report a security problem](SECURITY.md).
- **Build with it.** [Companion projects](samples/README.md) and [examples](example/).
- **Check it.** [Parity protocol and receipts](docs/parity.md), [numerical review](docs/review.md), the [causal trace lab](docs/causal-trace.md), and [benchmarks with supported hardware](docs/benchmarks.md#highlights).
- **Read the internals.** [Architecture](docs/architecture.md), [kernel equations and error bounds](docs/math.md) and the [GGUF contract](docs/gguf.md).
- **Follow the project.** [Roadmap](ROADMAP.md), [release notes and development history](CHANGELOG.md), [research notes](docs/research.md), [heritage](docs/heritage.md), [use cases](docs/use-cases-and-future.md) and [screenshots](docs/screenshots.md).

## License

Apache License 2.0. See [LICENSE](LICENSE).
