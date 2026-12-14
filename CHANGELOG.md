# Release notes

## 1.0.0

The first stable tag packages the standard Fortran 2018 library and CLI.
Build from source with fpm or use the [platform binaries](https://github.com/pueo-labs/fortransformer/releases/tag/v1.0.0).
The [installation guide](packaging/README.md) covers checksums, source,
compiler runtimes and module compatibility.

### Changes since RC6

- Speculative sampling now preserves small proposal probabilities and keeps
  both caches aligned on rejection, cancellation, end tokens and completion.
  Seeded continuations can change after this correction.
- Saturating the negative SwiGLU tail avoids an overflowing intermediate.
  Short prompts allocate only the active prefill columns. The default tile
  limit remains 64.
- Signature creation refuses to overwrite an existing file. Use a new output
  name. Offline tests include independent NIST key and signature digests.
- The investigator reconstructs verified actions and charges the saved budget
  once. Old journals are refused. Start a new session with the current format.
- The optional [workbench](samples/chat_workbench/README.md) adds local
  streaming chat, private transcript export, scoped review and citations.
- Linux x86_64, Windows x86_64 and macOS arm64 artifacts run a checked
  synthetic model in clean jobs. The [candidate run](https://github.com/pueo-labs/fortransformer/actions/runs/49315740510)
  also exercises the workbench on all three systems.

### Reading the evidence

The [numerical review](docs/review.md) links the new experiments and limitations.
[Oracle receipts](docs/parity.md) and [hardware measurements](docs/benchmarks.md)
retain their original models, compiler options and revisions. No new GPU family
or registry listing is claimed. No model weights are distributed.
