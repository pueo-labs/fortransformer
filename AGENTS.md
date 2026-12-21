# fortransformer

A modern transformer inference engine written in 100% standard Fortran 2018, built as a deeply crafted passion project honoring seven decades of numerical Fortran. It reads GGUF models with standard stream I/O, verifies correctness up a parity ladder against a development-time `llama.cpp` oracle, targets CPU and GPU backends from one unchanged source via compile-only flags, and ships zero external dependencies. See [README.md](README.md) and [ROADMAP.md](ROADMAP.md).

## Layout and seams
- Public library facade: `src/fortransformer.f90` (all engine modules live under `src/` and never call `error stop`).
- CLI entry point: `app/main.f90` (thin wrapper over the public library).
- Offline tests and language-rule auditor: `test/check.f90` and `test/test_language_rule.f90`.
- Build manifest: `fpm.toml` (zero `[dependencies]`, `fpm` is the only build system).
- Sources of truth: `README.md`, `ROADMAP.md`, `docs/architecture.md`, `docs/gguf.md`, `docs/parity.md`, `docs/math.md`. Source, tests and manifests outrank prose.
- Agent scratch directory: `.agents/` (gitignored).

<!-- agent-baseline v1. Shared across repositories. Edit the canonical copy, not this block. -->
## Working agreements

### Start tidy, stop tidy
Work here may come from several agent tools, and sessions can end partway through a task.
- **Check first.** Before new work, run `git fetch --prune`, then check `git worktree list`, local and remote branches, and open PRs. Finish, merge or park leftover work instead of starting a parallel attempt. Squash merges hide merged work from ancestry, so check PR state, not only `git branch --merged`.
- **Checkpoint and hand off.** Commit and push at meaningful checkpoints. Before stopping, leave a short handoff note in the PR or commit message saying what is done and what is next.
- **Keep the tree clean.** Fixtures, scratch scripts, logs and generated output go only in the designated test or temp locations or this repository's gitignored agent scratch directory. Remove scratch artifacts before finishing.
- **Leave no orphans.** Merge promptly, delete merged branches, and close finished PRs and issues. Remove a worktree or branch only once its work is merged or pushed, never with `--force`. Run `git worktree prune` for entries whose directories are gone.
- **Goal state.** One `main` with CI passing. Never leave `main` red or work stranded on a side branch.
- **Ask when unclear.** If it is unclear whether leftover work should be finished, kept or removed, stop and ask instead of guessing.

### Evidence over assertion
- Done means the repository's own checks pass on the exact revision and the evidence matches the claim: a test, a smoke run, a measurement. Say which commands ran and what they showed.
- The author of a change never certifies its own work. Tests you wrote or changed are judged by CI or an independent reviewer, not by your summary.
- Never weaken, skip or delete a check, test or lint rule to get green. Fix the root cause, or stop and report.

### Stay current
- Use the latest stable release of dependencies, toolchains, actions and base images. Pins and lockfiles exist for reproducibility and are bumped by automation; they are never a reason to stay on an old version.
- Never downgrade or pin back to make CI pass. A hold needs a reason, a linked upstream issue and an expiry date, and is tracked as debt.
- Fix security advisories by updating.

### Privacy, spend and CI
- Privacy first: no telemetry, analytics or phone-home code. Network calls only for the product's stated purpose.
- No paid service calls, cloud resources or new spend without the owner's explicit approval. Add a dependency only with a stated need.
- Private repositories run CI only on the self-hosted runners, with no hosted fallback. Public repositories never use self-hosted runners.
- Never cancel CI runs, and never set `cancel-in-progress: true`.

### Writing and attribution
- No AI or tool attribution anywhere: no `Co-authored-by` trailer naming a tool, model or bot, no "Generated with" lines, and no tool names as credit in commits, PRs, issues, release notes, comments or docs.
- No em dashes, en dashes or emoji in anything written to the repository or forge.
- Instruction files name no individuals. Say "the owner" or "the maintainer".
<!-- end agent-baseline v1 -->

## Verify
Exact commands from `.github/workflows/ci.yml`:
```sh
fpm build
fpm test
fpm run
fpm test --profile strict
fpm build --profile reference
```
Toolchain: defined in `.github/workflows/ci.yml` and `fpm.toml`. Do not restate toolchain versions here.

## Repository gates
- **Language rule:** Standard Fortran 2018 only in `src/`, `app/` and `test/`. No `iso_c_binding`, no `bind(c)`, no `!$omp`/`!$acc` directives, no `omp_lib`, no external libraries, no `[dependencies]` in `fpm.toml`, and no library-routed `matmul` flags (`-fexternal-blas`, `-fexternal-blas64`, `-qmkl`, `-cudalib`, `cutensorex`, `-qopt-matmul`). Reference-path kernel modules must not call `matmul`, `dot_product` or `sum`.
- **Offline tests and no committed weights:** Never commit `.gguf`, `.safetensors`, `.bin` or `.ggml` weight files. Default `fpm test` must pass 100% offline with zero network calls and zero external runtimes.
- **Privacy:** The product never opens a network connection and contains no telemetry or update checks.
- **Wave discipline:** Land each wave cleanly to one CI-passing `main`, resolve open PRs, and delete merged branches before starting the next wave.

## Deeper docs
- [README.md](README.md): front page, quickstart and documentation index.
- [docs/language-rule.md](docs/language-rule.md): the full language rule.
- [ROADMAP.md](ROADMAP.md): ordered waves of work and exit criteria.
- [docs/architecture.md](docs/architecture.md): module graph, library API, coding standards and optional extras policy.
- [docs/gguf.md](docs/gguf.md): GGUF v3 wire contract, endianness rule and bounds checks.
- [docs/parity.md](docs/parity.md): pinned oracle, fixture registry, parity ladder and tie rule.
- [docs/causal-trace.md](docs/causal-trace.md): one-activation replay, controls and limits.
- [docs/math.md](docs/math.md): kernel-by-kernel equations, error bounds and check programs.
- [docs/research.md](docs/research.md): prior art, compiler notes and backend flag table.
