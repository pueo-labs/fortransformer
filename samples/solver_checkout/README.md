# Solver checkout desk

A stopped solver leaves a checkpoint, a namelist and some logs. This program
reports what those say, which read-only check produced each value, and which
sentence is only a hypothesis. It works without a model. A local model may pick
the next check from a closed menu, and that part is optional.

```sh
cd samples/solver_checkout
fpm test --profile strict
fpm run -- --demo
fpm run -- --case tiny-relaxation
fpm run -- --compare test/fixtures/pair.manifest
```

## The toy problem

A 2D heat equation with a known answer, `exp(-t) sin(pi x + 0.4) exp(y)`, stepped
with a theta scheme and solved by SOR. The source term follows from that answer.
This is the method of manufactured solutions of Salari and Knupp,
[SAND2000-1444](https://doi.org/10.2172/759450). With `dt = h` the L2 error on
grids of 16, 32 and 64 is 1.275e-3, 3.262e-4 and 8.250e-5. The observed orders are
1.967 and 1.983, and the test requires both to lie within 0.1 of 2.

Eighteen runs carry deliberate faults. The host labels them from the known solution
and its own residuals. A run that hit its iteration limit gets four times that budget
on a copy. If it still misses the tolerance it is `stagnating`, otherwise the stop
was early and it is `ambiguous`. The report never sees the known solution, the
fault or the label.

One threshold, the residual ratio over ten iterations, is chosen on nine tuning
cases. The other nine are held out of that scan.

| Set | Correct | Miss |
|---|---:|---|
| Tuning | 8 / 9 | `coarse-grid` is healthy, but its changed `dt` makes the report say ambiguous |
| Held out | 8 / 9 | `scaled-initial-state` is wrong, but every residual is fine, so the report says healthy |

The second miss is a real limit: a small residual says nothing about bad initial
data. The author of these fixtures also wrote the rules, so this is a regression
test. It is not an estimate of accuracy on real failures.

Your own `&solver` file works too:
`fpm run -- --namelist run.nml --known-good good.nml`.
The settings are listed in `sc_config_t` in `src/sc_solver.f90`.

## Asking a question

```sh
fpm run -- --case low-omega-fine-grid --ask "Has the residual gone flat?" --fixture-model
fpm run --profile release -- --case frozen-row --ask "What changed?" --model /path/to/model.gguf
```

The model reads four status values with their sources, the question (at most 256
bytes) and a menu: `compare-namelist`, `residual-history`, `measure-state`,
`decline`. The program prints this input. No field value enters it. The answer is a
menu number and the host runs that check. Nothing can change a setting or run a command.

`--fixture-model` generates untrained weights. **It shows that the plumbing works and
says nothing about diagnostic skill.** Under the normal probability gate it declines,
so the option scores only the four menu letters. No trained model has been evaluated
here. A tokenizer that splits a menu letter into several tokens is refused.

The tests ask in the middle of a solve with no model, a missing model, an oversize
question, small token and time budgets, and an interrupt inside the prompt. Each time
the checkpoint stays bit-identical, and the finished run matches one that was never asked.
Interrupts and the time budget take effect between chunks of 32 prompt tokens.
Loading the model is not interruptible.

## Comparing two runs

`--compare` takes a small manifest. Paths are relative to it.

```text
a id reference build
a ranks 4
a file run_a/namelist.input
a file run_a/rsl.error.0000
b file run_b/namelist.input
b file run_b/rsl.error.0002
```

You can also list files directly with `--a FILE`, `--b FILE`, `--ranks-a N` and
`--ranks-b N`. Accepted names are `namelist.input`, `rsl.error.NNNN` and `rsl.out.NNNN`.
Only listed files are opened. The program never lists a directory. A listed `wrfout_*`,
`wrfinput_*`, `wrfrst_*` or `wrfbdy_*` file is reported as not opened.

The report gives changed settings, missing shards, the first observed error and ranked
messages with file and line. Repeated messages collapse with counts, ignoring digits.
Separate rank logs share no clock, so their order comes from the last model time
printed before each error. When that cannot decide, the report says so. **The first
observed error is not a verified root cause.**

Log text is untrusted. Files over 16 MiB are skipped and named, lines are cut at 512
bytes, and anything outside printable ASCII becomes `?`. Manifests may not use
absolute paths, drive letters or parent segments. Standard Fortran cannot detect
symbolic links, so check for them yourself if the directory is not yours.

**This is not WRF support.** The fixtures are short hand-written imitations. The
program has not run on real WRF output or on any cluster. Matching uses a few fixed
phrases and will miss others. Namelists are compared as text, one setting per line, so
`T` and `.true.` count as different.

No user study, sidecar comparison or hardware qualification has been done.
Those parts of issues #112 and #115 remain open.
