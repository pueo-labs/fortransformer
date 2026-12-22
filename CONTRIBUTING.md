# Contributing

Thank you for looking. Bug reports, measurements from other machines and small fixes are all useful.

## Report a bug

Give the version (`fortransformer --version`), the output of `fortransformer doctor`, the command and what you expected. For wrong output from a model, name the exact GGUF file and its SHA-256 (`fortransformer info --sha256 model.gguf`). For a security problem, read [SECURITY.md](SECURITY.md) first.

## Set up

You need `gfortran` 15 or later and [fpm](https://fpm.fortran-lang.org). Nothing else is installed or downloaded.

```sh
fpm build
fpm test
fpm test --profile strict
```

Every test runs offline and makes its own small model files. The strict profile stops on any warning and on any wrong array bound.

## Before you open a pull request

- Read the [language rule](docs/language-rule.md). Everything is standard Fortran 2018, with no C, no directives and no libraries.
- Read the [architecture](docs/architecture.md) for the module order and the coding standards.
- Add a test that fails without your change. A new command also needs a case in [check_commands.f90](example/check_commands.f90), and a new kind of input a sample in [fuzz_files.f90](example/fuzz_files.f90).
- If you change a kernel, the batched and parallel versions must give the same bits as the single-token one. `fpm test test_par_dc` checks that.
- If you claim a speed, say on which machine, with which flags and against what. [Benchmarks](docs/benchmarks.md) shows the form.
- Never commit model weights.

Check the commands and the damaged files the way CI does:

```sh
fpm build --profile strict
fpm run --profile strict --example fuzz_files -- 45 1
fpm run --profile strict --example check_commands -- path/to/fortransformer
```

`path/to/fortransformer` is the program in `build/`, under `app/`.

By contributing you agree that your work is published under the [Apache 2.0 license](LICENSE).
