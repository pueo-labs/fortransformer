# Packaging and Distribution (Issue #35)

The library has no package dependencies. Use `fpm` and a compiler in the
[measured support matrix](../docs/benchmarks.md). Build `.mod` files from source
with the same compiler and version as the consumer. Module files are compiler-specific.

## Pre-built GitHub Release binaries

Every tagged release (`v*`) triggers `.github/workflows/release.yml`, which runs
the offline test suite (`fpm test`). Fresh jobs download and verify each binary,
report the architecture, launch the CLI, reject a missing file and run a synthetic
model with a checked digest. Only a tag can publish. The checksums identify the
downloaded bytes. They have no detached signature.

- `fortransformer-linux-x86_64` (statically linked on `gcc:latest`)
- `fortransformer-macos-arm64` (built on `macos-15` with Homebrew `gcc`)
- `fortransformer-windows-x86_64.exe` (static standalone binary built on
  `windows-latest` with MSYS2 UCRT64 `gfortran`)
- `SHA256SUMS.txt` (SHA-256 digests for all three binaries)

Verify a downloaded binary before execution:

```sh
sha256sum -c SHA256SUMS.txt --ignore-missing
```

## Upstream package manager recipes

This directory contains draft recipes for external package ecosystems
that require review against upstream requirements and the release tarball
SHA-256. These are local templates. No external package listing is implied.

1. **fpm-registry** (`packaging/fpm-registry/registry-entry.toml`):
   - Add the `[fortransformer]` section in alphabetical order to `registry.toml`
     in `fortran-lang/fpm-registry`.
   - Validate locally with `python load_registry.py` in `fortran-lang/fpm-registry`.
2. **conda-forge** (`packaging/conda-forge/recipe.yaml` + `packaging/conda-forge/build.sh`):
   - Uses the conda-forge v1 `recipe.yaml` schema (`rattler-build` compatible).
   - Copy into `recipes/fortransformer/` in a fork of `conda-forge/staged-recipes`,
     update `version`/`tag`/`sha256`, and open a PR.
3. **Homebrew** (`packaging/homebrew/fortransformer.rb`):
   - Valid Homebrew formula using `depends_on "fpm" => :build` and `depends_on "gcc"`.
   - Install from a tap (`brew install pueo-labs/tap/fortransformer`) or submit
     to `homebrew-core` once `v1.0.0` meets upstream notability criteria.
   - Audit locally with `brew audit --strict --new fortransformer.rb`.
