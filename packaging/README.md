# Packaging and Distribution (Issue #35)

The library has no package dependencies. Use `fpm` and a compiler in the
[measured support matrix](../docs/benchmarks.md). Build `.mod` files from source
with the same compiler and version as the consumer. Module files are compiler-specific.

## Reuse

```toml
[dependencies]
fortransformer = { git = "https://github.com/pueo-labs/fortransformer", tag = "v1.0.0" }
```

To install the CLI, static archive and compiler modules to a private prefix,
run `fpm install --profile release --prefix /path/to/prefix`. Use the same
compiler for the consumer, or rebuild from source. The standalone downloads
below contain the CLI only.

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
- `fortransformer-source.tar.gz` (the tagged project source, including the build workflow)
- `fortransformer-runtime-sources.tar.gz` (GCC runtime source and notices plus the Debian glibc source package for Linux)
- `SHA256SUMS.txt` (SHA-256 digests for all three binaries and both archives)

The Linux build is static. macOS uses system libraries and static compiler
runtimes. Windows uses the UCRT64 build and Windows system DLLs. Match the
CPU architecture before running. The binaries include GNU runtime code.
See the accompanying copyright files, GCC Runtime Library Exception,
[libquadmath licensing note](https://gcc.gnu.org/onlinedocs/gfortran/Link-Options.html)
and glibc notices. To relink, extract the project source, build the desired
runtime from its sources and use the corresponding compiler installation with
the flags in [release.yml](../.github/workflows/release.yml). Building with
`fpm build --profile release` alone uses the local compiler's default linkage.

Verify a downloaded binary before execution.

```sh
sha256sum -c SHA256SUMS.txt --ignore-missing
```

## Upstream package manager recipes

This directory contains draft recipes for external package ecosystems
that require review against upstream requirements and the release tarball
SHA-256. These are local templates. No external package listing is implied.

1. **Fortran registry**. Follow the [fpm publishing guide](https://fpm.fortran-lang.org/registry/publish.html).
   `fpm publish --show-package-version` reads the local manifest. Publication
   needs a namespace, upload rights and a registry token. The catalogue file
   in `fpm-registry/` is a separate index entry.
2. **conda-forge** (`packaging/conda-forge/recipe.yaml` + `packaging/conda-forge/build.sh`):
   - Uses the conda-forge v1 `recipe.yaml` schema (`rattler-build` compatible).
   - Copy into `recipes/fortransformer/` in a fork of `conda-forge/staged-recipes`,
     update `version`/`tag`/`sha256`, and open a PR.
3. **Homebrew** (`packaging/homebrew/fortransformer.rb`):
   - Draft formula using `depends_on "fpm" => :build` and `depends_on "gcc"`.
   - Audit locally with `brew audit --strict --new fortransformer.rb`.
