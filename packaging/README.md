# Packaging and Distribution (Issue #35)

The library has no package dependencies. Use `fpm` and a compiler in the
[measured support matrix](../docs/benchmarks.md). Build `.mod` files from source
with the same compiler and version as the consumer. Module files are compiler-specific.

## Reuse

```toml
[dependencies]
fortransformer = { git = "https://github.com/pueo-labs/fortransformer", tag = "v1.0.1" }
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

## Local registry preview on main

The Git tag is usable directly. The later packaging changes declare the
existing `ft_` module prefix for registry checks. Availability of that custom
prefix is subject to the [registry naming rules](https://fpm.fortran-lang.org/registry/naming.html).
The [fpm 0.14 publisher](https://github.com/fortran-lang/fpm/blob/v0.14.0/src/fpm/cmd/publish.f90)
archives the model before dumping it. In a clean disposable Git checkout with
a Git version supporting `archive --add-file`, create the model first.

```sh
fpm build --show-model --dump fpm_model.json > /dev/null
fpm publish --show-upload-data
```

This command has no token and makes no registry request. It packages HEAD,
so CI reads the manifest back from the tarball and compares it with the
working copy. The resulting file is a local preview. Do not commit the model
description or the archive. Prefix allocation and actual listing are separate.

## Upstream package manager recipes

This directory contains draft recipes for external package ecosystems
that require review against upstream requirements. The conda and Homebrew
templates use the named [1.0.0 source archive](https://github.com/pueo-labs/fortransformer/releases/download/v1.0.0/fortransformer-source.tar.gz)
with SHA-256 `555ed6fbff6d1b6de037ebcd3246247744e1045129618360a9e3f4dbb8ff6791`.
The automatically generated GitHub source links have different archive bytes.
No external package listing is implied.

The [tagged release run](https://github.com/pueo-labs/fortransformer/actions/runs/49317973990)
tested the offline workbench and ran each CLI in a fresh job. On Windows,
a separate fpm 0.14.0 consumer resolved the public tag to
`1d52a02c2e431fb95e624dc06e141ad8bca75c79` and ran a banner and exponential
check. A rebuild of the named archive with `fpm install --profile release`
provided the CLI, library and modules. A second consumer linked against those
installed files and passed the same check. The compiler was gfortran 16.2.0 UCRT64. The Linux x86_64 conda build was tested with rattler-build 0.81.0,
including a consumer linked against the installed archive. The Homebrew
formula still needs a native audit.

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
