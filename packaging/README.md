# Packaging and Distribution (Issue #35)

The library has no package dependencies. Use `fpm` and a compiler in the
[measured support matrix](../docs/benchmarks.md). Build `.mod` files from source
with the same compiler and version as the consumer. Module files are compiler-specific.

## Reuse

```toml
[dependencies]
fortransformer = { git = "https://github.com/pueo-labs/fortransformer", tag = "v1.2.0" }
```

To install the CLI, static archive and compiler modules to a private prefix,
run `fpm install --profile release --prefix /path/to/prefix`. Use the same
compiler for the consumer, or rebuild from source. The standalone downloads
below contain the CLI only.

## Pre-built GitHub Release binaries

Every tagged release (`v*`) triggers `.github/workflows/release.yml`, which runs
the offline test suite (`fpm test`). Fresh jobs download and verify each binary,
report the architecture, launch the CLI, reject a missing file and run a synthetic
model with a checked digest. As of 1.2.0 each binary must also save
a pending task, restore it with its sources detached, reattach a local file
and safely decline a missing match. Only a tag can publish. The checksums identify the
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

The 1.1.0 tag is usable directly and declares the `ft_` module prefix for registry checks. Availability of that custom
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
templates use the named [1.1.0 source archive](https://github.com/pueo-labs/fortransformer/releases/download/v1.1.0/fortransformer-source.tar.gz)
with SHA-256 `e7be3570f848308c63c513fd8f59443ba4616d1b6fee7c47c6cab6877a9a0420`.
The automatically generated GitHub source links have different archive bytes.
No external package listing is implied.

The [1.1.0 release run](https://github.com/pueo-labs/fortransformer/actions/runs/49382649217)
tested the offline workbench and ran each CLI on a fresh host, including
synthetic inference, selective retrieval, abstention and still SVG export. All six
asset digests matched GitHub. The five entries in `SHA256SUMS.txt`
matched their downloads and all 187 archived files matched their Git
blobs at `6b27cd4cd321aff22ce08041fac99db3304ba847`. The tag contains the
previous draft package digests. Use the recipes on main for 1.1.0.
The named source digest becomes available only after publication.

| Check | Observed result |
|---|---|
| Windows x86_64, fpm 0.14.0, GCC 16.2.0 UCRT64 | A fresh 1.1.0 Git dependency resolved to the tagged commit and printed the banner, retrieved the correct line and rejected the other line as a citation under `-fcheck=all`. |
| Windows and Linux x86_64 downloads | Both gave the same eight-token continuation as the mandatory Radeon build on the generated `release_fixture` model with `hello world`. |
| Linux x86_64 conda, rattler-build 0.81.0 | For **1.0.1** the recipe fetched the named archive. That package passed CLI, doctor, module and archive checks and a separately linked Fortran consumer. For 1.1.0 the source URL and digest were checked. |
| Homebrew | Source URL and digest checked. Native formula audit and install remain open. |

To reproduce the Linux package test from the repository root, run
`rattler-build build -c conda-forge -r packaging/conda-forge`. Building
the package downloads build tools and source. Inference remains offline.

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
