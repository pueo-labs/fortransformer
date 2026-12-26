# Packaging and Distribution (Issue #35)

The library has no package dependencies. Use `fpm` and a compiler in the
[measured support matrix](../docs/benchmarks.md). Build `.mod` files from source
with the same compiler and version as the consumer. Module files are compiler-specific.

## Reuse

```toml
[dependencies]
fortransformer = { git = "https://github.com/pueo-labs/fortransformer", tag = "v1.8.0" }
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
downloaded bytes.

- `fortransformer-linux-x86_64` (statically linked on `gcc:latest`)
- `fortransformer-macos-arm64` (built on `macos-15` with Homebrew `gcc`)
- `fortransformer-windows-x86_64.exe` (static standalone binary built on
  `windows-latest` with MSYS2 UCRT64 `gfortran`)
- `fortransformer-linux-x86_64-threads.tar.gz`, `fortransformer-macos-arm64-threads` and
  `fortransformer-windows-x86_64-threads.exe` (Flang builds that use every core, from 1.6.0)
- `fortransformer-threads-LICENSE-libomp.txt` (licence of the OpenMP library in the `-threads` files)
- `fortransformer-source.tar.gz` (the tagged project source, including the build workflow)
- `fortransformer-runtime-sources.tar.gz` (GCC runtime source and notices plus the Debian glibc source package for Linux)
- `SHA256SUMS.txt` (SHA-256 digests for all binaries and the archives)

From 1.6.0, GitHub also keeps a signed record of the commit and workflow run
that built each file. Check one with
`gh attestation verify FILE --repo pueo-labs/fortransformer`.

### Which download to use

| File | Speed | Needs |
|---|---|---|
| Name ends in `-threads` | Uses every core. [1.7 to 4.5 times as fast](../docs/inference-comparison.md#threaded-downloads) on hosted runners. | On x86_64, a CPU with AVX2 and FMA (Intel Core from 2013, AMD from 2015). On Linux, glibc 2.34 or later, such as Ubuntu 22.04. |
| Plain name | One core | Any CPU of the named type. The Linux file runs on any distribution. |

If a threaded file stops with an illegal instruction, use the plain one. Set
`OMP_NUM_THREADS` to limit the cores. On Linux, unpack the archive and keep
`libomp.so.5` beside the program. Every command uses the parallel kernels. In 1.6.0, add `--par` to commands other than `ask` and `chat`.

The plain Linux build is static. macOS uses system libraries and static compiler
runtimes. Windows uses the UCRT64 build and Windows system DLLs. Match the
CPU architecture before running. The plain binaries include GNU runtime code. The threaded ones
include the LLVM Fortran and OpenMP runtimes, whose licence is in
`fortransformer-threads-LICENSE-libomp.txt`.
See the accompanying copyright files, GCC Runtime Library Exception,
[libquadmath licensing note](https://gcc.gnu.org/onlinedocs/gfortran/Link-Options.html)
and glibc notices. To relink, extract the project source, build the desired
runtime from its sources and use the corresponding compiler installation with
the flags in [release.yml](../.github/workflows/release.yml). Building with
`fpm build --profile release` alone uses the local compiler's default linkage.

Download the manifest and the matching executable to the same directory.
Check the expected filename, verify the digest and then run the program.
These commands check one artifact. Use a trusted manifest.

Linux x86_64

```sh
grep -E ' [ *]fortransformer-linux-x86_64$' SHA256SUMS.txt | sha256sum -c - &&
  chmod +x fortransformer-linux-x86_64 &&
  ./fortransformer-linux-x86_64 --version
```

macOS arm64

```sh
grep -E ' [ *]fortransformer-macos-arm64$' SHA256SUMS.txt | shasum -a 256 -c - &&
  chmod +x fortransformer-macos-arm64 &&
  ./fortransformer-macos-arm64 --version
```

Windows x86_64, PowerShell

```powershell
$file = 'fortransformer-windows-x86_64.exe'
$lines = @(Get-Content -LiteralPath SHA256SUMS.txt -ErrorAction Stop |
  Where-Object { $_ -match '^[0-9a-f]{64} [ *]fortransformer-windows-x86_64\.exe$' })
if ($lines.Count -ne 1) { throw 'Missing or duplicate checksum' }
$hash = (Get-FileHash -Algorithm SHA256 -LiteralPath $file -ErrorAction Stop).Hash
if ($hash -ne $lines[0].Substring(0,64)) { throw 'Checksum mismatch' }
& ".\$file" --version
```

For a faster local multicore build on compatible AMD systems see
[thread and compiler settings](../docs/gorgon-halo.md#120-release-check).
The official Linux executable runs without the ROCm toolchain.

## Local registry preview on main

The 1.8.0 tag is usable directly and declares the `ft_` module prefix for registry checks. Availability of that custom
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
templates use the named [1.8.0 source archive](https://github.com/pueo-labs/fortransformer/releases/download/v1.8.0/fortransformer-source.tar.gz)
with SHA-256 `71d66b2293492c742bca94b30d65e5685e8def180ffb6a4247a5847d244f0ae8`.
The automatically generated GitHub source links have different archive bytes.
No external package listing is implied.

The [1.8.0 release run](https://github.com/pueo-labs/fortransformer/actions/runs/51882400515)
tested the offline workbench and ran each CLI on a fresh host, including
synthetic inference, selective retrieval, abstention, checkpoint restore,
source reattachment and still SVG export. All ten
asset digests matched GitHub. The nine entries in `SHA256SUMS.txt`
matched their downloads. All nine attestations verified against the tagged
release workflow and all 274 archived files matched their Git
blobs at `d88357bec0d6335c5f2969be172a1d62f96a6ebf`. The tag contains the
previous draft package digests. Use the recipes on main for 1.8.0.
The named source digest becomes available only after publication.
An offline CI check compares the draft formula, recipe and registry pins.
It cannot confirm upstream availability.

| Check | Observed result |
|---|---|
| Windows x86_64, fpm 0.14.0, GCC 16.2.0 UCRT64 | A fresh 1.6.0 Git dependency resolved to the tagged commit, then compiled and matched a [schema](../docs/schema-output.md) under `-fcheck=all`. |
| Windows and Linux x86_64 downloads, 1.3.0 | Both gave the same eight-token continuation as the mandatory Radeon build on the generated `release_fixture` model with `hello world`. |
| Linux x86_64 conda, rattler-build 0.82.0 | The 1.6.0 recipe built from the named source with conda-forge gfortran 16.2.0 on a hosted runner, and its package tests passed. They include a [separately linked Fortran consumer](conda-forge/consumer.f90) that fits a head and checks the class index and label. |
| Homebrew, macOS 15 arm64 | The 1.6.0 formula installed from source on a hosted runner. Its test, `brew audit --strict --online --new` and `brew style` passed. |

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
   - Formula using `depends_on "fpm" => :build` and `depends_on "gcc"`.
   - Audit locally with `brew audit --strict --new fortransformer.rb`.
