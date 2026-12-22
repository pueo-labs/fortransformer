# Security

Model files, adapters, saved sessions, schemas and protocol messages can come from strangers, so this project treats every one of them as hostile input. A file should end in a result or an error. It must never cause a crash, a write outside an array, a read of another file or terminal control codes.

## Report a problem

Use **Report a vulnerability** in the repository's Security tab if it is there. Otherwise open an issue that says only that you found a security problem, without the details, and the maintainer will arrange a private place for them.

Useful reports name the version (`fortransformer --version`), the system, the command and the smallest file that shows the problem. Please do not attach model weights.

## Which versions get fixes

The latest release. Fixes are listed in the [release notes](CHANGELOG.md).

## What counts

| In scope | Out of scope |
|---|---|
| A crafted file or message that crashes the program, corrupts memory or uses memory without limit | Wrong or harmful text from a model |
| A model or client that reads files it was not allowed to read, in `agent`, `team`, `mcp`, `a2a` or `pi` | Files you allowed with `--allow-files` or added yourself |
| Text in a prompt or a source that forges chat control tokens | Prompt injection that only persuades a model |
| A signature that `verify` should refuse | A passphrase given with `--passphrase`, which other users of the machine can see |

## What is checked

- Every pull request runs all tests under the address and undefined behavior sanitizers, and with array bounds checks.
- [fuzz_files.f90](example/fuzz_files.f90) damages twelve kinds of input and reads them back. Run it longer with `fpm run --profile strict --example fuzz_files -- 600 7`.
- The program opens no network connection. Release files come with SHA-256 sums and a signed record of the commit that built them. See [packaging](packaging/README.md).
