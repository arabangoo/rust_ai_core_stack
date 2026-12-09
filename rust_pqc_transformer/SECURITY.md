# Security policy

## Reporting a vulnerability

Please report security problems privately through GitHub's
[private vulnerability reporting](https://github.com/arabangoo/rust_pqc_transformer/security/advisories/new)
for this repository. Do not open a public issue for a vulnerability.

Include the version (`pqct --version`), the input that triggers the problem if you can
share it, and what you expected. You will get an acknowledgement, and the fix and its
release will be coordinated with you.

## What counts

This library reads untrusted files and must never:

- panic, hang or exhaust memory on any input file;
- read the content of a private key or key store, or put secret material into any output;
- turn a source it could not read into a passing result;
- report a verdict that a policy bundle does not support.

A report that shows any of these is a security issue. Disagreement with how a published
rule is encoded in a bundle is a correctness issue and can be raised publicly.

## Scope

The library does not perform cryptographic operations. Validation status of the modules
it names (for example FIPS 140-3 certificates) is the responsibility of those modules.
