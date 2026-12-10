# Changelog

All notable changes to this project are recorded here. Versions follow
[Semantic Versioning](https://semver.org/).

## Unreleased

## 0.2.0

The engine now proposes the change, not only the finding. It still writes nothing.

- Remediation plan (`plan` module). Every verdict other than `allowed` and
  `exception` becomes an `edit`, `review` or `manual` item with the location, the
  flagged algorithms, the standard, what the server needs, and commands to run before
  and after the change.
- Key-exchange edits for nginx, Apache httpd, HAProxy, `openssl.cnf`, `java.security`
  and OpenSSH `KexAlgorithms`. The replacement is the first hybrid ML-KEM group or SSH
  method that the same bundle allows at the same date (`X25519MLKEM768` and
  `mlkem768x25519-sha256` under NIST IR 8547, `MLKEM1024` for TLS under CNSA 2.0, and
  none for SSH and Java there). It goes in front of the existing list, which stays as
  fallbacks, in the list's own separator style, including the OpenSSL 3.5 tuple form.
  A TLS protocol line without TLS 1.3 gets TLS 1.3 added.
- All edits as one unified diff for `patch -p0`, with CRLF line endings and a missing
  final newline preserved.
- An edit is proposed only when the file still has the digest recorded at scan time.
  Observations without a digest, such as those read from a CBOM, get `manual` items.
- Group lists written as `DEFAULT` are flagged with CVE-2026-2673 (OpenSSL 3.5 before
  3.5.6 and 3.6 before 3.6.2).
- CLI: `--plan <FILE>` (Markdown) and `--patch <FILE>` on `pqct scan` and `pqct judge`.
- Python: `output="plan"`, `"plan-report"` and `"patch"`; type stubs updated.
- Tests: `tests/plan.rs` (9) and unit tests for locating directives, list separators
  and diff hunks.

## 0.1.1

- Update `serde`, `serde_core` and `serde_derive` from 1.0.229 to 1.0.230.
  1.0.229 was yanked from crates.io. No change in behaviour or output.

## 0.1.0

First release.

- Algorithm registry with identifiers checked against FIPS 203/204/205, RFC 9802,
  RFC 10024, RFC 10042, RFC 10073, RFC 9964 and the IANA TLS and COSE registries.
- Policy engine and six built-in bundles: `us-nist-ir8547`, `us-federal-hva`,
  `us-cnsa-2.0`, `uk-ncsc`, `eu-roadmap`, `kr-provisional` (provisional).
- Offline scanner: X.509 certificates (PEM, DER), nginx, Apache httpd, HAProxy,
  `openssl.cnf`, `java.security` named groups, OpenSSH configuration and public keys,
  Kubernetes TLS Secrets and cert-manager `Certificate` private-key settings.
- CycloneDX 1.7 CBOM export with algorithm family, elliptic curve, parameter set and
  classical and quantum security levels; import of CBOMs from other tools.
- Markdown report, `pqct` command line, Python binding (abi3, Python 3.9 or later).
- CBOM output validates against the CycloneDX 1.7.2 release schema. Families that
  1.7.2 does not list (composite ML-DSA, HQC, FN-DSA) are left out of
  `algorithmFamily` and kept in the `pqct:family` property.
- OpenSSH composite host and user keys `ssh-mldsa44-ed25519` (experimental tier).
- Minimum supported Rust version 1.88.
- CBOM import keeps the meaning of foreign parameters: the hash named by a signature
  OID is used instead of the parameter set (ecdsa-with-SHA256 is no longer shown as a
  256-bit key), and a curve is read from `ellipticCurve`.
