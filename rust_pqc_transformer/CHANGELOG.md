# Changelog

All notable changes to this project are recorded here. Versions follow
[Semantic Versioning](https://semver.org/).

## Unreleased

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
