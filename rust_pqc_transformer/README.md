# rust_pqc_transformer

> **Post-quantum transition engine, written in Rust: inventory, policy judgement, priority order and a remediation plan.**
>
> It finds where public-key cryptography is used in certificates, TLS and SSH configuration and Kubernetes manifests. It judges every use against a published transition rule set at a date you choose and puts the results in priority order. For key exchange it then proposes the change: the exact configuration line to edit, as a patch, with the checks to run before and after. It records the evidence as a CycloneDX 1.7 cryptography bill of materials (CBOM) and as a report for people. It runs offline, gives the same answer for the same input, never changes a file, and contains no cryptographic code.

This document is the **complete developer manual** for the library. It covers what the library does, a quick start, installation, the architecture, the algorithm registry, policy bundles and how to write one, how the scanner treats each input, output formats (including the remediation plan) and exit codes, the command line, the Python and Rust APIs, pipeline integration, guarantees and limits, validation results, how to add a scanner, the build and test workflow, and the directory layout.

**Key references**

1. NIST IR 8547, Transition to Post-Quantum Cryptography Standards (final, 2026-10-27; the dates encoded in the default bundle) - https://nvlpubs.nist.gov/nistpubs/ir/2026/NIST.IR.8547.pdf
2. FIPS 203, 204 and 205: ML-KEM, ML-DSA and SLH-DSA (the standardised algorithms the registry recognises) - https://doi.org/10.6028/NIST.FIPS.203 , https://doi.org/10.6028/NIST.FIPS.204 , https://doi.org/10.6028/NIST.FIPS.205
3. RFC 10024, hybrid key agreement for TLS 1.3 (`X25519MLKEM768` and the other TLS hybrid groups) - https://datatracker.ietf.org/doc/rfc10024/
4. RFC 10042, hybrid key exchange for SSH (`mlkem768x25519-sha256` and the other SSH hybrids) - https://datatracker.ietf.org/doc/rfc10042/
5. CycloneDX 1.7, ECMA-424 (the CBOM format written and read) - https://cyclonedx.org/docs/1.7/json/
6. Cost of Delay for Post-Quantum Migration: Putting Classical and Harvest-Now-Decrypt-Later Risk on One Ordered List (why key establishment comes before signatures in the report) - https://arxiv.org/abs/2610.09029

**Status.** Version 0.2.0, published on PyPI as [`rust_pqc_transformer`](https://pypi.org/project/rust_pqc_transformer/). Facts about standards were checked on 2026-12-08, and the TLS library, OpenSSH, nginx and JDK facts behind the remediation plan on 2026-12-10. Versions and dates will age.

---

## Table of Contents

1. [Key Features](#1-key-features)
2. [Quick Start](#2-quick-start)
3. [Installation and Cargo Features](#3-installation-and-cargo-features)
4. [Architecture](#4-architecture)
5. [Concepts](#5-concepts)
6. [Algorithm Registry](#6-algorithm-registry)
7. [Policy Bundles](#7-policy-bundles)
8. [Scanner Inputs](#8-scanner-inputs)
9. [Output Reference](#9-output-reference)
10. [CLI Tool (`pqct`)](#10-cli-tool-pqct)
11. [Python Bindings](#11-python-bindings)
12. [Rust API](#12-rust-api)
13. [Embedding into a Pipeline](#13-embedding-into-a-pipeline)
14. [Guarantees, Limits and Security](#14-guarantees-limits-and-security)
15. [Validation](#15-validation)
16. [Standards Status](#16-standards-status)
17. [Roadmap](#17-roadmap)
18. [Adding a Scanner](#18-adding-a-scanner)
19. [Build and Testing](#19-build-and-testing)
20. [Directory Layout](#20-directory-layout)
21. [Related Projects](#21-related-projects)
22. [References](#22-references)
23. [Changelog and License](#23-changelog-and-license)

---

## 1. Key Features

- **Answers "what must change, by when, under which rule".** Every verdict carries four things: the rule id, the cited clause of the source document, the date of the next change, and the digest of the bundle that produced it.
- **Proposes how to change it.** For key exchange in nginx, Apache httpd, HAProxy, `openssl.cnf`, `java.security` and `sshd_config`, the remediation plan gives the line to edit and writes all edits as one unified diff. The replacement is the first hybrid ML-KEM group or SSH method that the same policy bundle allows at the same date, put in front of the existing list so that older peers still connect. Each edit lists what the server needs (for example OpenSSL 3.5 or later), a check to run before applying and one to run after. Signatures and other cases the plan cannot edit get a written instruction instead.
- **Six built-in policy bundles**: NIST IR 8547, US federal high-value systems, NSA CNSA 2.0, UK NCSC, the EU roadmap and a provisional Korean bundle. Bundles are TOML data files. When a rule changes, you replace a file and do not rebuild.
- **Offline scanner** for X.509 certificates, nginx, Apache httpd, HAProxy, `openssl.cnf`, `java.security`, OpenSSH configuration and keys, Kubernetes TLS Secrets and cert-manager `Certificate` resources.
- **One registry for every name.** A TLS group code point, an X.509 OID, an OpenSSH algorithm name and a COSE number for the same algorithm resolve to one entry.
- **CycloneDX 1.7 in and out.** Output validates against the CycloneDX 1.7.2 schema. CBOMs from other tools (for example CBOMkit-theia) can be judged with the same bundles.
- **Deterministic.** You always pass in the evaluation date, and the engine never reads the clock. The same input, bundle and date give byte-identical verdicts.
- **Honest about gaps.** A file it cannot read is reported as `collect-failed`, and an algorithm it cannot resolve as `unknown`. Either one sets exit code 30. Missing evidence never becomes `allowed`.
- **Never touches secrets.** Private keys and key stores are recorded as present and are never opened or decoded.
- **Pure Rust, no C code in the dependency tree.** It ships as one executable or one Python wheel (abi3, Python 3.9 or later).

What it does not do:

- Implement or call ML-KEM, ML-DSA or any other algorithm.
- Apply changes. The plan and the patch are proposals; a person reviews them, applies them and runs the listed checks. The engine cannot see which TLS library version a server is built with, so it cannot know whether an edit will start.
- Replace certificates or signature algorithms. TLS authentication with ML-DSA is not yet standardised, so the plan gives guidance for signatures, not edits.
- Scan source code or binaries.
- Probe live endpoints. This is planned for stage 2.
- Give legal advice.

---

## 2. Quick Start

### CLI

```bash
cargo build --release --features cli

pqct scan ./estate --policy us-nist-ir8547 --at 2031-01-01 \
  --json verdicts.json --cbom cbom.json --report report.md
echo $?    # 10: at least one deprecated use, nothing disallowed, nothing unreadable
```

Here is a run over an nginx configuration, an `sshd_config` and one RSA certificate. The report starts like this (shortened):

```text
## Summary

| Verdict | Count |
| --- | --- |
| deprecated | 16 |
| allowed | 2 |

## Needs attention

| Verdict | Algorithm | Usage | Location | Rule | Reason | Next change |
| deprecated | X25519 | key establishment | `estate/etc/nginx/nginx.conf:7` | `classical-key-establishment` | deprecated after 2030-12-31 (NIST IR 8547, section 4 (quantum-vulnerable key establishment)) | 2035-12-31 |
| deprecated | sntrup761x25519-sha512 | key establishment | `estate/etc/ssh/sshd_config:4` | `ntru-prime-hybrid` | deprecated after 2030-12-31 (NIST IR 8547, section 4 (only the X25519 component is approved and it is quantum-vulnerable)) | 2035-12-31 |
| deprecated | RSA (2048 bits) | signature (sign) | `estate/etc/ssl/server.crt:1` | `classical-signature` | deprecated after 2030-12-31 (NIST IR 8547, section 4 (quantum-vulnerable digital signatures)) | 2035-12-31 |

## Allowed

| Algorithm | Usage | Location | Rule | Allowed until |
| X25519MLKEM768 | key establishment | `estate/etc/nginx/nginx.conf:7` | `hybrid-key-establishment` | no date set |
| mlkem768x25519-sha256 | key establishment | `estate/etc/ssh/sshd_config:4` | `hybrid-key-establishment` | no date set |
```

Add `--plan` and `--patch` to get the remediation plan and the proposed edits. Nothing on disk changes:

```bash
cd tests/fixtures
pqct scan estate --policy us-nist-ir8547 --at 2031-01-01 \
  --plan plan.md --patch remediation.patch
patch -p0 --dry-run < remediation.patch    # check that it applies, then apply it yourself
```

Over the test estate the plan has 3 edits, 3 reviews and 20 manual items. The first edit (shortened):

````text
## 1. Add hybrid key exchange `X25519MLKEM768`

- Location: `estate/apache/ssl.conf:5`
- Action: edit
- Proposed: `X25519MLKEM768`
- Standard: RFC 10024 (hybrid ML-KEM key agreement for TLS 1.3)

```diff
-    SSLOpenSSLConfCmd Groups secp384r1:ffdhe2048
+    SSLOpenSSLConfCmd Groups X25519MLKEM768:secp384r1:ffdhe2048
```

Requires:

- A TLS library that implements `X25519MLKEM768`: OpenSSL 3.5 or later. An older library rejects the name and the server does not start
- TLS 1.3 enabled: hybrid groups exist only in TLS 1.3
````

### Python

```bash
pip install rust_pqc_transformer
```

```python
import json
import rust_pqc_transformer as pqct

result = json.loads(pqct.scan_paths(["estate"], "us-nist-ir8547", "2031-01-01"))
print(result["exit_code"], len(result["verdicts"]))          # 10 18
for v in result["verdicts"][:2]:
    print(v["result"], v.get("rule"), v.get("next_change"))  # deprecated classical-key-establishment 2035-12-31

plan = json.loads(pqct.scan_paths(["estate"], "us-nist-ir8547", "2031-01-01", output="plan"))
for item in plan["items"]:
    if item["action"] == "edit":
        print(item["path"], item["line"], item["after"].strip())
```

### Rust

```rust
use rust_pqc_transformer::{bundles, policy, report, scan, Date, EvalContext};

fn main() -> rust_pqc_transformer::Result<()> {
    let found = scan::scan(&["estate"], &scan::ScanOptions::default())?;
    let bundle = bundles::load("us-nist-ir8547")?;
    let ctx = EvalContext {
        at: Date::parse("2031-01-01")?,
        system_class: bundle.class(None)?,
        exceptions: vec![],
    };
    let verdicts = policy::evaluate(&found.observations, &bundle, &ctx);
    print!("{}", report::markdown(&found.collected_at, &found.observations, &verdicts, &bundle, &ctx));
    std::process::exit(rust_pqc_transformer::exit_code(&verdicts));
}
```

---

## 3. Installation and Cargo Features

```bash
pip install rust_pqc_transformer          # Python wheel (abi3, Python 3.9 or later)
cargo build --release --features cli      # command line tool: target/release/pqct
```

The crate is not published on crates.io. Use it as a Rust dependency from Git, pinned to a release tag:

```toml
[dependencies]
rust_pqc_transformer = { git = "https://github.com/arabangoo/rust_pqc_transformer", tag = "v0.2.0" }
```

| Feature | Default | Adds |
| --- | --- | --- |
| (none) | yes | The library: registry, scanner, policy engine, CBOM, report, remediation plan |
| `cli` | no | The `pqct` binary (`clap`) |
| `python` | no | The Python extension module (`pyo3`, abi3). `pyproject.toml` turns it on for `maturin` |

The minimum supported Rust version is 1.88. The runtime dependencies are `serde`, `serde_json`, `toml`, `thiserror`, `sha2`, `base64`, `time` and `x509-parser`. None of them builds C code.

---

## 4. Architecture

```mermaid
flowchart TD
    F[Files: certificates, TLS and SSH configuration, Kubernetes manifests] --> S[Scanner]
    X[CBOM from another tool] --> I[CBOM import]
    S --> O[Observations]
    I --> O
    R[Algorithm registry] --> S
    R --> I
    O --> P[Policy engine]
    B[Policy bundle, TOML] --> P
    E[Exceptions, TOML] --> P
    T[Evaluation date, passed in] --> P
    P --> V[Verdicts with rule, citation, next change]
    V --> C[CycloneDX 1.7 CBOM]
    V --> H[Markdown report]
    V --> J[JSON]
    V --> L[Remediation planner]
    B --> L
    F -. read again, digest checked .-> L
    L --> M[Plan items and unified diff]
```

- The **scanner** reads files and emits observations. It never modifies its targets and never decodes private keys.
- The **registry** turns every spelling of an algorithm (OID, TLS code point, OpenSSL or OpenSSH name, alias) into one entry.
- The **policy engine** is a pure function. It takes observations, one bundle, one evaluation date and one system class, and returns one verdict per judged observation. It reads no clock, network or file.
- **Output** is written from observations and verdicts together. Every verdict can therefore be traced to a file, a line and the digest of that file at collection time.
- The **remediation planner** (`src/plan.rs`) turns verdicts into plan items. It reads each configuration file again, compares it with the digest recorded at scan time, and judges each replacement candidate with the same bundle and date before proposing it. It returns text and writes nothing; the CLI and Python decide where the text goes.

---

## 5. Concepts

**Observation.** One fact about one use of cryptography: what it is, where it was seen and how. It never contains secret material.

| Kind | Meaning |
| --- | --- |
| `file-present` | The artefact exists on disk (a certificate, a key, a key store) |
| `config-allowed` | A configuration file permits it (a cipher, group or host-key list) |
| `imported` | Another tool reported it in its CBOM. How it was established is that tool's claim |
| `collect-failed` | The source could not be read. This is not the same as "nothing found" |
| `negotiated` | A specific connection used it. Reserved for stage 2 and not produced yet |

A setting that permits a group says nothing about what a client and server actually negotiate. The scanner does not infer one from the other.

**Usage and action.** Every algorithm observation has a usage, either `key-establishment` or `signature`. Where it can be told, it also has an action: `generate`, `sign`, `verify`, `agree`, `encapsulate` or `decapsulate`. At the place that holds a certificate, the certificate's key is a signing key. A key in `authorized_keys` is trusted to verify. Rules can treat these differently, for example by forbidding new signing while still allowing existing signatures to be verified.

**Verdict.** The result for one observation under one bundle at one date:

| Result | Meaning |
| --- | --- |
| `allowed` | Permitted at the evaluation date. `next_change` says when that ends, if the rule sets a date |
| `deprecated` | Past the deprecation date. Still permitted until `next_change` |
| `disallowed` | Past the disallowance date, or forbidden outright |
| `exception` | Would be deprecated or disallowed, but an unexpired exception covers it |
| `unknown` | Not enough evidence: an unresolved name, an unreadable source, no rule that covers it, or a rule that leaves it open |

**System class.** A bundle can define classes such as `high-value`, `nss` or `high-risk`, each with its own rules. The operator chooses the class. Each bundle has a default.

---

## 6. Algorithm Registry

The registry has 78 entries. Each entry records:

- an id, a family, a kind, a tier and aliases
- the identifier in every namespace that names the algorithm: X.509 OID, TLS group or signature scheme code point, COSE number, PKCS#11 mechanism
- the NIST security category
- the standard that defines it

The kinds are key establishment, signature, key transport, hybrid KEM, composite signature and stateful signature.

| Example entry | Family | Identifiers | Standard |
| --- | --- | --- | --- |
| `X25519MLKEM768` | Hybrid-ML-KEM | TLS group 0x11EC | RFC 10024 |
| `SecP256r1MLKEM768`, `SecP384r1MLKEM1024` | Hybrid-ML-KEM | TLS groups 0x11EB, 0x11ED | RFC 10024 |
| `mlkem768x25519-sha256` | Hybrid-ML-KEM | OpenSSH name, default since OpenSSH 10.0 | RFC 10042 |
| `ML-KEM-512`, `-768`, `-1024` | ML-KEM | `CKM_ML_KEM` | FIPS 203 |
| `ML-DSA-44`, `-65`, `-87` | ML-DSA | OIDs `2.16.840.1.101.3.4.3.17` to `.19`, TLS 0x0904 to 0x0906, COSE -48 to -50, `CKM_ML_DSA` | FIPS 204 |
| SLH-DSA, 12 parameter sets | SLH-DSA | OIDs `2.16.840.1.101.3.4.3.20` to `.31`, `CKM_SLH_DSA` | FIPS 205 |
| `MLDSA44-Ed25519-SHA512` and the other composites | Composite-ML-DSA | OIDs from `1.3.6.1.5.5.7.6.37` | RFC 10073 |
| `ssh-mldsa44-ed25519` | Composite-ML-DSA | OpenSSH name, enabled in OpenSSH 10.6 | Internet-Draft |
| `sntrup761x25519-sha512` | NTRU-Prime | OpenSSH name | OpenSSH; not a NIST algorithm |
| `RSA`, `ECDSA`, `Ed25519`, `X25519`, `ECDH-P256`, `FFDHE2048` and others | classical | OIDs, TLS groups, OpenSSL names | various |

```bash
pqct registry show X25519MLKEM768
pqct registry show --tls-group 0x11EC
pqct registry show --oid 2.16.840.1.101.3.4.3.18
pqct registry list
```

```json
{
  "id": "X25519MLKEM768",
  "family": "Hybrid-ML-KEM",
  "kind": "hybrid-kem",
  "tier": "stable",
  "tls_group": 4588,
  "nist_category": 3,
  "primitive": "kem",
  "standard": "RFC 10024"
}
```

**Tiers.**

- `stable`: a published standard. ML-KEM, ML-DSA, SLH-DSA, the TLS and SSH hybrids, and composite ML-DSA for X.509.
- `experimental`: named but not final. FN-DSA and HQC (no draft FIPS yet), X-Wing, the Korean KpqC selections (HAETAE, AIMer, SMAUG-T, NTRU+), `ssh-mldsa44-ed25519` and `sntrup761x25519-sha512`.
- `legacy`: the quantum-vulnerable algorithms (RSA, DSA, ECDSA, EdDSA, ECDH, finite-field DH), plus pre-standard names such as `X25519Kyber768Draft00`. Pre-standard names are never aliases of the standards.

A bundle rule may name these families: `RSA`, `DSA`, `ECDSA`, `EdDSA`, `ECDH`, `FFDH`, `ML-KEM`, `ML-DSA`, `SLH-DSA`, `Hybrid-ML-KEM`, `Composite-ML-DSA`, `LMS`, `XMSS`, `FN-DSA`, `HQC`, `X-Wing`, `KpqC`, `Kyber-draft`, `NTRU-Prime`.

---

## 7. Policy Bundles

### Built-in bundles

The six bundles are compiled into the library, so an air-gapped site needs no extra files.

| Id | Encodes | Classes | Key dates |
| --- | --- | --- | --- |
| `us-nist-ir8547` | NIST IR 8547 (final, 2026-10-27), FIPS 203/204/205, SP 800-208, FIPS 186-5 | `general` | Quantum-vulnerable public-key algorithms deprecated after 2030-12-31, disallowed after 2035-12-31 |
| `us-federal-hva` | Executive Order 14412, OMB M-26-15 | `high-value` | PQC key establishment by 2030-12-31, signatures by 2031-12-31 |
| `us-cnsa-2.0` | NSA CNSA 2.0 | `nss` | ML-KEM-1024 and ML-DSA-87 only. Other parameter sets are not accepted, and hybrids are accepted only where NSA specifies them |
| `uk-ncsc` | NCSC post-quantum migration timelines | `general`, `priority` | Priority migration by 2031, complete by 2035 |
| `eu-roadmap` | EU coordinated implementation roadmap | `high-risk`, `medium-risk`, `low-risk` | High-risk by 2030-12-31, medium-risk by 2035-12-31 |
| `kr-provisional` | Korean national guidance, draft | `important`, `general` | Mostly `unknown` until the final text is published |

```bash
pqct policy list
pqct policy show us-cnsa-2.0
```

A bundle is this project's reading of a published document. It is not legal advice, and the document itself takes precedence. Authorities disagree on hybrids: NIST accepts them, the EU recommends them, and CNSA 2.0 restricts them. Whether a hybrid is acceptable is therefore a property of the bundle, not of the library.

### Bundle format

```toml
[bundle]
id = "us-nist-ir8547"                 # required
version = "2026.12.08"                # required
title = "NIST transition to post-quantum cryptography standards"
source = "NIST IR 8547 (final, 2026-10-27); FIPS 203, 204, 205"
min_reader = "0.1"                    # oldest library version that may read this file
provisional = false                   # optional; reported with every verdict
classes = ["general"]                 # system classes this bundle defines
default_class = "general"             # must be one of classes
note = "Free text shown by `pqct policy show`."   # optional

[[rule]]
id = "classical-key-establishment"    # unique within the bundle
family = ["RSA", "ECDH", "FFDH"]      # registry families, and/or
# algorithm = ["X25519"]              # registry ids
usage = ["key-establishment"]         # optional: key-establishment, signature
# actions = ["sign", "generate"]      # optional: generate, sign, verify, agree, encapsulate, decapsulate
# classes = ["high-value"]            # optional: only for these system classes
# verdict = "disallowed"              # optional: allowed (default), deprecated, disallowed, unknown
deprecated_after = "2030-12-31"       # optional
disallowed_after = "2035-12-31"       # optional
cite = "NIST IR 8547, section 4 (quantum-vulnerable key establishment)"   # required
# note = "..."                        # optional; the reason given for an `unknown` rule
```

Unknown keys are rejected. A bundle is also refused in any of these cases:

- `min_reader` is newer than the library.
- A family or algorithm is not in the registry.
- A rule names neither a family nor an algorithm.
- A rule uses a class the bundle does not declare.
- `deprecated_after` is later than `disallowed_after`.
- A rule id repeats.
- A rule has no citation.

### How a verdict is reached

1. The engine collects the rules that match the observation. The rule must list the algorithm id or its family, and `usage`, `actions` and `classes` must match when they are set.
2. The most specific rule wins. Naming the algorithm scores 4, limiting to classes scores 2, and limiting to actions scores 1. On a tie, the earlier rule in the file wins.
3. The rule's `verdict` (default `allowed`) is then moved by the dates. After `disallowed_after` it becomes `disallowed`. After `deprecated_after` it becomes `deprecated`, and `next_change` is set to `disallowed_after`.
4. If no rule matches, the verdict is `unknown`. The reason names the algorithm, usage and action that no rule covered.

### Writing your own bundle

Copy a built-in bundle (`bundles/*.toml` in the repository) and change its `id`. Then pass the file path where you would pass a built-in id:

```bash
pqct policy show us-nist-ir8547          # start from a known bundle
pqct scan ./estate --policy ./policies/bank-internal.toml --at 2030-06-30
```

Every verdict records the bundle id, the version, the SHA-256 digest of the file and whether the bundle is provisional. A report therefore states exactly which rule set produced it. Bundles are not signed yet, so compare the digest in each report with the digest you distributed.

### Exceptions

An accepted deviation goes in a separate TOML file. Pass it with `--exceptions` on the command line, or as `exceptions_toml` in Python:

```toml
[[exception]]
id = "EX-2031-007"
path_prefix = "/etc/appliance/"      # optional; every criterion given must match
algorithm = "RSA"                    # optional; registry id
# certificate = "f41a28ca..."        # optional; certificate SHA-256 fingerprint
owner = "network operations"
reason = "vendor firmware has no PQC support until the 2032 release"
expires = "2032-06-30"
approved_by = "CISO"
```

A matching, unexpired exception turns `deprecated` or `disallowed` into `exception` and keeps the underlying verdict in the reason. It never changes `unknown`. It stops applying on the day after `expires`.

---

## 8. Scanner Inputs

| Input | Recognised by | What is read |
| --- | --- | --- |
| X.509 certificates | `*.pem`, `*.crt`, `*.cer`, `*.der`, `*.cert`, `*.ca-bundle` | Public-key algorithm with size or curve, signature algorithm with hash, subject, issuer, serial, validity, SHA-256 fingerprint. A PEM bundle yields one certificate per block |
| nginx, Apache httpd, HAProxy | `*.conf`, `*.cfg` | Protocol versions, the key exchange and authentication of each cipher, and groups, from `ssl_protocols`, `ssl_ciphers`, `ssl_ecdh_curve` and the Apache and HAProxy equivalents |
| OpenSSL configuration | `openssl.cnf`, `*.cnf` | `MinProtocol`, `Groups` or `Curves`, `SignatureAlgorithms` |
| Java | `java.security` | `jdk.tls.namedGroups` only. The disabled-algorithm lists restrict rather than permit, so they are not judged |
| OpenSSH configuration | `sshd_config`, `ssh_config` | `KexAlgorithms`, `HostKeyAlgorithms`, `PubkeyAcceptedAlgorithms` (and the older `PubkeyAcceptedKeyTypes`), `HostbasedAcceptedAlgorithms`, `CASignatureAlgorithms`. The list prefixes `+` and `^` add and `-` removes. Patterns with `*` or `?` are reported as `unknown` |
| OpenSSH keys | `*.pub`, `authorized_keys`, `authorized_keys2`, `known_hosts`, `ssh_known_hosts` | Key type, and the modulus length of RSA keys. A `.pub` file is a signing key. Keys in the other files are trusted to verify |
| Kubernetes manifests | `*.yaml`, `*.yml` | TLS Secrets: `tls.crt` and `ca.crt`, either base64 under `data` or literal. `tls.key` is recorded as present and never decoded. cert-manager `Certificate`: the algorithm and size of the private key that will be generated (RSA 2048 when unset, as in cert-manager) |
| Private keys and key stores | `*.key`, `*.p8`, `*.p12`, `*.pfx`, `*.jks`, `*.jceks`, `*.keystore`, `*.bcfks` | Nothing. Only their existence is recorded |

How names are resolved:

- OpenSSL cipher aliases such as `HIGH` or `DEFAULT` depend on the OpenSSL build of the target machine. They are reported as `unknown` rather than guessed.
- TLS 1.3 cipher suites name only symmetric algorithms and produce no observation.
- `sntrup761x25519-sha512` combines X25519 with Streamlined NTRU Prime, which is not a NIST algorithm. Every bundle judges it by its classical half.
- Commented-out lines are ignored. A certificate signing request is not treated as a certificate.

How files are walked:

- Symbolic links are not followed, and `.git` directories are skipped.
- Files above 8 MiB are recorded as `collect-failed`.
- A file that cannot be opened or parsed is recorded as `collect-failed` with the reason.

The readers work line by line. They read the forms shown in each tool's own documentation. Templated manifests (Helm charts, Kustomize overlays) must be rendered first.

---

## 9. Output Reference

### JSON (`--json`, Python `output="json"`)

The top-level keys are `collected_at`, `evaluated_at`, `system_class`, `policy` (id, version, digest, provisional), `exit_code`, `observations` and `verdicts`. When the CLI is also given `--plan` or `--patch`, the file gains a `plan` key holding the plan items.

An observation:

```json
{
  "id": "obs-f0f899eccc11eaa8",
  "kind": "file-present",
  "collector": "pqct/0.2.0 certificate",
  "path": "estate/etc/ssl/server.crt",
  "line": 1,
  "source_digest": "2385dc3e10f39c94faf2fb5cba318d5cb67f727ece57d5474c1693369040f568",
  "note": "certificate subject public key",
  "subject": {
    "type": "algorithm",
    "seen": "1.2.840.113549.1.1.1",
    "algorithm": "RSA",
    "parameter": "2048 bits",
    "usage": "signature",
    "action": "sign",
    "certificate": "f41a28cac47c103c916e26062b9528c81b4ba7cdb1e85d03f470fb637f65b497"
  }
}
```

Its verdict:

```json
{
  "observation": "obs-f0f899eccc11eaa8",
  "result": "deprecated",
  "rule": "classical-signature",
  "cite": "NIST IR 8547, section 4 (quantum-vulnerable digital signatures)",
  "reason": "deprecated after 2030-12-31",
  "next_change": "2035-12-31",
  "bundle": {"id": "us-nist-ir8547", "version": "2026.12.08", "digest": "77d68e75...", "provisional": false},
  "evaluated_at": "2031-01-01",
  "system_class": "general"
}
```

Subject types:

| Type | Fields |
| --- | --- |
| `algorithm` | As in the example above |
| `certificate` | Fingerprint, TBS digest, subject, issuer, serial, validity, and the public-key and signature algorithms with their parameters |
| `protocol` | `tls` and a version |
| `key-material` | Material and format. Never the contents |
| `unreadable` | No fields |

An observation id is a hash of the observation's content, so it is the same in every run.

### CycloneDX 1.7 CBOM (`--cbom`, Python `output="cbom"`)

| Component | `bom-ref` | Content |
| --- | --- | --- |
| Algorithm | `alg:<registry id>[:<parameter>]`, for example `alg:RSA:2048` | OID, and `algorithmProperties`: primitive, `algorithmFamily`, `ellipticCurve`, `parameterSetIdentifier`, `classicalSecurityLevel`, `nistQuantumSecurityLevel`, crypto functions |
| Certificate | `cert:<SHA-256 fingerprint>` | `certificateProperties`, with `relatedCryptographicAssets` pointing at the algorithm components |
| Protocol | `protocol:tls:<version>` | `protocolProperties` |
| Key material | `material:<kind>:<format>`, one per kind and format, with one occurrence per file | `related-crypto-material`, type and format only |

Each occurrence in `evidence.occurrences` has the file, the line and an `additionalContext` string. That string holds the usage, the action, the name as seen, the verdict, the rule and the observation id.

Properties with the `pqct:` prefix:

- On components: `pqct:algorithm`, `pqct:family`, `pqct:tier` and `pqct:worst-verdict`.
- In `metadata.properties`: the policy id, version, digest and provisional flag, the evaluation date, the system class, the exit code, and any `pqct:collect-failed` entries.

`serialNumber` is a UUID derived from the content, so equal input gives an equal document.

The CycloneDX 1.7.2 schema has no `algorithmFamily` value for composite ML-DSA, HQC or FN-DSA (Falcon). Those components are written without the field and keep the family in `pqct:family`.

`pqct judge` reads such a document back. To identify an algorithm it uses `pqct:algorithm` first, then the OID, then `algorithmFamily` with `parameterSetIdentifier`, then the name. Collection failures recorded in `metadata.properties` are carried back as well. Re-judging a CBOM therefore cannot turn "could not read" into a pass.

### Markdown report (`--report`, Python `output="report"`)

The report has these sections:

1. A header: bundle, digest, system class, dates and exit code.
2. A summary of the count for each verdict.
3. "Needs attention": every verdict other than `allowed`. The worst verdicts come first. Within a verdict, key establishment comes before signatures, then rows follow the location.
4. "Allowed", with the date each permission ends.
5. Certificates, with every location each one was found at.
6. Protocol versions permitted by configuration.
7. Key material that was found. Its content is not read.

Collection failures appear under "Needs attention" as `unknown`.

### Remediation plan (`--plan`, `--patch`, Python `output="plan"`)

The plan turns every verdict other than `allowed` and `exception` into one item. Observations on the same file and line are grouped, so one configuration line gives at most one key-exchange item and one signature item. Each item has one of three actions:

| Action | Meaning | When |
| --- | --- | --- |
| `edit` | A one-line change with the exact text before and after. It is also in the patch | A key-exchange list the plan can locate and that has no allowed post-quantum entry yet; a TLS protocol line that does not permit TLS 1.3 |
| `review` | The post-quantum option is already in place. What remains is a decision about classical fallbacks | The list already offers a post-quantum key exchange that the bundle allows; `KexAlgorithms +...` appends classical methods to the OpenSSH default |
| `manual` | No edit is proposed. `detail` says what to do instead | Signatures, TLS 1.2 cipher suites, group lists written as `DEFAULT`, directives the plan does not edit, no allowed candidate, sources that cannot be read or changed after the scan |

**How the replacement is chosen.** The candidates are not hard-coded into the answer. Each one is judged with the same bundle, date and system class as the scan (exceptions are left out), and the first one judged `allowed` is proposed:

| Configuration | Candidates, in order |
| --- | --- |
| TLS: nginx, Apache httpd, HAProxy, `openssl.cnf` | `X25519MLKEM768`, `SecP256r1MLKEM768`, `SecP384r1MLKEM1024`, `MLKEM1024` (pure ML-KEM, last because its TLS document is still a draft) |
| `java.security` (`jdk.tls.namedGroups`) | The three hybrids. JDK 27 does not implement pure ML-KEM in TLS |
| `sshd_config`, `ssh_config` (`KexAlgorithms`) | `mlkem768x25519-sha256`, `mlkem768nistp256-sha256`, `mlkem1024nistp384-sha384` |

Under `us-nist-ir8547` the result is `X25519MLKEM768` and `mlkem768x25519-sha256`. Under `us-cnsa-2.0` it is `MLKEM1024` for TLS, because that bundle disallows the ML-KEM-768 hybrids and leaves the ML-KEM-1024 hybrids undetermined. For SSH and Java no candidate is allowed, and the plan says so in a `manual` item instead of guessing.

**What an edit changes.** The candidate is inserted in front of the existing list, and every existing entry stays as a fallback. Removing hybrid-incapable fallbacks makes peers without hybrid support fail the handshake, so that is left to a `review`. The edit follows the separator the list already uses (`:`, `,` or `, `) and the OpenSSL 3.5 tuple form (`*X25519MLKEM768/` when the list starts with `*` or contains `/`). Trailing comments and `;` are kept. Edited directives:

- nginx `ssl_ecdh_curve`, `proxy_ssl_ecdh_curve`, `ssl_conf_command Groups` (or `Curves`)
- Apache `SSLOpenSSLConfCmd Groups` (or `Curves`) and the proxy form
- HAProxy `ssl-default-bind-curves`, `ssl-default-server-curves`, and `curves` on `bind`, `server` and `default-server` lines
- `openssl.cnf` `Groups` and `Curves`
- `java.security` `jdk.tls.namedGroups`
- OpenSSH `KexAlgorithms`, including the `^` (prepend) form. `-` (remove) lines are not edited
- nginx `ssl_protocols` and Apache `SSLProtocol` get ` TLSv1.3` or ` +TLSv1.3` when they do not permit TLS 1.3, because hybrid groups exist only in TLS 1.3

**Safety checks before an edit.**

- The file is read again and its SHA-256 digest must equal the `source_digest` recorded at scan time. If it differs, the item becomes `manual` ("the file changed after it was scanned").
- Observations without a recorded digest are never edited. A CBOM from any tool names paths but not file digests, so `pqct judge ... --plan` gives `manual` items only.
- A line number of 0, or one past the end of the file, gives a `manual` item.
- A line already changed by another edit is not edited twice.

**Item fields** (JSON, kebab-case values):

| Field | Content |
| --- | --- |
| `id` | `plan-` and 12 hex characters, a hash of path, line, action and summary. Stable between runs |
| `action` | `edit`, `review` or `manual` |
| `path`, `line` | The location, as in the observations |
| `usage` | `key-establishment` or `signature`. Absent for protocol edits |
| `verdict` | The most severe verdict among the covered observations |
| `summary`, `detail` | One-line title and the explanation, including the flagged algorithms |
| `before`, `after` | The line as it is and as proposed (edits only) |
| `proposed` | Registry id of the proposed algorithm |
| `standard` | For example "RFC 10024 (hybrid ML-KEM key agreement for TLS 1.3)" |
| `requires` | What the server must have for the edit to work, for example "OpenSSL 3.5 or later" or "JDK 27 or later (JEP 527)" |
| `check` | Commands to run before applying, for example `nginx -V 2>&1 \| grep -i openssl` and `nginx -t`, or `ssh -Q kex \| grep -x mlkem768x25519-sha256` and `sshd -t -f <file>` |
| `verify` | Commands that show the change took effect, for example `openssl s_client -connect <host>:443 -groups X25519MLKEM768 -brief < /dev/null` or `ssh -v <host> exit 2>&1 \| grep 'kex: algorithm'` |
| `rules` | The bundle rules behind the item |
| `observations` | The observation ids the item covers |

Items are ordered by verdict (worst first), then key exchange before protocol before signature, then edit before manual before review, then path and line.

**The patch.** `--patch` (Python `output="patch"`) writes every `edit` item as one unified diff:

- The file names are the scanned paths, with no `a/` and `b/` prefixes, so apply it with `patch -p0` from the directory the scan ran in. Scan with relative paths: with absolute file names `patch -p0` changes the original files wherever it runs, and trying it on a copy first means stripping the leading directories with `-p<n>`.
- Three lines of context. Edits close to each other share a hunk.
- CRLF line endings are kept, and a missing final newline is marked with `\ No newline at end of file`.
- With nothing to edit, the patch is empty.

**The plan for people.** `--plan` (Python `output="plan-report"`) writes Markdown: the counts per action, a priority table, then one section per item with its diff, requirements, and the commands to run before and after, and finally the commands to dry-run, apply and undo the patch.

### Exit codes

| Code | Meaning |
| --- | --- |
| 0 | Every judged observation is `allowed`, or covered by an unexpired exception |
| 10 | At least one `deprecated`, none `disallowed` |
| 20 | At least one `disallowed` |
| 30 | At least one `unknown` or `collect-failed`. This outranks 10 and 20, so a pipeline cannot pass just because a source could not be read |
| 2 | Usage or input error: bad arguments, an unknown bundle, an invalid date, or a class the bundle does not define |

---

## 10. CLI Tool (`pqct`)

```bash
# Scan files and directories and judge what was found
pqct scan <PATHS>... --policy <ID|FILE> --at <YYYY-MM-DD> \
  [--system-class <CLASS>] [--exceptions <FILE>] \
  [--json <FILE>] [--cbom <FILE>] [--report <FILE>] [--plan <FILE>] [--patch <FILE>] \
  [--collected-at <RFC3339>]

# Judge a CycloneDX CBOM produced by another tool or by pqct
pqct judge <CBOM_FILE> --policy <ID|FILE> --at <YYYY-MM-DD> \
  [--system-class <CLASS>] [--exceptions <FILE>] [--json <FILE>] [--cbom <FILE>] [--report <FILE>] \
  [--plan <FILE>] [--patch <FILE>]

# Registry and bundles
pqct registry show <NAME> | --oid <OID> | --tls-group <0xNNNN>
pqct registry list
pqct policy list
pqct policy show <ID>
```

- `--at` is required. The tool never assumes today.
- `--policy` takes a built-in id or the path of a bundle file.
- Without `--json`, `--cbom`, `--report`, `--plan` or `--patch`, the report goes to standard output.
- `--plan` writes the remediation plan as Markdown and `--patch` the proposed edits as a unified diff. Neither changes a scanned file. With either one, `--json` also holds the plan items. The exit code is the same with or without them.
- `pqct judge` reads no file digests from a CBOM, so its plan has `manual` items only, never edits.
- Scan with relative paths when you want a patch. The patch names files as they were scanned, so relative names let you apply it to a copy of the tree, or under another root, before the live files.
- `--collected-at` fixes the recorded collection time. With it, every output is byte-identical between runs.

Examples:

```bash
pqct scan ./estate --policy eu-roadmap --system-class high-risk --at 2030-06-30
pqct scan /etc /opt/app --policy us-cnsa-2.0 --at 2031-12-31 --exceptions exceptions.toml --report out.md
pqct judge other-tool-cbom.json --policy us-federal-hva --at 2030-06-30 --json verdicts.json
cd / && pqct scan etc/nginx etc/ssh --policy us-nist-ir8547 --at 2031-01-01 --plan /tmp/plan.md --patch /tmp/pqc.patch
```

---

## 11. Python Bindings

### Installation

```bash
# From PyPI: a prebuilt abi3 wheel, no Rust toolchain needed (Python 3.9 or later)
pip install rust_pqc_transformer
```

Prebuilt wheels cover Linux x86_64 and aarch64 (manylinux), Windows x64, and macOS x86_64 and arm64. On other platforms pip builds from the source distribution, which needs a Rust toolchain.

The wheel contains the Python module only. The `pqct` command line tool is not in it; build that with `cargo build --release --features cli`.

### API

```python
import json
import rust_pqc_transformer as pqct

# Scan and judge. output is "json" (the default), "cbom", "report", "plan", "plan-report" or "patch"
result = json.loads(pqct.scan_paths(["estate"], "us-nist-ir8547", "2031-01-01",
                                    collected_at="2026-12-08T00:00:00Z"))
cbom = pqct.scan_paths(["estate"], "eu-roadmap", "2031-01-01",
                       system_class="high-risk", output="cbom")

# Remediation plan: items as JSON, the plan as Markdown, or the unified diff
plan = json.loads(pqct.scan_paths(["estate"], "us-nist-ir8547", "2031-01-01", output="plan"))
print(len(plan["items"]), plan["patch"][:40])
patch = pqct.scan_paths(["estate"], "us-nist-ir8547", "2031-01-01", output="patch")

# Judge a CBOM, from this tool or from another one
again = json.loads(pqct.judge_cbom(cbom, "uk-ncsc", "2032-01-01"))

# Registry and bundles
entry = json.loads(pqct.registry_lookup("2.16.840.1.101.3.4.3.18"))   # by name, alias or OID
print(entry["id"])                                                     # ML-DSA-65
print(pqct.builtin_policies(), pqct.__version__)

try:
    pqct.scan_paths(["estate"], "no-such-policy", "2031-01-01")
except ValueError as e:
    print(e)    # unknown built-in policy bundle `no-such-policy` (run `pqct policy list`)
```

| Function | Returns |
| --- | --- |
| `scan_paths(paths, policy, at, system_class=None, exceptions_toml=None, collected_at=None, output="json")` | A string: JSON, CBOM, Markdown report, plan JSON, plan Markdown or patch |
| `judge_cbom(cbom_json, policy, at, system_class=None, exceptions_toml=None, output="json")` | The same choices. Its plan has `manual` items only, because a CBOM carries no file digests |
| `registry_lookup(name)` | The registry entry as JSON, or `None` |
| `builtin_policies()` | A list of the built-in bundle ids |
| `__version__` | The library version |

- `exceptions_toml` is the text of an exceptions file, not a path.
- `output="plan"` returns `{"items": [...], "patch": "..."}`. The item fields are listed under the remediation plan output above. No output value writes to disk; the plan reads the scanned files again to check their digests.
- Invalid input raises `ValueError`.
- The scan releases the GIL.
- The wheel includes type stubs (`rust_pqc_transformer.pyi`) and `py.typed`.

### Building from source

```bash
pip install maturin
maturin develop --release      # build and install into the current virtual environment
maturin build --release        # target/wheels/rust_pqc_transformer-0.2.0-cp39-abi3-<platform>.whl
```

---

## 12. Rust API

| Item | Purpose |
| --- | --- |
| `scan::scan(paths, &ScanOptions) -> Result<ScanResult>` | Reads files and directories. `ScanOptions { collected_at, max_file_bytes }`, with an 8 MiB default size limit. `ScanResult { collected_at, roots, observations }` |
| `bundles::load(id_or_path) -> Result<Bundle>` | Loads a built-in bundle by id, or a bundle file by path. `bundles::BUILTIN` lists the built-in ids and their texts |
| `Bundle::parse(name, text)`, `bundle.class(Option<&str>)`, `bundle.reference()` | Parses and validates a bundle; resolves a system class (the default when `None`); returns the id, version and digest |
| `policy::parse_exceptions(text) -> Result<Vec<Exception>>` | Parses an exceptions file |
| `policy::evaluate(&[Observation], &Bundle, &EvalContext) -> Vec<Verdict>` | Judges observations. `EvalContext { at: Date, system_class, exceptions }` |
| `exit_code(&[Verdict]) -> i32` and `exit::{ALLOWED, DEPRECATED, DISALLOWED, UNKNOWN, USAGE}` | The exit code shared by the CLI and Python |
| `cbom::export(collected_at, &obs, &verdicts, &bundle, &ctx) -> serde_json::Value` | Builds the CycloneDX 1.7 document |
| `cbom::import(text) -> Result<Vec<Observation>>` | Reads any CycloneDX CBOM into observations of kind `imported` |
| `report::markdown(collected_at, &obs, &verdicts, &bundle, &ctx) -> String` | Builds the report |
| `plan::build(&obs, &verdicts, &bundle, &ctx, read) -> Plan` | Builds the remediation plan. `read: &dyn Fn(&str) -> Option<Vec<u8>>` returns the current bytes of a scanned path; pass `&\|p\| std::fs::read(p).ok()`. It is the only way the plan sees files, so tests and services can supply their own |
| `plan::markdown(&plan, &bundle, &ctx) -> String`, `plan::unified_diff(path, text, &edits)` | The plan for people; the diff writer used for `Plan::patch` |
| `Plan { items, patch }`, `Plan::count(PlanAction)`, `PlanItem`, `PlanAction::{Edit, Review, Manual}` | Plan types. All implement `serde::Serialize` |
| `registry::entries()`, `by_id`, `by_name`, `by_oid`, `by_tls_group`, `resolve_sigalg` | Registry lookups |
| `Date::parse("YYYY-MM-DD")` | Parses an evaluation date |
| `Observation`, `Subject`, `ObservationKind`, `Usage`, `Action`, `Verdict`, `VerdictResult` | Data types. All implement `serde::Serialize` |

All errors are one `Error` enum (`thiserror`). Its variants cover an invalid date or timestamp, an unreadable file, an invalid bundle, an unknown built-in bundle, an undefined system class, an invalid exceptions file, and invalid CBOM input.

---

## 13. Embedding into a Pipeline

### As a CI gate

```bash
pqct scan ./deploy ./config --policy us-nist-ir8547 --at 2030-12-31 \
  --json verdicts.json --report pqc-report.md
code=$?
case $code in
  0)  echo "no quantum-vulnerable public-key use past its date" ;;
  10) echo "deprecated uses found; see pqc-report.md" ;;    # warn, do not fail
  *)  echo "disallowed, unreadable or unresolved (exit $code)"; exit 1 ;;
esac
```

Set `--at` to the date that matters for the change under review, for example the planned end of life of the system. Today is usually the wrong date.

### Together with other CBOM tools

Tools that generate CBOMs from source code or container images do not judge them. Their output can be judged directly:

```bash
cbomkit-theia dir /srv/app > theia.json
pqct judge theia.json --policy uk-ncsc --at 2031-01-01 --report report.md
```

It also works the other way round. CBOMkit-theia accepts a pqct CBOM with `--bom` and keeps its `pqct:` properties.

### From Python services

`scan_paths` and `judge_cbom` take and return strings and release the GIL, so they can run in a worker thread. When you store the result, pass `collected_at` so that a re-run over the same input produces the same document.

---

## 14. Guarantees, Limits and Security

**Guarantees.** A test covers each one.

1. Missing evidence never becomes `allowed`. It is `unknown`.
2. A source that could not be read is never reported as a source with no findings.
3. The policy engine never reads the system clock.
4. Private keys, key stores, and the private-key blocks of combined PEM files are never decoded. No secret material appears in any output.
5. The same input, bundle, evaluation date and collection time give byte-identical output.
6. Malformed and random input does not crash the scanner. A seeded robustness test checks this, with 300 rounds in CI.
7. The remediation plan never writes. The digests of every scanned file are the same before and after planning.
8. An edit is proposed only for a file whose digest still equals the one recorded at scan time, and never for an observation without a recorded digest.
9. An edit changes only the planned line and keeps every existing entry of the list. Applying the patch and comparing line by line shows no other change.
10. A proposed replacement is one the same bundle judges `allowed` at the same date. When none is, no replacement is proposed.

**Limits.**

- The scanner reports evidence that something is configured or present. That evidence does not prove how a running system behaves.
- The plan cannot see which TLS library or OpenSSH version a server runs. An nginx or HAProxy built against OpenSSL older than 3.5 rejects an unknown group name and does not start. Run the commands under "Before applying" first, and the ones under "After applying" to confirm the handshake.
- The plan edits key exchange only. It proposes no certificate, signature or cipher-suite change, and it does not remove classical fallbacks.
- Bundles are not signed, and an older bundle can be loaded in place of a newer one. Check the digest in each report.
- The Korean KpqC algorithms are recognised by name only, and the Korean bundle is provisional.
- Stage 1 has been tested on a synthetic estate with an answer key. It has not been tested on a large real estate, and it has had no third-party review.
- This release does not re-encrypt stored data or protect network links.

**Security.** See `SECURITY.md` for the security policy. The repository contains no private keys. The test estate creates its key files at test time from random bytes. A test fails if a private-key header or a key file extension appears anywhere in the source tree.

---

## 15. Validation

### Tests

| Suite | Content |
| --- | --- |
| Unit tests (35) | Registry identifiers, bundle parsing and date boundaries, TLS and SSH list parsing, CBOM enrichment, coverage of the schema enumerations, import of foreign CBOMs, locating plan directives, list separators in edits, diff hunks with CRLF and a missing final newline |
| `tests/estate.rs` (13) | Scans `tests/fixtures/estate` and compares the result with the answer key `tests/fixtures/answer.toml` (see the list below) |
| `tests/plan.rs` (9) | The remediation plan over a copy of the estate (see the list below) |
| `tests/cli.rs` (3) | Exit codes, usage errors, registry lookup by code point |
| `tests/robustness.rs` (3) | Damaged and random files derived from the fixtures, pathological shapes, oversized files |

The estate test checks:

- planted items, decoys and commented-out lines
- unreadable files and a missing root
- one certificate at two locations
- that key contents never appear in any output
- determinism
- the 2030-12-31 to 2031-01-01 date boundary
- CBOM schema validation and the round trip through `judge`
- every built-in bundle
- CNSA 2.0 hybrid handling
- that no private key is committed to the repository

The plan test checks:

- under `us-nist-ir8547`, `X25519MLKEM768` put first on exactly three lines (Apache, HAProxy, `java.security`), and the three lines that already lead with a hybrid reviewed, not edited
- that the patch applies to the scanned files through an independent applier and changes only the planned lines
- that the files are unchanged after planning
- that `us-cnsa-2.0` at 2027-06-01 gets `MLKEM1024` for TLS and no replacement for SSH and Java
- that a file changed after the scan is not edited, and that a judged CBOM gets no edits
- a TLS 1.2-only nginx server with CRLF line endings: TLS 1.3 permitted, the hybrid added, CRLF kept
- an SSH list without a hybrid, and a `KexAlgorithms +...` line
- determinism, and an empty patch when nothing needs to change

### Gate experiment (2026-12-08)

The first stage was worth building only if no existing open tool could already answer "what must change, by when, under which rule" offline. To test this, CBOMkit-theia 1.2 was run over the test estate:

- image `ghcr.io/cbomkit/cbomkit-theia:1.2`
- default plugins, `dir` mode
- networking disabled

Its output was compared with the answer key at the level of file and asset.

| Criterion | CBOMkit-theia 1.2 | pqct 0.1.0 |
| --- | --- | --- |
| Detection (66 answer-key items) | Precision 1.00, recall 0.30. Recall is 0.36 when the `openssl.cnf` settings it stores as properties are counted. No decoy reported | All items, no decoy. The answer key was written together with pqct, so this is a self-check |
| Coverage | Certificates (all of them), private keys, key stores, Kubernetes Secrets as files, `openssl.cnf` groups as text | The same, plus nginx, Apache, HAProxy, `java.security`, OpenSSH configuration and keys, certificates inside Secrets, cert-manager, and `openssl.cnf` signature algorithms |
| Unreadable file | A warning in the log; absent from the CBOM | `collect-failed`, exit code 30 |
| Verdicts with rule, date and usage | None | Every observation |
| Offline delivery | A 73.7 MB container image; needs a container runtime | One executable or one wheel |
| Elapsed time | 1.8 s with the image present | 0.75 s (debug build) |

Decision: build the first stage as specified. Certificate detection is at parity, so it is not where this library adds value. The value is the configuration coverage and the dated, cited verdicts.

Limits of the experiment: one tool, one version, and an estate weighted towards configuration files. CBOMkit-theia states that most configuration files are outside its scope.

### Offline rebuild

The offline rebuild was tested on 2026-12-08 in a `rust:1.96-slim` container with `--network none` and an empty Cargo home. The minimum Rust version was checked in `rust:1.88-slim`.

```bash
# On a connected machine, in a clean checkout
mkdir -p .cargo
cargo vendor --versioned-dirs vendor > .cargo/config.toml

# Carry over the source tree including vendor/ and .cargo/, Cargo.lock and the Rust toolchain installer

# On the air-gapped machine
cargo build --release --frozen --features cli
cargo test --release --frozen --features cli
```

---

## 16. Standards Status

Checked against the IETF datatracker, the IANA registries and vendor repositories on 2026-12-08.

| Subject | Status |
| --- | --- |
| ML-KEM, ML-DSA, SLH-DSA | FIPS 203, 204, 205 (2024-08-13) |
| FN-DSA, HQC | Selected. No draft FIPS published |
| NIST transition timeline | NIST IR 8547, final, 2026-10-27 |
| TLS 1.3 hybrid key exchange | RFC 10024 |
| TLS 1.3 pure ML-KEM, TLS 1.3 authentication with ML-DSA | Drafts in the RFC Editor queue |
| SSH hybrid key exchange | RFC 10042 |
| SSH composite ML-DSA-44 with Ed25519 | Internet-Draft; enabled in OpenSSH 10.6 |
| X.509 and CMS with ML-KEM and ML-DSA | RFC 9935, RFC 9936, RFC 9881, RFC 9882 |
| Composite ML-DSA for X.509 and CMS | RFC 10073, RFC 10082 |
| COSE and JOSE with ML-DSA | RFC 9964 |
| PKCS#11 PQC mechanisms | PKCS#11 3.2, OASIS Standard, 2026-06 |
| CBOM format | CycloneDX 1.7 (ECMA-424, second edition); the test schemas are pinned to release 1.7.2 |

Hybrid key exchange in TLS is a standard. TLS authentication with PQC signatures is not yet. "This link uses PQC" therefore has to be said separately for key establishment and for authentication, and the report does so.

Implementations the remediation plan relies on, checked against release notes and vendor documentation on 2026-12-10:

| Implementation | Fact the plan uses |
| --- | --- |
| OpenSSL 3.5 | Implements `X25519MLKEM768`, `SecP256r1MLKEM768`, `SecP384r1MLKEM1024` and `MLKEM1024`. The default group list prefers `X25519MLKEM768`, and the default key shares are `X25519MLKEM768` and `X25519`. An explicit list of classical groups turns the hybrid off without a warning, which is why the plan edits explicit lists |
| OpenSSL 3.5 before 3.5.6, 3.6 before 3.6.2 | CVE-2026-2673 (low severity): a TLS 1.3 server whose group list uses `DEFAULT` may choose an unexpected key agreement group. The fix is in 3.5.6 and 3.6.2; 3.4 and older are not affected. The plan flags `DEFAULT` lists as `manual` |
| nginx, HAProxy, Apache httpd | Use the groups of the OpenSSL they are built with, so the version that matters is the linked OpenSSL (3.5 or later). nginx refuses to start on an unknown group name. A list with only hybrids fails for clients that cannot use them, so the plan keeps classical fallbacks. nginx logs the negotiated group in `$ssl_curve` |
| OpenSSH 9.9 and 10.0 | 9.9 added `mlkem768x25519-sha256`; 10.0 made it the default key exchange. A client or server older than 9.9 does not know the name |
| JDK 27 (JEP 527) | SunJSSE implements `X25519MLKEM768` (first in the default list), `SecP256r1MLKEM768` and `SecP384r1MLKEM1024` for TLS 1.3, configured with `jdk.tls.namedGroups`. It does not implement pure ML-KEM in TLS |

---

## 17. Roadmap

| Stage | Content | Condition |
| --- | --- | --- |
| 1 (this release) | Registry, policy engine, six bundles, offline scanner, CBOM, report, remediation plan and patch for key exchange, CLI, Python | Done |
| 2 | Observe what live TLS and SSH endpoints actually negotiate (`negotiated` observations). This also confirms an applied plan item from outside | Results agree with at least two independent implementations |
| 3 | A gateway that adds hybrid key exchange to a link without changing the applications | Only if a trial shows an advantage over nginx or HAProxy rebuilt with OpenSSL 3.5 or later |
| 4 | Hand operations chosen by policy to validated modules (AWS-LC FIPS, the OpenSSL FIPS provider, PKCS#11 tokens) | When a consumer needs it |

Next in stage 1: signed bundles with a floor on the installed bundle version, and readers for Postfix `main.cf` and Tomcat `server.xml`.

---

## 18. Adding a Scanner

1. **Classify the file.** In `src/scan/mod.rs` (`classify`), add a `FileType` variant and the name or extension rule for it. Dispatch it to a new module under `src/scan/`.
2. **Emit observations.** Create them with `Observation::new(kind, collector, path, line, source_digest, subject, note)`.
   - Resolve every algorithm name through `registry` (`by_name`, `by_oid`, `by_tls_group`, `resolve_sigalg`).
   - If a name does not resolve, keep it as `seen` with `algorithm: None` so that it is judged `unknown`.
   - Never read the bodies of keys.
3. **Extend the registry** when the format introduces new names. Add an entry or an alias in `src/registry.rs`, with its standard and tier. If the format brings a new family, add it to `FAMILIES` and give every built-in bundle a rule for it.
4. **Add fixtures.**
   - Put sample files, including decoys and commented-out lines, under `tests/fixtures/estate/`.
   - Add the expected rows to `tests/fixtures/answer.toml`.
   - Add the file names to the seed list in `tests/robustness.rs`.
5. **Run** `cargo test --features cli`. The estate test fails on any missing or extra finding.

---

## 19. Build and Testing

```bash
cargo build --release --features cli
cargo test --features cli                                    # all suites
cargo clippy --features cli --all-targets -- -D warnings
cargo clippy --features python --lib -- -D warnings
PQCT_FUZZ_ROUNDS=300 PQCT_FUZZ_SEED=1 cargo test --features cli --test robustness
maturin build --release
```

- `PQCT_FUZZ_ROUNDS` and `PQCT_FUZZ_SEED` set the size and seed of the robustness test. On failure, the test prints the seed, the round count and the directory that holds the generated files.
- `tests/fixtures/make-estate.sh` regenerates the certificate fixtures. It needs OpenSSL 3.5 or later and OpenSSH `ssh-keygen`, and it writes public material only.
- `tests/estate.rs` and `tests/plan.rs` copy the fixture estate under `target/tmp`. On Windows, some endpoint protection products refuse an unsigned test binary that writes files ending in `.der`, `.key` or `.crt` (or a `.pem` file whose content is not PEM), and the copy fails with `PermissionDenied` (os error 5). The code is not at fault. Run the suites in a Linux container instead, for example `docker run --rm -v "$PWD:/src" -w /src -e CARGO_TARGET_DIR=/tmp/target rust:1-bookworm cargo test --locked --features cli`.

CI (`.github/workflows/ci.yml`) runs:

- the tests on Linux, Windows and macOS
- both clippy configurations
- a 300-round robustness run
- a build with Rust 1.88
- `cargo-deny` with `deny.toml`, which checks advisories, licences and sources

The release workflow (`.github/workflows/release.yml`) starts from a tag. It builds an sdist and wheels for Linux x86_64 and aarch64, Windows x64, and macOS x86_64 and arm64. It attaches build provenance attestations and publishes to PyPI through Trusted Publishing.

---

## 20. Directory Layout

```text
src/
  lib.rs            public API, exit codes
  bin/pqct.rs       command line tool (feature `cli`)
  registry.rs       algorithm registry
  policy.rs         bundle format, exceptions, policy engine
  bundles.rs        built-in bundles
  observation.rs    observation and subject types
  cbom.rs           CycloneDX 1.7 export and import
  report.rs         Markdown report
  plan.rs           remediation plan, unified diff
  date.rs, error.rs
  python.rs         Python module (feature `python`)
  scan/
    mod.rs          traversal, file classification
    cert.rs         X.509 certificates
    tls.rs          cipher, group and signature-algorithm list parsing
    config.rs       nginx, Apache, HAProxy, openssl.cnf, java.security, sshd_config
    ssh.rs          OpenSSH algorithm names and keys
    kube.rs         Kubernetes Secrets and cert-manager
bundles/            the six built-in bundles (TOML)
tests/
  estate.rs, plan.rs, cli.rs, robustness.rs
  fixtures/         test estate, answer key, generator script
  schema/           CycloneDX 1.7.2 JSON schemas
rust_pqc_transformer.pyi   Python type stubs
pyproject.toml, Cargo.toml, deny.toml
.github/workflows/  ci.yml, release.yml
```

---

## 21. Related Projects

| Project | What it does | Relation |
| --- | --- | --- |
| CBOMkit, CBOMkit-theia, sonar-cryptography | CBOM generation from source code, container images and directories | Their CBOMs are input to `pqct judge` |
| testssl.sh, sslyze | TLS endpoint scanning | Overlap with stage 2 |
| rustls | TLS in Rust, with `X25519MLKEM768` by default on the aws-lc-rs provider | Foundation for stages 2 and 3 |
| nginx, HAProxy with OpenSSL 3.5 or later | TLS termination with hybrid groups | The benchmark a gateway would have to beat |

Sibling libraries with the same shape (a Rust core with a Python binding): `rust_markdown_transformer`, `rust_ocr_transformer`.

---

## 22. References

Standards and guidance

- NIST IR 8547, Transition to Post-Quantum Cryptography Standards: https://nvlpubs.nist.gov/nistpubs/ir/2026/NIST.IR.8547.pdf
- FIPS 203, 204, 205: https://doi.org/10.6028/NIST.FIPS.203 , https://doi.org/10.6028/NIST.FIPS.204 , https://doi.org/10.6028/NIST.FIPS.205
- RFC 10024, hybrid key agreement for TLS 1.3: https://datatracker.ietf.org/doc/rfc10024/
- RFC 10042, hybrid key exchange for SSH: https://datatracker.ietf.org/doc/rfc10042/
- RFC 10073, composite ML-DSA for X.509: https://datatracker.ietf.org/doc/rfc10073/
- RFC 9964, ML-DSA for JOSE and COSE: https://datatracker.ietf.org/doc/rfc9964/
- SSH composite signatures (Internet-Draft): https://datatracker.ietf.org/doc/draft-ietf-sshm-composite-sigs/
- CycloneDX 1.7: https://cyclonedx.org/docs/1.7/json/ ; ECMA-424: https://ecma-international.org/publications-and-standards/standards/ecma-424/
- UK NCSC migration timelines: https://www.ncsc.gov.uk/guidance/pqc-migration-timelines
- TLS 1.3 with pure ML-KEM (Internet-Draft): https://datatracker.ietf.org/doc/draft-ietf-tls-mlkem/

Implementations behind the remediation plan

- OpenSSL 3.5 release notes: https://openssl-library.org/news/openssl-3.5-notes
- CVE-2026-2673, OpenSSL `DEFAULT` group list handling (advisory on oss-security): https://seclists.org/oss-sec/2026/q1/309
- OpenSSH 10.0 release notes: https://www.openssh.com/txt/release-10.0
- OpenSSH and post-quantum cryptography: https://www.openssh.com/pq.html
- nginx and post-quantum cryptography: https://blog.nginx.org/blog/pqc-nginx
- JEP 527, post-quantum hybrid key exchange for TLS 1.3 in the JDK: https://openjdk.org/jeps/527

Tools

- CBOMkit-theia: https://github.com/cbomkit/cbomkit-theia
- rustls: https://github.com/rustls/rustls

Research

- Cost of Delay for Post-Quantum Migration: Putting Classical and Harvest-Now-Decrypt-Later Risk on One Ordered List, https://arxiv.org/abs/2610.09029
- An Assessment Framework for Application-Level Cryptographic Agility, https://arxiv.org/abs/2606.13425
- Operationalising Post Quantum TLS: Automated Configuration Profiling and Hybrid PQC Deployment in Financial Infrastructure, https://arxiv.org/abs/2605.17955
- Network Impact of Post-Quantum Certificate Chain Sizes on Time to First Byte in TLS Deployments, https://arxiv.org/abs/2604.24869
- On the Security Implications of PQC in TLS: Handshake Exhaustion and IDS Degradation, https://arxiv.org/abs/2607.12504
- Transcript-Bound Combiners for Downgrade-Resilient Hybrid Post-Quantum Key Establishment, https://arxiv.org/abs/2609.21273

---

## 23. Changelog and License

Changes are recorded in `CHANGELOG.md`.

Licensed under the Apache License 2.0. See `LICENSE` and `NOTICE`. The CycloneDX schemas under `tests/schema/` are unmodified copies from CycloneDX release 1.7.2 (Apache License 2.0, OWASP Foundation). They are used only to validate test output.
