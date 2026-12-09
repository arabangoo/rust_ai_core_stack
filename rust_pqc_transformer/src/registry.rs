//! Algorithm registry.
//!
//! One table that maps each algorithm and combination to its identifiers in every
//! namespace that names it, so that a scanner, a policy and a proxy can tell that they
//! are talking about the same thing. Every identifier here was checked against a primary
//! source on 2026-12-08 (FIPS 203/204/205, RFC 9802, RFC 10024, RFC 10073, RFC 9964,
//! the IANA TLS and COSE registries, and the OpenSSL 3.5 object table).

use serde::Serialize;

/// What the algorithm does.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum Kind {
    KeyAgreement,
    KeyTransport,
    Kem,
    HybridKem,
    Signature,
    CompositeSignature,
    StatefulSignature,
}

/// Maturity tier. Only `Stable` entries may appear in a stable interface.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum Tier {
    /// Published standard with public test vectors.
    Stable,
    /// Named but not final (no final standard, or no test vectors).
    Experimental,
    /// Quantum-vulnerable, or a pre-standard name that must not alias a standard.
    Legacy,
}

#[derive(Debug, Serialize)]
pub struct Entry {
    pub id: &'static str,
    pub family: &'static str,
    pub kind: Kind,
    pub tier: Tier,
    #[serde(skip_serializing_if = "<[_]>::is_empty")]
    pub aliases: &'static [&'static str],
    #[serde(skip_serializing_if = "Option::is_none")]
    pub oid: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tls_group: Option<u16>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tls_signature_scheme: Option<u16>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cose: Option<i32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pkcs11: Option<&'static str>,
    /// NIST security category 1-5. `Some(0)` means quantum-vulnerable.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub nist_category: Option<u8>,
    /// CycloneDX 1.7 `algorithmProperties.primitive`.
    pub primitive: &'static str,
    pub standard: &'static str,
}

/// Families that policy rules may name.
pub const FAMILIES: &[&str] = &[
    "RSA",
    "DSA",
    "ECDSA",
    "EdDSA",
    "ECDH",
    "FFDH",
    "ML-KEM",
    "ML-DSA",
    "SLH-DSA",
    "Hybrid-ML-KEM",
    "Composite-ML-DSA",
    "LMS",
    "XMSS",
    "FN-DSA",
    "HQC",
    "X-Wing",
    "KpqC",
    "Kyber-draft",
    "NTRU-Prime",
];

macro_rules! e {
    ($id:expr, $fam:expr, $kind:ident, $tier:ident, $prim:expr, $std:expr $(, $k:ident = $v:expr)* $(,)?) => {{
        #[allow(unused_mut)]
        let mut x = Entry {
            id: $id, family: $fam, kind: Kind::$kind, tier: Tier::$tier,
            aliases: &[], oid: None, tls_group: None, tls_signature_scheme: None,
            cose: None, pkcs11: None, nist_category: None, primitive: $prim, standard: $std,
        };
        $( e!(@set x, $k, $v); )*
        x
    }};
    (@set $x:ident, aliases, $v:expr) => { $x.aliases = $v; };
    (@set $x:ident, oid, $v:expr) => { $x.oid = Some($v); };
    (@set $x:ident, group, $v:expr) => { $x.tls_group = Some($v); };
    (@set $x:ident, sigscheme, $v:expr) => { $x.tls_signature_scheme = Some($v); };
    (@set $x:ident, cose, $v:expr) => { $x.cose = Some($v); };
    (@set $x:ident, pkcs11, $v:expr) => { $x.pkcs11 = Some($v); };
    (@set $x:ident, cat, $v:expr) => { $x.nist_category = Some($v); };
}

/// The full registry, built once.
pub fn entries() -> &'static [Entry] {
    use std::sync::OnceLock;
    static R: OnceLock<Vec<Entry>> = OnceLock::new();
    R.get_or_init(build)
}

fn build() -> Vec<Entry> {
    let mut v = vec![
        // ---- Classical, quantum-vulnerable -------------------------------------------
        e!("RSA", "RSA", Signature, Legacy, "signature", "RFC 8017",
           aliases = &["rsaEncryption", "RSASSA-PKCS1-v1_5"], oid = "1.2.840.113549.1.1.1", cat = 0),
        e!("RSASSA-PSS", "RSA", Signature, Legacy, "signature", "RFC 8017",
           aliases = &["RSA-PSS"], oid = "1.2.840.113549.1.1.10", cat = 0),
        e!("RSA-KEX", "RSA", KeyTransport, Legacy, "pke", "RFC 5246 (TLS 1.2 RSA key transport)",
           aliases = &["kRSA"], cat = 0),
        e!("DSA", "DSA", Signature, Legacy, "signature", "FIPS 186-4 (removed for signing in FIPS 186-5)",
           oid = "1.2.840.10040.4.1", cat = 0),
        e!("ECDSA", "ECDSA", Signature, Legacy, "signature", "FIPS 186-5",
           oid = "1.2.840.10045.2.1", cat = 0),
        e!("Ed25519", "EdDSA", Signature, Legacy, "signature", "RFC 8032",
           oid = "1.3.101.112", sigscheme = 0x0807, cat = 0),
        e!("Ed448", "EdDSA", Signature, Legacy, "signature", "RFC 8032",
           oid = "1.3.101.113", sigscheme = 0x0808, cat = 0),
        e!("ECDH", "ECDH", KeyAgreement, Legacy, "key-agree", "SP 800-56A",
           aliases = &["ECDHE", "EECDH", "kECDHE"], cat = 0),
        e!("ECDH-P256", "ECDH", KeyAgreement, Legacy, "key-agree", "SP 800-56A",
           aliases = &["secp256r1", "prime256v1", "P-256", "P256"], group = 0x0017, cat = 0),
        e!("ECDH-P384", "ECDH", KeyAgreement, Legacy, "key-agree", "SP 800-56A",
           aliases = &["secp384r1", "P-384", "P384"], group = 0x0018, cat = 0),
        e!("ECDH-P521", "ECDH", KeyAgreement, Legacy, "key-agree", "SP 800-56A",
           aliases = &["secp521r1", "P-521", "P521"], group = 0x0019, cat = 0),
        e!("ECDH-secp256k1", "ECDH", KeyAgreement, Legacy, "key-agree", "SEC 2",
           aliases = &["secp256k1"], group = 0x0016, cat = 0),
        e!("X25519", "ECDH", KeyAgreement, Legacy, "key-agree", "RFC 7748",
           oid = "1.3.101.110", group = 0x001D, cat = 0),
        e!("X448", "ECDH", KeyAgreement, Legacy, "key-agree", "RFC 7748",
           oid = "1.3.101.111", group = 0x001E, cat = 0),
        e!("FFDH", "FFDH", KeyAgreement, Legacy, "key-agree", "SP 800-56A",
           aliases = &["DHE", "EDH", "kDHE"], cat = 0),
        e!("FFDHE2048", "FFDH", KeyAgreement, Legacy, "key-agree", "RFC 7919", group = 0x0100, cat = 0),
        e!("FFDHE3072", "FFDH", KeyAgreement, Legacy, "key-agree", "RFC 7919", group = 0x0101, cat = 0),
        e!("FFDHE4096", "FFDH", KeyAgreement, Legacy, "key-agree", "RFC 7919", group = 0x0102, cat = 0),
        e!("FFDHE6144", "FFDH", KeyAgreement, Legacy, "key-agree", "RFC 7919", group = 0x0103, cat = 0),
        e!("FFDHE8192", "FFDH", KeyAgreement, Legacy, "key-agree", "RFC 7919", group = 0x0104, cat = 0),
        // ---- ML-KEM (FIPS 203) --------------------------------------------------------
        e!("ML-KEM-512", "ML-KEM", Kem, Stable, "kem", "FIPS 203",
           aliases = &["MLKEM512"], oid = "2.16.840.1.101.3.4.4.1", group = 0x0200, pkcs11 = "CKM_ML_KEM", cat = 1),
        e!("ML-KEM-768", "ML-KEM", Kem, Stable, "kem", "FIPS 203",
           aliases = &["MLKEM768"], oid = "2.16.840.1.101.3.4.4.2", group = 0x0201, pkcs11 = "CKM_ML_KEM", cat = 3),
        e!("ML-KEM-1024", "ML-KEM", Kem, Stable, "kem", "FIPS 203",
           aliases = &["MLKEM1024"], oid = "2.16.840.1.101.3.4.4.3", group = 0x0202, pkcs11 = "CKM_ML_KEM", cat = 5),
        // ---- TLS 1.3 hybrid groups (RFC 10024) ---------------------------------------
        e!("X25519MLKEM768", "Hybrid-ML-KEM", HybridKem, Stable, "kem", "RFC 10024", group = 0x11EC, cat = 3),
        e!("SecP256r1MLKEM768", "Hybrid-ML-KEM", HybridKem, Stable, "kem", "RFC 10024", group = 0x11EB, cat = 3),
        e!("SecP384r1MLKEM1024", "Hybrid-ML-KEM", HybridKem, Stable, "kem", "RFC 10024", group = 0x11ED, cat = 5),
        // ---- SSH hybrid key exchange (RFC 10042) -------------------------------------
        e!("mlkem768x25519-sha256", "Hybrid-ML-KEM", HybridKem, Stable, "kem", "RFC 10042", cat = 3),
        e!("mlkem768nistp256-sha256", "Hybrid-ML-KEM", HybridKem, Stable, "kem", "RFC 10042", cat = 3),
        e!("mlkem1024nistp384-sha384", "Hybrid-ML-KEM", HybridKem, Stable, "kem", "RFC 10042", cat = 5),
        // ---- SSH composite host and user keys (draft-ietf-sshm-composite-sigs) ----------
        // OpenSSH 10.4 shipped it as an experimental @openssh.com name; 10.6 enables it.
        e!("ssh-mldsa44-ed25519", "Composite-ML-DSA", CompositeSignature, Experimental, "signature",
           "draft-ietf-sshm-composite-sigs (OpenSSH 10.6)",
           aliases = &["ssh-mldsa44-ed25519@openssh.com"], cat = 2),
        e!("sntrup761x25519-sha512", "NTRU-Prime", HybridKem, Experimental, "kem",
           "OpenSSH (Streamlined NTRU Prime; not a NIST algorithm)", aliases = &["sntrup761x25519-sha512@openssh.com"]),
        // ---- ML-DSA (FIPS 204) --------------------------------------------------------
        e!("ML-DSA-44", "ML-DSA", Signature, Stable, "signature", "FIPS 204",
           aliases = &["MLDSA44", "id-ml-dsa-44"], oid = "2.16.840.1.101.3.4.3.17",
           sigscheme = 0x0904, cose = -48, pkcs11 = "CKM_ML_DSA", cat = 2),
        e!("ML-DSA-65", "ML-DSA", Signature, Stable, "signature", "FIPS 204",
           aliases = &["MLDSA65", "id-ml-dsa-65"], oid = "2.16.840.1.101.3.4.3.18",
           sigscheme = 0x0905, cose = -49, pkcs11 = "CKM_ML_DSA", cat = 3),
        e!("ML-DSA-87", "ML-DSA", Signature, Stable, "signature", "FIPS 204",
           aliases = &["MLDSA87", "id-ml-dsa-87"], oid = "2.16.840.1.101.3.4.3.19",
           sigscheme = 0x0906, cose = -50, pkcs11 = "CKM_ML_DSA", cat = 5),
        // ---- Stateful hash-based signatures (SP 800-208, RFC 9802) -------------------
        e!("HSS-LMS", "LMS", StatefulSignature, Stable, "signature", "SP 800-208, RFC 9708",
           aliases = &["LMS", "HSS"], oid = "1.2.840.113549.1.9.16.3.17"),
        e!("XMSS", "XMSS", StatefulSignature, Stable, "signature", "SP 800-208, RFC 9802",
           oid = "1.3.6.1.5.5.7.6.34"),
        e!("XMSSMT", "XMSS", StatefulSignature, Stable, "signature", "SP 800-208, RFC 9802",
           aliases = &["XMSS^MT"], oid = "1.3.6.1.5.5.7.6.35"),
        // ---- Experimental: no final standard or no test vectors ----------------------
        e!("FN-DSA-512", "FN-DSA", Signature, Experimental, "signature", "FIPS 206 (not yet published)",
           aliases = &["Falcon-512"], cat = 1),
        e!("FN-DSA-1024", "FN-DSA", Signature, Experimental, "signature", "FIPS 206 (not yet published)",
           aliases = &["Falcon-1024"], cat = 5),
        e!("HQC-128", "HQC", Kem, Experimental, "kem", "selected 2025-03-11, FIPS not yet published", cat = 1),
        e!("HQC-192", "HQC", Kem, Experimental, "kem", "selected 2025-03-11, FIPS not yet published", cat = 3),
        e!("HQC-256", "HQC", Kem, Experimental, "kem", "selected 2025-03-11, FIPS not yet published", cat = 5),
        e!("X-Wing", "X-Wing", HybridKem, Experimental, "kem", "draft-connolly-cfrg-xwing-kem", cat = 3),
        e!("HAETAE", "KpqC", Signature, Experimental, "signature", "KpqC final selection 2025-01"),
        e!("AIMer", "KpqC", Signature, Experimental, "signature", "KpqC final selection 2025-01"),
        e!("SMAUG-T", "KpqC", Kem, Experimental, "kem", "KpqC final selection 2025-01"),
        e!("NTRU+", "KpqC", Kem, Experimental, "kem", "KpqC final selection 2025-01", aliases = &["NTRUplus"]),
        // ---- Pre-standard names: never aliases of the standards ----------------------
        e!("X25519Kyber768Draft00", "Kyber-draft", HybridKem, Legacy, "kem",
           "obsolete code point (IANA TLS registry)", group = 0x6399),
    ];

    for (name, oid, cat) in SLH_DSA {
        v.push(Entry {
            id: name,
            family: "SLH-DSA",
            kind: Kind::Signature,
            tier: Tier::Stable,
            aliases: &[],
            oid: Some(oid),
            tls_group: None,
            tls_signature_scheme: None,
            cose: None,
            pkcs11: Some("CKM_SLH_DSA"),
            nist_category: Some(*cat),
            primitive: "signature",
            standard: "FIPS 205",
        });
    }
    for (name, oid, cat) in COMPOSITE_ML_DSA {
        v.push(Entry {
            id: name,
            family: "Composite-ML-DSA",
            kind: Kind::CompositeSignature,
            tier: Tier::Stable,
            aliases: &[],
            oid: Some(oid),
            tls_group: None,
            tls_signature_scheme: None,
            cose: None,
            pkcs11: None,
            nist_category: Some(*cat),
            primitive: "signature",
            standard: "RFC 10073",
        });
    }
    v
}

const SLH_DSA: &[(&str, &str, u8)] = &[
    ("SLH-DSA-SHA2-128s", "2.16.840.1.101.3.4.3.20", 1),
    ("SLH-DSA-SHA2-128f", "2.16.840.1.101.3.4.3.21", 1),
    ("SLH-DSA-SHA2-192s", "2.16.840.1.101.3.4.3.22", 3),
    ("SLH-DSA-SHA2-192f", "2.16.840.1.101.3.4.3.23", 3),
    ("SLH-DSA-SHA2-256s", "2.16.840.1.101.3.4.3.24", 5),
    ("SLH-DSA-SHA2-256f", "2.16.840.1.101.3.4.3.25", 5),
    ("SLH-DSA-SHAKE-128s", "2.16.840.1.101.3.4.3.26", 1),
    ("SLH-DSA-SHAKE-128f", "2.16.840.1.101.3.4.3.27", 1),
    ("SLH-DSA-SHAKE-192s", "2.16.840.1.101.3.4.3.28", 3),
    ("SLH-DSA-SHAKE-192f", "2.16.840.1.101.3.4.3.29", 3),
    ("SLH-DSA-SHAKE-256s", "2.16.840.1.101.3.4.3.30", 5),
    ("SLH-DSA-SHAKE-256f", "2.16.840.1.101.3.4.3.31", 5),
];

const COMPOSITE_ML_DSA: &[(&str, &str, u8)] = &[
    ("MLDSA44-RSA2048-PSS-SHA256", "1.3.6.1.5.5.7.6.37", 2),
    ("MLDSA44-RSA2048-PKCS15-SHA256", "1.3.6.1.5.5.7.6.38", 2),
    ("MLDSA44-Ed25519-SHA512", "1.3.6.1.5.5.7.6.39", 2),
    ("MLDSA44-ECDSA-P256-SHA256", "1.3.6.1.5.5.7.6.40", 2),
    ("MLDSA65-RSA3072-PSS-SHA512", "1.3.6.1.5.5.7.6.41", 3),
    ("MLDSA65-RSA3072-PKCS15-SHA512", "1.3.6.1.5.5.7.6.42", 3),
    ("MLDSA65-RSA4096-PSS-SHA512", "1.3.6.1.5.5.7.6.43", 3),
    ("MLDSA65-RSA4096-PKCS15-SHA512", "1.3.6.1.5.5.7.6.44", 3),
    ("MLDSA65-ECDSA-P256-SHA512", "1.3.6.1.5.5.7.6.45", 3),
    ("MLDSA65-ECDSA-P384-SHA512", "1.3.6.1.5.5.7.6.46", 3),
    ("MLDSA65-ECDSA-brainpoolP256r1-SHA512", "1.3.6.1.5.5.7.6.47", 3),
    ("MLDSA65-Ed25519-SHA512", "1.3.6.1.5.5.7.6.48", 3),
    ("MLDSA87-ECDSA-P384-SHA512", "1.3.6.1.5.5.7.6.49", 5),
    ("MLDSA87-ECDSA-brainpoolP384r1-SHA512", "1.3.6.1.5.5.7.6.50", 5),
    ("MLDSA87-Ed448-SHAKE256", "1.3.6.1.5.5.7.6.51", 5),
    ("MLDSA87-RSA3072-PSS-SHA512", "1.3.6.1.5.5.7.6.52", 5),
    ("MLDSA87-RSA4096-PSS-SHA512", "1.3.6.1.5.5.7.6.53", 5),
    ("MLDSA87-ECDSA-P521-SHA512", "1.3.6.1.5.5.7.6.54", 5),
];

/// Signature-algorithm OIDs that name a hash combination. They resolve to the
/// public-key algorithm entry, with the hash kept as a parameter.
const SIGNATURE_OIDS: &[(&str, &str, &str)] = &[
    ("1.2.840.113549.1.1.4", "RSA", "MD5"),
    ("1.2.840.113549.1.1.5", "RSA", "SHA-1"),
    ("1.2.840.113549.1.1.11", "RSA", "SHA-256"),
    ("1.2.840.113549.1.1.12", "RSA", "SHA-384"),
    ("1.2.840.113549.1.1.13", "RSA", "SHA-512"),
    ("1.2.840.113549.1.1.14", "RSA", "SHA-224"),
    ("1.2.840.113549.1.1.10", "RSASSA-PSS", ""),
    ("1.2.840.10045.4.1", "ECDSA", "SHA-1"),
    ("1.2.840.10045.4.3.1", "ECDSA", "SHA-224"),
    ("1.2.840.10045.4.3.2", "ECDSA", "SHA-256"),
    ("1.2.840.10045.4.3.3", "ECDSA", "SHA-384"),
    ("1.2.840.10045.4.3.4", "ECDSA", "SHA-512"),
    ("1.2.840.10040.4.3", "DSA", "SHA-1"),
    ("2.16.840.1.101.3.4.3.1", "DSA", "SHA-224"),
    ("2.16.840.1.101.3.4.3.2", "DSA", "SHA-256"),
];

/// Named elliptic curves that appear as `id-ecPublicKey` parameters.
pub const CURVE_OIDS: &[(&str, &str)] = &[
    ("1.2.840.10045.3.1.7", "P-256"),
    ("1.3.132.0.34", "P-384"),
    ("1.3.132.0.35", "P-521"),
    ("1.3.132.0.10", "secp256k1"),
    ("1.3.36.3.3.2.8.1.1.7", "brainpoolP256r1"),
    ("1.3.36.3.3.2.8.1.1.11", "brainpoolP384r1"),
    ("1.3.36.3.3.2.8.1.1.13", "brainpoolP512r1"),
];

fn norm(s: &str) -> String {
    s.chars()
        .filter(|c| !matches!(c, '-' | '_' | ' ' | '.'))
        .flat_map(|c| c.to_lowercase())
        .collect()
}

/// Exact lookup by registry id.
pub fn by_id(id: &str) -> Option<&'static Entry> {
    entries().iter().find(|e| e.id == id)
}

/// Lookup by id or alias, ignoring case and separators.
pub fn by_name(name: &str) -> Option<&'static Entry> {
    let n = norm(name);
    if n.is_empty() {
        return None;
    }
    entries()
        .iter()
        .find(|e| norm(e.id) == n || e.aliases.iter().any(|a| norm(a) == n))
}

/// Lookup by object identifier. Hash-combination signature OIDs return the base
/// algorithm and the hash name.
pub fn by_oid(oid: &str) -> Option<(&'static Entry, &'static str)> {
    if let Some(e) = entries().iter().find(|e| e.oid == Some(oid)) {
        return Some((e, ""));
    }
    SIGNATURE_OIDS
        .iter()
        .find(|(o, _, _)| *o == oid)
        .and_then(|(_, id, hash)| by_id(id).map(|e| (e, *hash)))
}

pub fn by_tls_group(code: u16) -> Option<&'static Entry> {
    entries().iter().find(|e| e.tls_group == Some(code))
}

pub fn curve_name(oid: &str) -> Option<&'static str> {
    CURVE_OIDS.iter().find(|(o, _)| *o == oid).map(|(_, n)| *n)
}

/// Resolves a TLS signature algorithm name as written in OpenSSL configuration
/// (`ECDSA+SHA256`, `rsa_pss_rsae_sha256`, `ed25519`, `mldsa65`).
pub fn resolve_sigalg(name: &str) -> Option<&'static Entry> {
    if let Some(e) = by_name(name) {
        return Some(e);
    }
    let n = name.to_ascii_lowercase();
    let head = n.split(['+', '_']).next().unwrap_or("");
    if n.starts_with("rsa-pss") || n.starts_with("rsa_pss") || n.starts_with("rsapss") {
        return by_id("RSASSA-PSS");
    }
    match head {
        "ecdsa" => by_id("ECDSA"),
        "rsa" => by_id("RSA"),
        "dsa" => by_id("DSA"),
        "ed25519" => by_id("Ed25519"),
        "ed448" => by_id("Ed448"),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn identifiers_are_unique() {
        let mut ids = HashSet::new();
        let mut oids = HashSet::new();
        let mut groups = HashSet::new();
        for e in entries() {
            assert!(ids.insert(e.id), "duplicate id {}", e.id);
            if let Some(o) = e.oid {
                assert!(oids.insert(o), "duplicate oid {o}");
            }
            if let Some(g) = e.tls_group {
                assert!(groups.insert(g), "duplicate group {g:#06x}");
            }
            assert!(FAMILIES.contains(&e.family), "unknown family {}", e.family);
        }
    }

    #[test]
    fn hybrid_group_code_points() {
        assert_eq!(by_tls_group(0x11EC).unwrap().id, "X25519MLKEM768");
        assert_eq!(by_tls_group(0x11EB).unwrap().id, "SecP256r1MLKEM768");
        assert_eq!(by_tls_group(0x11ED).unwrap().id, "SecP384r1MLKEM1024");
        assert_eq!(by_tls_group(0x6399).unwrap().tier, Tier::Legacy);
    }

    #[test]
    fn names_and_oids_resolve() {
        assert_eq!(by_name("prime256v1").unwrap().id, "ECDH-P256");
        assert_eq!(by_name("x25519mlkem768").unwrap().id, "X25519MLKEM768");
        assert_eq!(by_name("mldsa65").unwrap().id, "ML-DSA-65");
        assert_eq!(by_oid("2.16.840.1.101.3.4.3.18").unwrap().0.id, "ML-DSA-65");
        let (e, hash) = by_oid("1.2.840.113549.1.1.11").unwrap();
        assert_eq!((e.id, hash), ("RSA", "SHA-256"));
        assert_eq!(by_oid("1.3.6.1.5.5.7.6.48").unwrap().0.id, "MLDSA65-Ed25519-SHA512");
        assert_eq!(by_oid("2.16.840.1.101.3.4.3.31").unwrap().0.id, "SLH-DSA-SHAKE-256f");
    }

    #[test]
    fn kyber_draft_is_not_an_alias_of_ml_kem() {
        assert_eq!(by_name("X25519Kyber768Draft00").unwrap().family, "Kyber-draft");
        assert!(by_name("Kyber768").is_none());
    }

    #[test]
    fn sigalg_names() {
        assert_eq!(resolve_sigalg("ECDSA+SHA256").unwrap().id, "ECDSA");
        assert_eq!(resolve_sigalg("rsa_pss_rsae_sha256").unwrap().id, "RSASSA-PSS");
        assert_eq!(resolve_sigalg("RSA-PSS+SHA256").unwrap().id, "RSASSA-PSS");
        assert_eq!(resolve_sigalg("ed25519").unwrap().id, "Ed25519");
        assert_eq!(resolve_sigalg("mldsa65").unwrap().id, "ML-DSA-65");
        assert!(resolve_sigalg("gost2012").is_none());
    }
}
