use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// How a fact was established. The kinds are not interchangeable.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ObservationKind {
    /// The artefact exists on disk (a certificate, a key store).
    FilePresent,
    /// A configuration file permits it.
    ConfigAllowed,
    /// A specific connection actually used it. Reserved for stage 2.
    Negotiated,
    /// The collector could not read the source. Not the same as "nothing found".
    CollectFailed,
    /// Reported by another tool. How it was established is that tool's claim.
    Imported,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Usage {
    KeyEstablishment,
    Signature,
}

/// What the observed party does with the algorithm.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Action {
    Generate,
    Sign,
    Verify,
    Agree,
    Encapsulate,
    Decapsulate,
}

/// What was observed.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "kebab-case")]
pub enum Subject {
    /// One use of one algorithm. This is what the policy engine judges.
    Algorithm {
        /// The text as found in the source (an OID, a group name, a cipher suite).
        seen: String,
        /// Registry id, if the text resolved to a registry entry.
        #[serde(skip_serializing_if = "Option::is_none")]
        algorithm: Option<String>,
        /// Extra parameter (key size, curve, hash) when the source states it.
        #[serde(skip_serializing_if = "Option::is_none")]
        parameter: Option<String>,
        usage: Usage,
        #[serde(skip_serializing_if = "Option::is_none")]
        action: Option<Action>,
        /// Fingerprint of the certificate this use belongs to, if any.
        #[serde(skip_serializing_if = "Option::is_none")]
        certificate: Option<String>,
    },
    /// An X.509 certificate. Informational; its algorithms are separate observations.
    Certificate {
        /// SHA-256 of the DER encoding, as `openssl x509 -fingerprint -sha256`.
        fingerprint: String,
        /// SHA-256 of the to-be-signed part, the value CycloneDX 1.7 defines as fingerprint.
        tbs_sha256: String,
        subject: String,
        issuer: String,
        serial: String,
        not_before: String,
        not_after: String,
        public_key: String,
        /// Key size or curve of the subject public key, when the certificate states it.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        public_key_parameter: Option<String>,
        signature: String,
        /// Hash named by the signature algorithm, when it names one.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        signature_parameter: Option<String>,
        file_extension: String,
    },
    /// A protocol version permitted by configuration. Informational.
    Protocol { protocol: String, version: String },
    /// A private key or key store exists here. Its content is never read.
    KeyMaterial { material: String, format: String },
    /// Nothing usable could be read.
    Unreadable,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Observation {
    pub id: String,
    pub kind: ObservationKind,
    pub collector: String,
    pub path: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub line: Option<u32>,
    /// SHA-256 of the source file at the time it was read.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source_digest: Option<String>,
    pub subject: Subject,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}

impl Observation {
    /// Builds an observation with a deterministic id derived from its content.
    pub fn new(
        kind: ObservationKind,
        collector: &str,
        path: &str,
        line: Option<u32>,
        source_digest: Option<String>,
        subject: Subject,
        note: Option<String>,
    ) -> Self {
        let key = serde_json::to_string(&(&kind, path, line, &subject, &note))
            .expect("observation fields always serialise");
        let id = format!("obs-{}", &hex(&Sha256::digest(key.as_bytes()))[..16]);
        Observation {
            id,
            kind,
            collector: collector.to_string(),
            path: path.to_string(),
            line,
            source_digest,
            subject,
            note,
        }
    }

    /// True if the policy engine produces a verdict for this observation.
    pub fn is_judged(&self) -> bool {
        matches!(self.subject, Subject::Algorithm { .. }) || self.kind == ObservationKind::CollectFailed
    }

    pub fn location(&self) -> String {
        match self.line {
            Some(l) => format!("{}:{}", self.path, l),
            None => self.path.clone(),
        }
    }
}

pub fn hex(bytes: &[u8]) -> String {
    const H: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        s.push(H[(b >> 4) as usize] as char);
        s.push(H[(b & 0xf) as usize] as char);
    }
    s
}

pub fn sha256_hex(bytes: &[u8]) -> String {
    hex(&Sha256::digest(bytes))
}
