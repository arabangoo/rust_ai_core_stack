//! Kubernetes and cert-manager manifests (`*.yaml`, `*.yml`).
//!
//! - TLS Secrets: `tls.crt` and `ca.crt` hold certificates (base64 under `data:`, or PEM
//!   text under `stringData:`). They are decoded and read like certificate files.
//!   `tls.key` is recorded as key material without being decoded.
//! - cert-manager `Certificate`: `spec.privateKey.algorithm` and `size` say which key
//!   the issuer will generate.
//!
//! This is a line-oriented reader for the common shapes, not a YAML parser. Anything it
//! does not recognise is ignored rather than guessed.

use base64::Engine;

use super::{cert, collector};
use crate::observation::{Action, Observation, ObservationKind, Subject, Usage};
use crate::registry;

fn indent(l: &str) -> usize {
    l.len() - l.trim_start().len()
}

fn key_value(l: &str) -> Option<(&str, &str)> {
    let t = l.trim();
    let t = t.strip_prefix("- ").unwrap_or(t);
    let (k, v) = t.split_once(':')?;
    Some((k.trim().trim_matches(['"', '\'']), v.trim().trim_matches(['"', '\''])))
}

pub(super) fn scan(path: &str, bytes: &[u8], digest: &str, out: &mut Vec<Observation>) {
    let text = String::from_utf8_lossy(bytes);
    let lines: Vec<&str> = text.lines().collect();
    let is_cert_manager = text.contains("cert-manager.io/") && text.contains("kind: Certificate");
    let mut i = 0;
    while i < lines.len() {
        let line = lines[i];
        let line_no = i as u32 + 1;
        let Some((k, v)) = key_value(line) else {
            i += 1;
            continue;
        };
        match k {
            "tls.crt" | "ca.crt" => {
                // Literal block (`|`, `|-`): gather the indented lines that follow.
                let pem = if v.starts_with('|') || v.starts_with('>') {
                    let base = indent(line);
                    let mut s = String::new();
                    let mut j = i + 1;
                    while j < lines.len() && (lines[j].trim().is_empty() || indent(lines[j]) > base) {
                        s.push_str(lines[j].trim());
                        s.push('\n');
                        j += 1;
                    }
                    i = j;
                    Some(s.into_bytes())
                } else if !v.is_empty() {
                    i += 1;
                    let compact: String = v.chars().filter(|c| !c.is_whitespace()).collect();
                    match base64::engine::general_purpose::STANDARD.decode(compact.as_bytes()) {
                        Ok(b) => Some(b),
                        Err(e) => {
                            out.push(super::failed(path, Some(line_no), "kubernetes", format!("`{k}` is not valid base64: {e}")));
                            None
                        }
                    }
                } else {
                    i += 1;
                    None
                };
                if let Some(pem) = pem {
                    if pem.windows(11).any(|w| w == b"-----BEGIN ") {
                        cert::scan_embedded(path, line_no, "pem", &pem, digest, out);
                    } else {
                        cert::scan_embedded(path, line_no, "der", &pem, digest, out);
                    }
                }
                continue;
            }
            "tls.key" => {
                out.push(Observation::new(
                    ObservationKind::FilePresent,
                    &collector("keys"),
                    path,
                    Some(line_no),
                    Some(digest.to_string()),
                    Subject::KeyMaterial { material: "private-key".into(), format: "Kubernetes Secret tls.key".into() },
                    Some("value present; not decoded".into()),
                ));
            }
            "privateKey" if is_cert_manager && v.is_empty() => {
                let base = indent(line);
                let (mut alg, mut size) = (None, None);
                let mut j = i + 1;
                while j < lines.len() && (lines[j].trim().is_empty() || indent(lines[j]) > base) {
                    if let Some((kk, vv)) = key_value(lines[j]) {
                        match kk {
                            "algorithm" => alg = Some(vv.to_string()),
                            "size" => size = Some(vv.to_string()),
                            _ => {}
                        }
                    }
                    j += 1;
                }
                // cert-manager defaults: RSA 2048 when unset; ECDSA defaults to 256.
                let alg_name = alg.clone().unwrap_or_else(|| "RSA".into());
                let (id, parameter) = match alg_name.as_str() {
                    "RSA" => ("RSA", Some(format!("{} bits", size.clone().unwrap_or_else(|| "2048".into())))),
                    "ECDSA" => (
                        "ECDSA",
                        Some(match size.as_deref().unwrap_or("256") {
                            "384" => "P-384".to_string(),
                            "521" => "P-521".to_string(),
                            _ => "P-256".to_string(),
                        }),
                    ),
                    "Ed25519" => ("Ed25519", None),
                    _ => ("", None),
                };
                out.push(Observation::new(
                    ObservationKind::ConfigAllowed,
                    &collector("cert-manager"),
                    path,
                    Some(line_no),
                    Some(digest.to_string()),
                    Subject::Algorithm {
                        seen: alg.unwrap_or_else(|| "(default RSA)".into()),
                        algorithm: registry::by_id(id).map(|e| e.id.to_string()),
                        parameter,
                        usage: Usage::Signature,
                        action: Some(Action::Generate),
                        certificate: None,
                    },
                    Some("cert-manager Certificate private key the issuer will generate".into()),
                ));
                i = j;
                continue;
            }
            _ => {}
        }
        i += 1;
    }
}
