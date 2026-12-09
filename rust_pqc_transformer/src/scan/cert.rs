//! X.509 certificates in PEM or DER.

use base64::Engine;
use ::time::format_description::well_known::Rfc3339;
use x509_parser::prelude::*;
use x509_parser::public_key::PublicKey;

use super::{collector, failed};
use crate::observation::{sha256_hex, Action, Observation, ObservationKind, Subject, Usage};
use crate::registry;

const MODULE: &str = "certificate";

pub(super) fn scan(path: &str, ext: &str, bytes: &[u8], digest: &str, out: &mut Vec<Observation>) {
    scan_at(path, None, ext, bytes, digest, out);
}

/// Certificates embedded in another file (a Kubernetes Secret). Every observation is
/// reported at `line` of the outer file.
pub(super) fn scan_embedded(path: &str, line: u32, ext: &str, bytes: &[u8], digest: &str, out: &mut Vec<Observation>) {
    scan_at(path, Some(line), ext, bytes, digest, out);
}

fn scan_at(path: &str, fixed: Option<u32>, ext: &str, bytes: &[u8], digest: &str, out: &mut Vec<Observation>) {
    if find(bytes, b"-----BEGIN ").is_some() {
        scan_pem(path, fixed, ext, bytes, digest, out);
    } else {
        match certificate(bytes, path, fixed, digest, ext) {
            Ok(obs) => out.extend(obs),
            Err(e) => out.push(failed(path, fixed, MODULE, format!("not a DER X.509 certificate and no PEM block: {e}"))),
        }
    }
}

fn find(hay: &[u8], needle: &[u8]) -> Option<usize> {
    hay.windows(needle.len()).position(|w| w == needle)
}

fn scan_pem(path: &str, fixed: Option<u32>, ext: &str, bytes: &[u8], digest: &str, out: &mut Vec<Observation>) {
    let text = String::from_utf8_lossy(bytes);
    let mut lines = text.lines().enumerate();
    while let Some((i, line)) = lines.next() {
        let t = line.trim();
        let Some(label) = t.strip_prefix("-----BEGIN ").and_then(|r| r.strip_suffix("-----")) else {
            continue;
        };
        let label = label.to_string();
        let line_no = fixed.or(Some(i as u32 + 1));
        let end = format!("-----END {label}-----");
        let is_cert = matches!(label.as_str(), "CERTIFICATE" | "X509 CERTIFICATE" | "TRUSTED CERTIFICATE");
        let is_key = label.contains("PRIVATE KEY");
        let mut body = String::new();
        let mut closed = false;
        for (_, l) in lines.by_ref() {
            let l = l.trim();
            if l == end {
                closed = true;
                break;
            }
            // Body lines of non-certificate blocks are skipped without being kept.
            if is_cert && !l.contains(':') {
                body.push_str(l);
            }
        }
        if is_key {
            out.push(Observation::new(
                ObservationKind::FilePresent,
                &collector("keys"),
                path,
                line_no,
                Some(digest.to_string()),
                Subject::KeyMaterial { material: "private-key".into(), format: format!("PEM {label}") },
                Some("block present; content not decoded".into()),
            ));
            continue;
        }
        if !is_cert {
            continue;
        }
        if !closed {
            out.push(failed(path, line_no, MODULE, "PEM block has no END line".into()));
            continue;
        }
        let der = match base64::engine::general_purpose::STANDARD.decode(body.as_bytes()) {
            Ok(d) => d,
            Err(e) => {
                out.push(failed(path, line_no, MODULE, format!("PEM body is not valid base64: {e}")));
                continue;
            }
        };
        match certificate(&der, path, line_no, digest, ext) {
            Ok(obs) => out.extend(obs),
            Err(e) => out.push(failed(path, line_no, MODULE, format!("PEM block is not an X.509 certificate: {e}"))),
        }
    }
}

fn certificate(der: &[u8], path: &str, line: Option<u32>, digest: &str, ext: &str) -> Result<Vec<Observation>, String> {
    let (rest, c) = X509Certificate::from_der(der).map_err(|e| e.to_string())?;
    if !rest.is_empty() {
        return Err(format!("{} trailing bytes after the certificate", rest.len()));
    }
    let fingerprint = sha256_hex(der);
    let tbs_sha256 = sha256_hex(c.tbs_certificate.as_ref());

    // Subject public key.
    let spki = c.public_key();
    let pk_oid = spki.algorithm.algorithm.to_id_string();
    let mut pk_entry = registry::by_oid(&pk_oid).map(|(e, _)| e);
    let mut pk_param: Option<String> = None;
    match spki.parsed() {
        Ok(PublicKey::RSA(r)) => pk_param = Some(format!("{} bits", r.key_size())),
        Ok(PublicKey::EC(_)) => {
            let curve = spki
                .algorithm
                .parameters
                .as_ref()
                .and_then(|p| p.as_oid().ok())
                .map(|o| o.to_id_string());
            pk_param = Some(match curve.as_deref().and_then(registry::curve_name) {
                Some(n) => n.to_string(),
                None => curve.unwrap_or_else(|| "unnamed curve".into()),
            });
        }
        _ => {}
    }

    // Key usage decides whether the key signs, establishes keys, or both.
    let (signs, establishes) = match c.key_usage() {
        Ok(Some(ku)) => {
            let k = ku.value;
            (
                k.digital_signature() || k.non_repudiation() || k.key_cert_sign() || k.crl_sign(),
                k.key_encipherment() || k.key_agreement(),
            )
        }
        _ => (true, false),
    };

    // Issuer signature.
    let sig_oid = c.signature_algorithm.algorithm.to_id_string();
    let sig = registry::by_oid(&sig_oid);
    let sig_param = sig.and_then(|(_, h)| if h.is_empty() { None } else { Some(h.to_string()) });

    let fmt = |t: ASN1Time| t.to_datetime().format(&Rfc3339).unwrap_or_else(|_| t.to_string());
    let collector = collector(MODULE);
    let src = Some(digest.to_string());
    let mut obs = vec![Observation::new(
        ObservationKind::FilePresent,
        &collector,
        path,
        line,
        src.clone(),
        Subject::Certificate {
            fingerprint: fingerprint.clone(),
            tbs_sha256,
            subject: c.subject().to_string(),
            issuer: c.issuer().to_string(),
            serial: c.raw_serial_as_string(),
            not_before: fmt(c.validity().not_before),
            not_after: fmt(c.validity().not_after),
            public_key: pk_entry.map(|e| e.id.to_string()).unwrap_or_else(|| pk_oid.clone()),
            public_key_parameter: pk_param.clone(),
            signature: sig.map(|(e, _)| e.id.to_string()).unwrap_or_else(|| sig_oid.clone()),
            signature_parameter: sig_param.clone(),
            file_extension: ext.to_string(),
        },
        None,
    )];

    let mut key_use = |usage: Usage, action: Action, entry: Option<&'static registry::Entry>| {
        obs.push(Observation::new(
            ObservationKind::FilePresent,
            &collector,
            path,
            line,
            src.clone(),
            Subject::Algorithm {
                seen: pk_oid.clone(),
                algorithm: entry.map(|e| e.id.to_string()),
                parameter: pk_param.clone(),
                usage,
                action: Some(action),
                certificate: Some(fingerprint.clone()),
            },
            Some("certificate subject public key".into()),
        ));
    };
    if signs {
        key_use(Usage::Signature, Action::Sign, pk_entry);
    }
    if establishes {
        // The same key used for key establishment is ECDH or RSA key transport.
        if let Some(e) = pk_entry {
            pk_entry = match e.family {
                "ECDSA" => registry::by_id("ECDH"),
                "RSA" => registry::by_id("RSA-KEX"),
                _ => Some(e),
            };
        }
        key_use(Usage::KeyEstablishment, Action::Agree, pk_entry);
    }

    obs.push(Observation::new(
        ObservationKind::FilePresent,
        &collector,
        path,
        line,
        src,
        Subject::Algorithm {
            seen: sig_oid.clone(),
            algorithm: sig.map(|(e, _)| e.id.to_string()),
            parameter: sig_param,
            usage: Usage::Signature,
            action: Some(Action::Verify),
            certificate: Some(fingerprint),
        },
        Some("certificate signature (verified by relying parties)".into()),
    ));
    Ok(obs)
}
