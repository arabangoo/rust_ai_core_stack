//! OpenSSH: algorithm lists in `sshd_config` and `ssh_config`, and public keys in
//! `*.pub`, `authorized_keys` and `known_hosts`. Private host keys are never opened.

use base64::Engine;

use super::collector;
use super::tls::Found;
use crate::observation::{Action, Observation, ObservationKind, Subject, Usage};
use crate::registry;

/// Key exchange method name to `(registry id, parameter)`.
fn kex(name: &str) -> Option<(&'static str, Option<&'static str>)> {
    Some(match name {
        "mlkem768x25519-sha256" => ("mlkem768x25519-sha256", None),
        "mlkem768nistp256-sha256" => ("mlkem768nistp256-sha256", None),
        "mlkem1024nistp384-sha384" => ("mlkem1024nistp384-sha384", None),
        "sntrup761x25519-sha512" | "sntrup761x25519-sha512@openssh.com" => ("sntrup761x25519-sha512", None),
        "curve25519-sha256" | "curve25519-sha256@libssh.org" => ("X25519", None),
        "curve448-sha512" => ("X448", None),
        "ecdh-sha2-nistp256" => ("ECDH-P256", None),
        "ecdh-sha2-nistp384" => ("ECDH-P384", None),
        "ecdh-sha2-nistp521" => ("ECDH-P521", None),
        "diffie-hellman-group1-sha1" => ("FFDH", Some("1024")),
        "diffie-hellman-group14-sha1" | "diffie-hellman-group14-sha256" => ("FFDH", Some("2048")),
        "diffie-hellman-group16-sha512" => ("FFDH", Some("4096")),
        "diffie-hellman-group18-sha512" => ("FFDH", Some("8192")),
        "diffie-hellman-group-exchange-sha1" | "diffie-hellman-group-exchange-sha256" => ("FFDH", None),
        _ => return None,
    })
}

/// Public key or signature algorithm name to `(registry id, parameter)`.
fn key_alg(name: &str) -> Option<(&'static str, Option<&'static str>)> {
    let base = name
        .strip_prefix("sk-")
        .unwrap_or(name)
        .trim_end_matches("@openssh.com")
        .trim_end_matches("-cert-v01");
    Some(match base {
        "ssh-ed25519" => ("Ed25519", None),
        "ssh-ed448" => ("Ed448", None),
        "ecdsa-sha2-nistp256" => ("ECDSA", Some("P-256")),
        "ecdsa-sha2-nistp384" => ("ECDSA", Some("P-384")),
        "ecdsa-sha2-nistp521" => ("ECDSA", Some("P-521")),
        "rsa-sha2-256" => ("RSA", Some("SHA-256")),
        "rsa-sha2-512" => ("RSA", Some("SHA-512")),
        "ssh-rsa" => ("RSA", None),
        "ssh-dss" => ("DSA", None),
        "ssh-mldsa44-ed25519" => ("ssh-mldsa44-ed25519", None),
        _ => return None,
    })
}

/// Markers that appear in algorithm lists but name no algorithm.
fn is_marker(t: &str) -> bool {
    t == "ext-info-c" || t == "ext-info-s" || t.starts_with("kex-strict-") || t.starts_with("kex-")
}

/// One SSH directive, if it names algorithms. `None` for every other directive.
pub(super) fn directive(name: &str, value: &str) -> Option<Vec<(Found, Option<&'static str>)>> {
    let lname = name.to_ascii_lowercase();
    let is_kex = lname == "kexalgorithms";
    let is_key = matches!(
        lname.as_str(),
        "hostkeyalgorithms"
            | "pubkeyacceptedalgorithms"
            | "pubkeyacceptedkeytypes"
            | "hostbasedacceptedalgorithms"
            | "hostbasedacceptedkeytypes"
            | "casignaturealgorithms"
            | "hostbasedalgorithms"
    );
    if !is_kex && !is_key {
        return None;
    }
    let mut out: Vec<(Found, Option<&'static str>)> = Vec::new();
    let v = value.trim();
    // `+list` appends to and `-list` removes from the built-in default; `^list` puts in front.
    let (prefix, list) = match v.chars().next() {
        Some(c @ ('+' | '-' | '^')) => (Some(c), &v[1..]),
        _ => (None, v),
    };
    if prefix == Some('-') {
        return Some(out); // removals permit nothing
    }
    for tok in list.split(',').map(str::trim).filter(|t| !t.is_empty()) {
        if is_marker(tok) {
            continue;
        }
        let (usage, action) = if is_kex { (Usage::KeyEstablishment, Action::Agree) } else { (Usage::Signature, Action::Verify) };
        let resolved = if is_kex { kex(tok) } else { key_alg(tok) };
        let note = if tok.contains(['*', '?']) {
            Some("pattern: the algorithms it matches depend on the OpenSSH build".to_string())
        } else if resolved.is_none() {
            Some("SSH algorithm name not recognised".to_string())
        } else {
            None
        };
        let algorithm = if tok.contains(['*', '?']) { None } else { resolved.and_then(|(id, _)| registry::by_id(id)).map(|e| e.id) };
        out.push((
            Found { seen: tok.to_string(), algorithm, usage, action, note },
            resolved.and_then(|(_, p)| p),
        ));
    }
    if prefix == Some('+') && !out.is_empty() {
        for (f, _) in &mut out {
            f.note.get_or_insert_with(|| "added to the OpenSSH default list".into());
        }
    }
    Some(out)
}

/// Bit length of the RSA modulus in an `ssh-rsa` public key blob.
fn rsa_bits(blob: &[u8]) -> Option<u32> {
    fn field(b: &[u8], at: usize) -> Option<(&[u8], usize)> {
        let len = u32::from_be_bytes(b.get(at..at + 4)?.try_into().ok()?) as usize;
        let start = at + 4;
        Some((b.get(start..start.checked_add(len)?)?, start + len))
    }
    let (name, next) = field(blob, 0)?;
    if name != b"ssh-rsa" {
        return None;
    }
    let (_e, next) = field(blob, next)?;
    let (n, _) = field(blob, next)?;
    let n = match n.iter().position(|&b| b != 0) {
        Some(i) => &n[i..],
        None => return Some(0),
    };
    Some((n.len() as u32 - 1) * 8 + (8 - n[0].leading_zeros()))
}

/// `*.pub`, `authorized_keys`, `known_hosts`. Each line holds a key type and a base64 blob,
/// optionally after options (authorized_keys) or host patterns (known_hosts).
pub(super) fn scan_keys(path: &str, file_name: &str, bytes: &[u8], digest: &str, out: &mut Vec<Observation>) {
    let text = String::from_utf8_lossy(bytes);
    let lname = file_name.to_ascii_lowercase();
    // A `.pub` file is the holder's own key: it signs. Lists of other parties' keys verify.
    let action = if lname.ends_with(".pub") { Action::Sign } else { Action::Verify };
    for (i, line) in text.lines().enumerate() {
        let l = line.trim();
        if l.is_empty() || l.starts_with('#') {
            continue;
        }
        let toks: Vec<&str> = l.split_whitespace().collect();
        let Some(pos) = toks.iter().position(|t| key_alg(t).is_some() || t.starts_with("ssh-") || t.starts_with("ecdsa-") || t.starts_with("sk-")) else {
            continue;
        };
        let name = toks[pos];
        let resolved = key_alg(name);
        let mut parameter = resolved.and_then(|(_, p)| p).map(str::to_string);
        if name == "ssh-rsa" || name.starts_with("ssh-rsa-cert") {
            if let Some(bits) = toks
                .get(pos + 1)
                .and_then(|b| base64::engine::general_purpose::STANDARD.decode(b).ok())
                .and_then(|blob| rsa_bits(&blob))
            {
                parameter = Some(format!("{bits} bits"));
            }
        }
        let algorithm = resolved.and_then(|(id, _)| registry::by_id(id)).map(|e| e.id.to_string());
        out.push(Observation::new(
            ObservationKind::FilePresent,
            &collector("ssh-keys"),
            path,
            Some(i as u32 + 1),
            Some(digest.to_string()),
            Subject::Algorithm {
                seen: name.to_string(),
                algorithm: algorithm.clone(),
                parameter,
                usage: Usage::Signature,
                action: Some(action),
                certificate: None,
            },
            if algorithm.is_none() { Some("SSH key type not recognised".into()) } else { Some("SSH public key".into()) },
        ));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kex_lists() {
        let v = directive("KexAlgorithms", "mlkem768x25519-sha256,sntrup761x25519-sha512@openssh.com,curve25519-sha256,ext-info-c,diffie-hellman-group14-sha256").unwrap();
        let ids: Vec<_> = v.iter().map(|(f, p)| (f.algorithm, *p)).collect();
        assert_eq!(
            ids,
            [
                (Some("mlkem768x25519-sha256"), None),
                (Some("sntrup761x25519-sha512"), None),
                (Some("X25519"), None),
                (Some("FFDH"), Some("2048")),
            ]
        );
        assert!(directive("KexAlgorithms", "-diffie-hellman-group1-sha1").unwrap().is_empty());
        assert!(directive("Port", "22").is_none());
    }

    #[test]
    fn host_key_lists() {
        let v = directive("HostKeyAlgorithms", "+ssh-ed25519-cert-v01@openssh.com,rsa-sha2-512,ecdsa-sha2-nistp384").unwrap();
        let ids: Vec<_> = v.iter().map(|(f, p)| (f.algorithm, *p)).collect();
        assert_eq!(ids, [(Some("Ed25519"), None), (Some("RSA"), Some("SHA-512")), (Some("ECDSA"), Some("P-384"))]);
        let v = directive("HostKeyAlgorithms", "ssh-mldsa44-ed25519@openssh.com,ssh-mldsa44-ed25519").unwrap();
        assert!(v.iter().all(|(f, _)| f.algorithm == Some("ssh-mldsa44-ed25519")));
        let v = directive("PubkeyAcceptedAlgorithms", "ssh-*").unwrap();
        assert!(v[0].0.algorithm.is_none());
    }

    #[test]
    fn rsa_modulus_length() {
        // e = 65537, n = 0x00 0x80 followed by 255 zero bytes: 2048 bits.
        let mut blob = Vec::new();
        let mut push = |b: &[u8]| {
            blob.extend_from_slice(&(b.len() as u32).to_be_bytes());
            blob.extend_from_slice(b);
        };
        push(b"ssh-rsa");
        push(&[1, 0, 1]);
        let mut n = vec![0u8, 0x80];
        n.extend(std::iter::repeat_n(0u8, 255));
        push(&n);
        assert_eq!(rsa_bits(&blob), Some(2048));
        assert_eq!(rsa_bits(b"\0\0\0\x07ssh-rsa"), None);
    }
}
