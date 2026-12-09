//! Parsing of OpenSSL-style TLS lists: groups, cipher strings, signature algorithms.

use crate::observation::{Action, Usage};
use crate::registry::{self, Entry};

/// One algorithm use derived from a configuration value.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Found {
    pub seen: String,
    pub algorithm: Option<&'static str>,
    pub usage: Usage,
    pub action: Action,
    pub note: Option<String>,
}

fn found(seen: &str, e: Option<&'static Entry>, usage: Usage, action: Action, note: Option<String>) -> Found {
    Found { seen: seen.to_string(), algorithm: e.map(|e| e.id), usage, action, note }
}

fn dedupe(mut v: Vec<Found>) -> Vec<Found> {
    let mut out: Vec<Found> = Vec::new();
    for f in v.drain(..) {
        let same = |o: &Found| {
            o.usage == f.usage
                && o.action == f.action
                && match (o.algorithm, f.algorithm) {
                    (Some(a), Some(b)) => a == b,
                    (None, None) => o.seen == f.seen,
                    _ => false,
                }
        };
        if !out.iter().any(same) {
            out.push(f);
        }
    }
    out
}

fn clean(v: &str) -> &str {
    v.trim().trim_matches(|c| c == '"' || c == '\'' || c == ';')
}

/// Key-exchange groups: `X25519MLKEM768:X25519:?secp256r1`, `x25519, ffdhe3072`, OpenSSL 3.5 tuples with `/`.
pub fn groups(value: &str) -> Vec<Found> {
    let mut v = Vec::new();
    for tok in clean(value).split([':', ',', '/', ' ']) {
        let t = tok.trim().trim_start_matches(['*', '?']);
        if t.is_empty() || t.starts_with(['-', '!']) {
            continue;
        }
        if t.eq_ignore_ascii_case("DEFAULT") {
            v.push(found(
                t,
                None,
                Usage::KeyEstablishment,
                Action::Agree,
                Some("group alias DEFAULT depends on the OpenSSL build and cannot be expanded offline".into()),
            ));
            continue;
        }
        v.push(found(t, registry::by_name(t), Usage::KeyEstablishment, Action::Agree, None));
    }
    dedupe(v)
}

/// Signature algorithm lists: `ECDSA+SHA256:RSA-PSS+SHA256:ed25519:mldsa65`.
pub fn sigalgs(value: &str) -> Vec<Found> {
    let mut v = Vec::new();
    for tok in clean(value).split([':', ',', ' ']) {
        let t = tok.trim();
        if t.is_empty() || t.starts_with(['-', '!']) {
            continue;
        }
        v.push(found(t, registry::resolve_sigalg(t), Usage::Signature, Action::Sign, None));
    }
    dedupe(v)
}

const OPENSSL_PREFIXES: &[(&str, Option<&str>, Option<&str>)] = &[
    ("ECDHE-ECDSA-", Some("ECDH"), Some("ECDSA")),
    ("ECDHE-RSA-", Some("ECDH"), Some("RSA")),
    ("ECDHE-PSK-", Some("ECDH"), None),
    ("DHE-RSA-", Some("FFDH"), Some("RSA")),
    ("DHE-DSS-", Some("FFDH"), Some("DSA")),
    ("DHE-PSK-", Some("FFDH"), None),
    ("EDH-RSA-", Some("FFDH"), Some("RSA")),
    ("EDH-DSS-", Some("FFDH"), Some("DSA")),
    ("RSA-PSK-", Some("RSA-KEX"), None),
    ("AECDH-", Some("ECDH"), None),
    ("ADH-", Some("FFDH"), None),
];

const BULK_MARKERS: &[&str] = &["AES", "CHACHA", "DES", "RC4", "CAMELLIA", "ARIA", "SEED", "IDEA", "NULL", "RC2"];

/// Cipher strings: OpenSSL names, IANA names, and aliases.
pub fn cipher_string(value: &str) -> Vec<Found> {
    let mut v = Vec::new();
    for tok in clean(value).split([':', ',', ' ']) {
        let t = tok.trim();
        if t.is_empty() || t.starts_with(['!', '-', '+', '@']) {
            continue;
        }
        let up = t.to_ascii_uppercase();

        // IANA names.
        if let Some(rest) = up.strip_prefix("TLS_") {
            let Some((kx_auth, _)) = rest.split_once("_WITH_") else {
                // TLS 1.3 suites name only symmetric algorithms.
                continue;
            };
            let (kx, auth) = match kx_auth {
                "ECDHE_RSA" => (Some("ECDH"), Some("RSA")),
                "ECDHE_ECDSA" => (Some("ECDH"), Some("ECDSA")),
                "DHE_RSA" => (Some("FFDH"), Some("RSA")),
                "DHE_DSS" => (Some("FFDH"), Some("DSA")),
                "RSA" => (Some("RSA-KEX"), Some("RSA")),
                "ECDH_ANON" | "ECDHE_PSK" => (Some("ECDH"), None),
                "DH_ANON" | "DHE_PSK" => (Some("FFDH"), None),
                "RSA_PSK" => (Some("RSA-KEX"), None),
                _ => {
                    v.push(found(t, None, Usage::KeyEstablishment, Action::Agree, Some("cipher suite key exchange not recognised".into())));
                    continue;
                }
            };
            push_suite(&mut v, t, kx, auth);
            continue;
        }

        // OpenSSL names with a key-exchange prefix.
        if let Some((_, kx, auth)) = OPENSSL_PREFIXES.iter().find(|(p, _, _)| up.starts_with(p)) {
            push_suite(&mut v, t, *kx, *auth);
            continue;
        }
        if up.starts_with("PSK-") || up.starts_with("SRP-") {
            v.push(found(t, None, Usage::KeyEstablishment, Action::Agree, Some("PSK or SRP suite: key exchange not public-key based or not recognised".into())));
            continue;
        }
        // OpenSSL names without a prefix use RSA key transport and RSA authentication.
        if !up.contains('+') && BULK_MARKERS.iter().any(|m| up.starts_with(m)) {
            push_suite(&mut v, t, Some("RSA-KEX"), Some("RSA"));
            continue;
        }
        // Aliases that name only the key exchange or only the authentication.
        let head = up.split('+').next().unwrap_or("");
        match head {
            "ECDHE" | "EECDH" | "KECDHE" => push_suite(&mut v, t, Some("ECDH"), None),
            "DHE" | "EDH" | "KDHE" => push_suite(&mut v, t, Some("FFDH"), None),
            "KRSA" => push_suite(&mut v, t, Some("RSA-KEX"), None),
            "ARSA" => push_suite(&mut v, t, None, Some("RSA")),
            "AECDSA" => push_suite(&mut v, t, None, Some("ECDSA")),
            _ => v.push(found(
                t,
                None,
                Usage::KeyEstablishment,
                Action::Agree,
                Some(format!("cipher alias `{t}` depends on the OpenSSL build and cannot be expanded offline")),
            )),
        }
    }
    dedupe(v)
}

fn push_suite(v: &mut Vec<Found>, seen: &str, kx: Option<&str>, auth: Option<&str>) {
    if let Some(k) = kx {
        v.push(found(seen, registry::by_id(k), Usage::KeyEstablishment, Action::Agree, Some("cipher suite key exchange".into())));
    }
    if let Some(a) = auth {
        v.push(found(seen, registry::by_id(a), Usage::Signature, Action::Sign, Some("cipher suite authentication".into())));
    }
}

/// Protocol versions from a plain list (`TLSv1.2 TLSv1.3`).
pub fn protocols(value: &str) -> Vec<String> {
    clean(value)
        .split([' ', ':', ','])
        .filter_map(|t| normalise_protocol(t.trim()))
        .collect()
}

pub fn normalise_protocol(t: &str) -> Option<String> {
    let l = t.to_ascii_lowercase();
    let v = match l.as_str() {
        "sslv2" => "SSLv2",
        "sslv3" => "SSLv3",
        "tlsv1" | "tlsv1.0" | "tlsv10" => "TLSv1.0",
        "tlsv1.1" | "tlsv11" => "TLSv1.1",
        "tlsv1.2" | "tlsv12" => "TLSv1.2",
        "tlsv1.3" | "tlsv13" => "TLSv1.3",
        _ => return None,
    };
    Some(v.to_string())
}

/// Apache `SSLProtocol` algebra: `all -SSLv3 -TLSv1 -TLSv1.1`.
pub fn apache_protocols(value: &str) -> Vec<String> {
    const ALL: &[&str] = &["TLSv1.0", "TLSv1.1", "TLSv1.2", "TLSv1.3"];
    let mut set: Vec<String> = Vec::new();
    for tok in value.split_whitespace() {
        let (sign, name) = match tok.chars().next() {
            Some('+') => ('+', &tok[1..]),
            Some('-') => ('-', &tok[1..]),
            _ => ('=', tok),
        };
        let names: Vec<String> = if name.eq_ignore_ascii_case("all") {
            ALL.iter().map(|s| s.to_string()).collect()
        } else {
            normalise_protocol(name).into_iter().collect()
        };
        match sign {
            '-' => set.retain(|s| !names.contains(s)),
            '=' if !tok.starts_with('+') && set.is_empty() => set = names,
            _ => {
                for n in names {
                    if !set.contains(&n) {
                        set.push(n);
                    }
                }
            }
        }
    }
    set
}

#[cfg(test)]
mod tests {
    use super::*;

    fn algs(v: &[Found]) -> Vec<(Option<&str>, Usage)> {
        v.iter().map(|f| (f.algorithm, f.usage)).collect()
    }

    #[test]
    fn group_lists() {
        let g = groups("*X25519MLKEM768:?X25519/prime256v1:-secp384r1");
        assert_eq!(
            g.iter().map(|f| f.algorithm.unwrap()).collect::<Vec<_>>(),
            ["X25519MLKEM768", "X25519", "ECDH-P256"]
        );
        let g = groups("DEFAULT");
        assert!(g[0].algorithm.is_none());
    }

    #[test]
    fn openssl_and_iana_suites() {
        let v = cipher_string("ECDHE-RSA-AES128-GCM-SHA256:AES128-GCM-SHA256:!aNULL");
        assert_eq!(
            algs(&v),
            [
                (Some("ECDH"), Usage::KeyEstablishment),
                (Some("RSA"), Usage::Signature),
                (Some("RSA-KEX"), Usage::KeyEstablishment),
            ]
        );
        let v = cipher_string("TLS_ECDHE_ECDSA_WITH_AES_128_GCM_SHA256 TLS_AES_128_GCM_SHA256");
        assert_eq!(algs(&v), [(Some("ECDH"), Usage::KeyEstablishment), (Some("ECDSA"), Usage::Signature)]);
    }

    #[test]
    fn aliases_are_unknown_not_dropped() {
        let v = cipher_string("HIGH:!aNULL:!MD5");
        assert_eq!(v.len(), 1);
        assert!(v[0].algorithm.is_none());
        assert!(v[0].note.as_deref().unwrap().contains("HIGH"));
    }

    #[test]
    fn apache_protocol_algebra() {
        assert_eq!(apache_protocols("all -SSLv3 -TLSv1 -TLSv1.1"), ["TLSv1.2", "TLSv1.3"]);
        assert_eq!(apache_protocols("-all +TLSv1.3"), ["TLSv1.3"]);
        assert_eq!(apache_protocols("TLSv1.2 +TLSv1.3"), ["TLSv1.2", "TLSv1.3"]);
    }
}
