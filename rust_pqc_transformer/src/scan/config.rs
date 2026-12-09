//! TLS configuration files: nginx, Apache httpd, HAProxy, openssl.cnf, java.security.

use super::collector;
use super::tls::{self, Found};
use crate::observation::{Observation, ObservationKind, Subject};

fn text(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).into_owned()
}

/// Removes a `#` comment. A `#` counts only at the start or after whitespace.
fn strip_comment(line: &str) -> &str {
    let t = line.trim_start();
    if t.starts_with('#') {
        return "";
    }
    let b = line.as_bytes();
    for i in 1..b.len() {
        if b[i] == b'#' && b[i - 1].is_ascii_whitespace() {
            return &line[..i];
        }
    }
    line
}

struct Emit<'a> {
    path: &'a str,
    digest: &'a str,
    module: &'static str,
    out: &'a mut Vec<Observation>,
}

impl Emit<'_> {
    fn found(&mut self, line: u32, items: Vec<Found>) {
        for f in items {
            self.out.push(Observation::new(
                ObservationKind::ConfigAllowed,
                &collector(self.module),
                self.path,
                Some(line),
                Some(self.digest.to_string()),
                Subject::Algorithm {
                    seen: f.seen,
                    algorithm: f.algorithm.map(str::to_string),
                    parameter: None,
                    usage: f.usage,
                    action: Some(f.action),
                    certificate: None,
                },
                f.note,
            ));
        }
    }

    fn found_with_parameters(&mut self, line: u32, items: Vec<(Found, Option<&'static str>)>) {
        for (f, parameter) in items {
            self.out.push(Observation::new(
                ObservationKind::ConfigAllowed,
                &collector(self.module),
                self.path,
                Some(line),
                Some(self.digest.to_string()),
                Subject::Algorithm {
                    seen: f.seen,
                    algorithm: f.algorithm.map(str::to_string),
                    parameter: parameter.map(str::to_string),
                    usage: f.usage,
                    action: Some(f.action),
                    certificate: None,
                },
                f.note,
            ));
        }
    }

    fn protocols(&mut self, line: u32, versions: Vec<String>, note: Option<&str>) {
        for v in versions {
            self.out.push(Observation::new(
                ObservationKind::ConfigAllowed,
                &collector(self.module),
                self.path,
                Some(line),
                Some(self.digest.to_string()),
                Subject::Protocol { protocol: "tls".into(), version: v },
                note.map(str::to_string),
            ));
        }
    }

    /// OpenSSL `SSL_CONF` commands, shared by nginx `ssl_conf_command`,
    /// Apache `SSLOpenSSLConfCmd` and `openssl.cnf`.
    fn conf_command(&mut self, line: u32, cmd: &str, value: &str) -> bool {
        match cmd.to_ascii_lowercase().as_str() {
            "groups" | "curves" => self.found(line, tls::groups(value)),
            "signaturealgorithms" | "clientsignaturealgorithms" | "sigalgs" | "client_sigalgs" => {
                self.found(line, tls::sigalgs(value))
            }
            "cipherstring" => self.found(line, tls::cipher_string(value)),
            "minprotocol" => {
                if let Some(v) = tls::normalise_protocol(value.trim()) {
                    self.protocols(line, vec![format!(">= {v}")], Some("minimum protocol version"));
                }
            }
            _ => return false,
        }
        true
    }
}

/// nginx, Apache httpd and HAProxy share one pass: their directive names do not collide.
pub(super) fn scan_server(path: &str, bytes: &[u8], digest: &str, out: &mut Vec<Observation>) {
    let content = text(bytes);
    let mut e = Emit { path, digest, module: "server-config", out };
    for (i, raw) in content.lines().enumerate() {
        let line = i as u32 + 1;
        let l = strip_comment(raw).trim().trim_end_matches(';').trim();
        if l.is_empty() {
            continue;
        }
        let mut parts = l.splitn(2, |c: char| c.is_whitespace() || c == '=');
        let name = parts.next().unwrap_or("");
        let rest = parts.next().unwrap_or("").trim().trim_start_matches('=').trim();
        let lname = name.to_ascii_lowercase();
        // OpenSSH (sshd_config, ssh_config, and their *.conf includes)
        if let Some(found) = super::ssh::directive(name, rest) {
            e.found_with_parameters(line, found);
            continue;
        }
        match lname.as_str() {
            // nginx
            "ssl_protocols" | "proxy_ssl_protocols" => e.protocols(line, tls::protocols(rest), None),
            "ssl_ciphers" | "proxy_ssl_ciphers" => e.found(line, tls::cipher_string(rest)),
            "ssl_ecdh_curve" => e.found(line, tls::groups(rest)),
            "ssl_conf_command" | "proxy_ssl_conf_command" | "sslopensslconfcmd" | "sslproxyopensslconfcmd" => {
                let mut kv = rest.splitn(2, char::is_whitespace);
                let cmd = kv.next().unwrap_or("");
                let val = kv.next().unwrap_or("");
                e.conf_command(line, cmd, val);
            }
            // Apache httpd (directive names are case-insensitive)
            "sslprotocol" | "sslproxyprotocol" => e.protocols(line, tls::apache_protocols(rest), None),
            "sslciphersuite" | "sslproxyciphersuite" => {
                let mut kv = rest.splitn(2, char::is_whitespace);
                let first = kv.next().unwrap_or("");
                if first.eq_ignore_ascii_case("TLSv1.3") {
                    continue; // TLS 1.3 suites name only symmetric algorithms
                }
                let spec = if first.eq_ignore_ascii_case("SSL") { kv.next().unwrap_or("") } else { rest };
                e.found(line, tls::cipher_string(spec));
            }
            // HAProxy global defaults
            "ssl-default-bind-ciphers" | "ssl-default-server-ciphers" => e.found(line, tls::cipher_string(rest)),
            "ssl-default-bind-curves" | "ssl-default-server-curves" => e.found(line, tls::groups(rest)),
            "ssl-default-bind-sigalgs" | "ssl-default-server-sigalgs" | "ssl-default-bind-client-sigalgs"
            | "ssl-default-server-client-sigalgs" => e.found(line, tls::sigalgs(rest)),
            "ssl-default-bind-options" | "ssl-default-server-options" => haproxy_args(&mut e, line, rest),
            // HAProxy bind and server lines carry per-listener settings as keyword arguments
            "bind" | "server" | "default-server" => haproxy_args(&mut e, line, rest),
            _ => {}
        }
    }
}

fn haproxy_args(e: &mut Emit<'_>, line: u32, rest: &str) {
    let toks: Vec<&str> = rest.split_whitespace().collect();
    let mut i = 0;
    while i < toks.len() {
        let next = toks.get(i + 1).copied().unwrap_or("");
        match toks[i] {
            "ciphers" => e.found(line, tls::cipher_string(next)),
            "curves" => e.found(line, tls::groups(next)),
            "sigalgs" | "client-sigalgs" => e.found(line, tls::sigalgs(next)),
            "ssl-min-ver" => {
                if let Some(v) = tls::normalise_protocol(next) {
                    e.protocols(line, vec![format!(">= {v}")], Some("minimum protocol version"));
                }
            }
            _ => {
                i += 1;
                continue;
            }
        }
        i += 2;
    }
}

pub(super) fn scan_openssl(path: &str, bytes: &[u8], digest: &str, out: &mut Vec<Observation>) {
    let content = text(bytes);
    let mut e = Emit { path, digest, module: "openssl-cnf", out };
    for (i, raw) in content.lines().enumerate() {
        let l = strip_comment(raw).trim();
        if l.is_empty() || l.starts_with('[') {
            continue;
        }
        if let Some((k, v)) = l.split_once('=') {
            e.conf_command(i as u32 + 1, k.trim(), v.trim());
        }
    }
}

/// java.security properties. Only `jdk.tls.namedGroups` is read in this release;
/// the disabled-algorithm lists restrict, they do not permit, and are not judged.
pub(super) fn scan_java(path: &str, bytes: &[u8], digest: &str, out: &mut Vec<Observation>) {
    let content = text(bytes);
    let mut e = Emit { path, digest, module: "java-security", out };
    let lines: Vec<&str> = content.lines().collect();
    let mut i = 0;
    while i < lines.len() {
        let start = i;
        let mut logical = String::new();
        loop {
            let l = lines[i].trim();
            i += 1;
            if let Some(body) = l.strip_suffix('\\') {
                logical.push_str(body);
                logical.push(' ');
                if i < lines.len() {
                    continue;
                }
            } else {
                logical.push_str(l);
            }
            break;
        }
        let l = logical.trim();
        if l.is_empty() || l.starts_with('#') || l.starts_with('!') {
            continue;
        }
        let Some((k, v)) = l.split_once(['=', ':']) else { continue };
        if k.trim() == "jdk.tls.namedGroups" {
            e.found(start as u32 + 1, tls::groups(v.trim().trim_matches('"')));
        }
    }
}
