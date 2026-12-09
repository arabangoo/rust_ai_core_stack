//! Offline scanner.
//!
//! Reads certificate files and TLS configuration files under the given paths and
//! records observations. It never modifies what it reads, never opens files whose
//! name says they hold private keys or key stores, never decodes private-key PEM
//! blocks, and reports a source it cannot read as `collect-failed`.

mod cert;
mod config;
mod kube;
mod ssh;
mod tls;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use crate::date::{normalise_timestamp, now_timestamp};
use crate::error::Result;
use crate::observation::{sha256_hex, Observation, ObservationKind, Subject};

pub use tls::{cipher_string, groups, sigalgs};

#[derive(Clone, Debug)]
pub struct ScanOptions {
    /// Collection time to record (RFC 3339). `None` uses the current time.
    pub collected_at: Option<String>,
    /// Files larger than this are recorded as `collect-failed` instead of being read.
    pub max_file_bytes: u64,
}

impl Default for ScanOptions {
    fn default() -> Self {
        ScanOptions { collected_at: None, max_file_bytes: 8 * 1024 * 1024 }
    }
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct ScanResult {
    pub collected_at: String,
    pub roots: Vec<String>,
    pub observations: Vec<Observation>,
}

/// File types the scanner recognises from the file name alone.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FileType {
    Certificate,
    KeyMaterial(&'static str),
    ServerConfig,
    OpenSslConfig,
    JavaSecurity,
    SshKeys,
    Manifest,
}

fn classify(path: &Path) -> Option<FileType> {
    let name = path.file_name()?.to_string_lossy().to_ascii_lowercase();
    if name == "java.security" {
        return Some(FileType::JavaSecurity);
    }
    if name == "openssl.cnf" {
        return Some(FileType::OpenSslConfig);
    }
    if name == "sshd_config" || name == "ssh_config" {
        return Some(FileType::ServerConfig);
    }
    if matches!(name.as_str(), "authorized_keys" | "authorized_keys2" | "known_hosts" | "ssh_known_hosts") {
        return Some(FileType::SshKeys);
    }
    let ext = path.extension().map(|e| e.to_string_lossy().to_ascii_lowercase()).unwrap_or_default();
    match ext.as_str() {
        "pem" | "crt" | "cer" | "der" | "cert" | "ca-bundle" => Some(FileType::Certificate),
        "key" | "p8" => Some(FileType::KeyMaterial("private-key")),
        "p12" | "pfx" | "jks" | "jceks" | "keystore" | "bcfks" => Some(FileType::KeyMaterial("key-store")),
        "cnf" => Some(FileType::OpenSslConfig),
        "conf" | "cfg" => Some(FileType::ServerConfig),
        "pub" => Some(FileType::SshKeys),
        "yaml" | "yml" => Some(FileType::Manifest),
        _ => None,
    }
}

pub(crate) fn collector(module: &str) -> String {
    format!("pqct/{} {module}", crate::VERSION)
}

fn display(p: &Path) -> String {
    p.to_string_lossy().replace('\\', "/")
}

/// Scans files and directories. Roots that do not exist are reported, not fatal.
pub fn scan<P: AsRef<Path>>(paths: &[P], opts: &ScanOptions) -> Result<ScanResult> {
    let collected_at = match &opts.collected_at {
        Some(t) => normalise_timestamp(t)?,
        None => now_timestamp(),
    };
    let mut out = Vec::new();
    let mut roots = Vec::new();
    for root in paths {
        let root = root.as_ref();
        roots.push(display(root));
        walk(root, opts, &mut out);
    }
    // Deterministic order, and one observation per id if a file was reached twice.
    let mut by_id: BTreeMap<(String, Option<u32>, String), Observation> = BTreeMap::new();
    for o in out {
        by_id.entry((o.path.clone(), o.line, o.id.clone())).or_insert(o);
    }
    Ok(ScanResult { collected_at, roots, observations: by_id.into_values().collect() })
}

fn failed(path: &str, line: Option<u32>, module: &str, why: String) -> Observation {
    Observation::new(
        ObservationKind::CollectFailed,
        &collector(module),
        path,
        line,
        None,
        Subject::Unreadable,
        Some(why),
    )
}

fn walk(path: &Path, opts: &ScanOptions, out: &mut Vec<Observation>) {
    let meta = match std::fs::symlink_metadata(path) {
        Ok(m) => m,
        Err(e) => {
            out.push(failed(&display(path), None, "walk", format!("cannot stat: {e}")));
            return;
        }
    };
    if meta.file_type().is_symlink() {
        // Links are not followed, so a scan cannot leave the tree it was given.
        return;
    }
    if meta.is_dir() {
        if path.file_name().is_some_and(|n| n == ".git") {
            return;
        }
        let entries = match std::fs::read_dir(path) {
            Ok(r) => r,
            Err(e) => {
                out.push(failed(&display(path), None, "walk", format!("cannot list directory: {e}")));
                return;
            }
        };
        let mut children: Vec<PathBuf> = Vec::new();
        for entry in entries {
            match entry {
                Ok(e) => children.push(e.path()),
                Err(e) => out.push(failed(&display(path), None, "walk", format!("cannot read directory entry: {e}"))),
            }
        }
        children.sort();
        for c in children {
            walk(&c, opts, out);
        }
        return;
    }
    if let Some(t) = classify(path) {
        scan_file(path, t, meta.len(), opts, out);
    }
}

fn scan_file(path: &Path, t: FileType, len: u64, opts: &ScanOptions, out: &mut Vec<Observation>) {
    let disp = display(path);
    if let FileType::KeyMaterial(material) = t {
        // Recorded from the name alone. The file is not opened.
        let format = path.extension().map(|e| e.to_string_lossy().to_ascii_lowercase()).unwrap_or_default();
        out.push(Observation::new(
            ObservationKind::FilePresent,
            &collector("keys"),
            &disp,
            None,
            None,
            Subject::KeyMaterial { material: material.to_string(), format },
            Some("content not read".into()),
        ));
        return;
    }
    if len > opts.max_file_bytes {
        out.push(failed(&disp, None, "walk", format!("file is {len} bytes, above the {} byte limit", opts.max_file_bytes)));
        return;
    }
    let bytes = match std::fs::read(path) {
        Ok(b) => b,
        Err(e) => {
            out.push(failed(&disp, None, "walk", format!("cannot read: {e}")));
            return;
        }
    };
    let digest = sha256_hex(&bytes);
    let ext = path.extension().map(|e| e.to_string_lossy().to_ascii_lowercase()).unwrap_or_default();
    match t {
        FileType::Certificate => cert::scan(&disp, &ext, &bytes, &digest, out),
        FileType::ServerConfig => config::scan_server(&disp, &bytes, &digest, out),
        FileType::OpenSslConfig => config::scan_openssl(&disp, &bytes, &digest, out),
        FileType::JavaSecurity => config::scan_java(&disp, &bytes, &digest, out),
        FileType::SshKeys => {
            let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
            ssh::scan_keys(&disp, &name, &bytes, &digest, out)
        }
        FileType::Manifest => kube::scan(&disp, &bytes, &digest, out),
        FileType::KeyMaterial(_) => unreachable!("handled above"),
    }
}
