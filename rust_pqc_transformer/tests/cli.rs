//! Exit codes of the `pqct` binary. Needs `--features cli`.
#![cfg(feature = "cli")]

use std::path::Path;
use std::process::Command;

fn pqct(args: &[&str]) -> (i32, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_pqct")).args(args).output().unwrap();
    (out.status.code().unwrap(), String::from_utf8_lossy(&out.stdout).into_owned())
}

fn cert(name: &str) -> String {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/estate/certs")
        .join(name)
        .to_string_lossy()
        .into_owned()
}

#[test]
fn exit_codes_follow_the_worst_verdict() {
    let rsa = cert("rsa2048-sha256.pem");
    let ml = cert("mldsa65.pem");
    let broken = cert("broken.pem");
    let at = |d: &'static str| ["--policy", "us-nist-ir8547", "--at", d];

    let (c, _) = pqct(&[&["scan", &ml][..], &at("2040-01-01")[..]].concat());
    assert_eq!(c, 0, "ML-DSA only");
    let (c, _) = pqct(&[&["scan", &rsa][..], &at("2030-12-31")[..]].concat());
    assert_eq!(c, 0, "RSA before the deprecation date");
    let (c, _) = pqct(&[&["scan", &rsa][..], &at("2031-01-01")[..]].concat());
    assert_eq!(c, 10, "RSA deprecated");
    let (c, _) = pqct(&[&["scan", &rsa][..], &at("2036-01-01")[..]].concat());
    assert_eq!(c, 20, "RSA disallowed");
    let (c, _) = pqct(&[&["scan", &rsa, &broken][..], &at("2036-01-01")[..]].concat());
    assert_eq!(c, 30, "an unreadable source outranks a disallowed verdict");
}

#[test]
fn usage_errors_exit_2_and_today_is_never_assumed() {
    let rsa = cert("rsa2048-sha256.pem");
    let out = Command::new(env!("CARGO_BIN_EXE_pqct")).args(["scan", &rsa, "--policy", "us-nist-ir8547"]).output().unwrap();
    assert_ne!(out.status.code(), Some(0), "--at must be required");
    let (c, _) = pqct(&["scan", &rsa, "--policy", "no-such-bundle", "--at", "2030-01-01"]);
    assert_eq!(c, 2);
    let (c, _) = pqct(&["scan", &rsa, "--policy", "us-nist-ir8547", "--at", "2030-13-01"]);
    assert_eq!(c, 2);
    let (c, _) = pqct(&["scan", &rsa, "--policy", "us-nist-ir8547", "--at", "2030-01-01", "--system-class", "nss"]);
    assert_eq!(c, 2, "class not defined by the bundle");
}

#[test]
fn registry_lookup_by_code_point() {
    let (c, out) = pqct(&["registry", "show", "--tls-group", "0x11EC"]);
    assert_eq!(c, 0);
    assert!(out.contains("\"X25519MLKEM768\""));
    let (c, _) = pqct(&["registry", "show", "no-such-algorithm"]);
    assert_eq!(c, 30);
}
