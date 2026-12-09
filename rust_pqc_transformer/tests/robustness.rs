//! The scanner must never panic, whatever bytes it is given, and must report what it
//! could not read instead of dropping it. This feeds it random bytes and damaged
//! copies of real fixtures under every file name it recognises.

use std::path::{Path, PathBuf};

use rust_pqc_transformer::scan::{scan, ScanOptions};
use rust_pqc_transformer::{bundles, cbom, policy, report, Date, EvalContext};

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        self.0 >> 33
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n.max(1) as u64) as usize
    }
}

fn workdir(name: &str) -> PathBuf {
    let d = Path::new(env!("CARGO_TARGET_TMPDIR")).join(name);
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn seeds() -> Vec<Vec<u8>> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/estate");
    let mut out = Vec::new();
    for f in [
        "certs/rsa2048-sha256.pem",
        "certs/ec-p256.der",
        "certs/mldsa65.pem",
        "nginx/nginx.conf",
        "apache/ssl.conf",
        "haproxy/haproxy.cfg",
        "openssl/openssl.cnf",
        "java/java.security",
        "ssh/sshd_config",
        "ssh/authorized_keys",
        "ssh/known_hosts",
        "kube/tls-secret.yaml",
        "kube/certificate.yaml",
    ] {
        out.push(std::fs::read(root.join(f)).unwrap());
    }
    out
}

fn mutate(rng: &mut Rng, src: &[u8]) -> Vec<u8> {
    let mut v = src.to_vec();
    for _ in 0..1 + rng.below(8) {
        if v.is_empty() {
            v.push(rng.next() as u8);
            continue;
        }
        let i = rng.below(v.len());
        match rng.below(6) {
            0 => v[i] = rng.next() as u8,
            1 => {
                v.truncate(i);
            }
            2 => v.insert(i, rng.next() as u8),
            3 => {
                const SPECIAL: &[u8] = b"#:;=,/*?-\\\"' \n\r\t";
                let n = rng.below(64);
                v.splice(i..i, std::iter::repeat_n(SPECIAL[rng.below(SPECIAL.len())], n));
            }
            4 => {
                let j = rng.below(v.len());
                v.swap(i, j);
            }
            _ => {
                // Duplicate a slice: nested or repeated PEM blocks and directives.
                let end = (i + rng.below(200)).min(v.len());
                let piece = v[i..end].to_vec();
                v.splice(i..i, piece);
            }
        }
    }
    v
}

const NAMES: &[&str] = &[
    "x.pem", "x.crt", "x.cer", "x.der", "x.cert", "x.ca-bundle", "x.conf", "x.cfg", "x.cnf", "openssl.cnf", "java.security",
    "sshd_config", "x.pub", "authorized_keys", "known_hosts", "x.yaml", "x.yml",
];

#[test]
fn random_and_damaged_inputs_never_panic() {
    let dir = workdir("robustness");
    let seeds = seeds();
    // PQCT_FUZZ_ROUNDS and PQCT_FUZZ_SEED widen the search; the default keeps `cargo test` fast.
    let rounds: usize = std::env::var("PQCT_FUZZ_ROUNDS").ok().and_then(|v| v.parse().ok()).unwrap_or(40);
    let seed: u64 = std::env::var("PQCT_FUZZ_SEED").ok().and_then(|v| v.parse().ok()).unwrap_or(0x5eed);
    let mut rng = Rng(seed);
    let mut n = 0;
    for round in 0..rounds {
        let round_dir = dir.join(format!("r{round}"));
        std::fs::create_dir_all(&round_dir).unwrap();
        for (k, name) in NAMES.iter().enumerate() {
            let bytes = if rng.below(4) == 0 {
                (0..rng.below(4096)).map(|_| rng.next() as u8).collect()
            } else {
                let s = &seeds[rng.below(seeds.len())];
                mutate(&mut rng, s)
            };
            let sub = round_dir.join(format!("f{k}"));
            std::fs::create_dir_all(&sub).unwrap();
            std::fs::write(sub.join(name), bytes).unwrap();
            n += 1;
        }
    }
    // Shown by the test harness only when the test fails: enough to regenerate the same files.
    eprintln!("robustness: PQCT_FUZZ_SEED={seed} PQCT_FUZZ_ROUNDS={rounds}, files under {}", dir.display());
    let r = scan(&[&dir], &ScanOptions { collected_at: Some("2026-12-08T00:00:00Z".into()), ..Default::default() })
        .expect("scan must not fail on damaged input");
    assert!(n >= 400);

    // Everything downstream must cope with whatever the scanner produced.
    let bundle = bundles::load("us-nist-ir8547").unwrap();
    let ctx = EvalContext { at: Date::parse("2031-01-01").unwrap(), system_class: "general".into(), exceptions: vec![] };
    let v = policy::evaluate(&r.observations, &bundle, &ctx);
    let doc = cbom::export(&r.collected_at, &r.observations, &v, &bundle, &ctx);
    let _ = report::markdown(&r.collected_at, &r.observations, &v, &bundle, &ctx);
    let back = cbom::import(&doc.to_string()).unwrap();
    assert!(!back.is_empty() || r.observations.is_empty());
}

#[test]
fn pathological_shapes_are_handled() {
    let dir = workdir("pathological");
    let begin = "-----BEGIN CERTIFICATE-----\n";
    let cases: Vec<(&str, Vec<u8>)> = vec![
        ("empty.pem", Vec::new()),
        ("only-begin.pem", begin.as_bytes().to_vec()),
        ("many-begins.pem", begin.repeat(5000).into_bytes()),
        ("long-line.conf", format!("ssl_ciphers {};\n", "A".repeat(200_000)).into_bytes()),
        ("many-tokens.cnf", format!("Groups = {}\n", "X25519:".repeat(20_000)).into_bytes()),
        ("nul.conf", b"ssl_protocols TLSv1.2\0TLSv1.3;\n".to_vec()),
        ("utf16.conf", "ssl_ecdh_curve X25519;".encode_utf16().flat_map(|u| u.to_le_bytes()).collect()),
        ("crlf.cnf", b"Groups = X25519MLKEM768:X25519\r\nMinProtocol = TLSv1.3\r\n".to_vec()),
        ("java.security", b"jdk.tls.namedGroups=x25519, \\\n".to_vec()),
        ("bad-base64.pem", format!("{begin}!!!!\n-----END CERTIFICATE-----\n").into_bytes()),
        ("multi-byte.conf", "ssl_ciphers 한글:ECDHE-RSA-AES128-GCM-SHA256;\nSSLProtocol +한 -TLSv1\n".as_bytes().to_vec()),
    ];
    for (name, bytes) in &cases {
        let sub = dir.join(name.replace('.', "_"));
        std::fs::create_dir_all(&sub).unwrap();
        std::fs::write(sub.join(name), bytes).unwrap();
    }
    let r = scan(&[&dir], &ScanOptions::default()).unwrap();
    // The damaged certificate files must surface as collection failures, not vanish.
    let failed: Vec<_> = r
        .observations
        .iter()
        .filter(|o| o.kind == rust_pqc_transformer::ObservationKind::CollectFailed)
        .map(|o| o.path.clone())
        .collect();
    for name in ["empty.pem", "only-begin.pem", "bad-base64.pem"] {
        assert!(failed.iter().any(|p| p.ends_with(name)), "{name} not reported: {failed:?}");
    }
    // The CRLF file is still understood.
    assert!(r.observations.iter().any(|o| o.path.ends_with("crlf.cnf")
        && matches!(&o.subject, rust_pqc_transformer::Subject::Algorithm { algorithm: Some(a), .. } if a == "X25519MLKEM768")));
}

#[test]
fn oversized_files_are_reported_not_read() {
    let dir = workdir("oversized");
    std::fs::write(dir.join("big.pem"), vec![b'A'; 2048]).unwrap();
    let r = scan(&[&dir], &ScanOptions { max_file_bytes: 1024, ..Default::default() }).unwrap();
    assert_eq!(r.observations.len(), 1);
    assert_eq!(r.observations[0].kind, rust_pqc_transformer::ObservationKind::CollectFailed);
    assert!(r.observations[0].note.as_deref().unwrap().contains("limit"));
}
