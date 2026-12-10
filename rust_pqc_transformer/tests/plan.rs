//! Remediation plan: proposed edits, the patch, and what the plan must never do.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use rust_pqc_transformer::observation::sha256_hex;
use rust_pqc_transformer::plan::{self, Plan, PlanAction};
use rust_pqc_transformer::{bundles, policy, scan::{scan, ScanOptions}, Date, EvalContext, Observation, Verdict};

const COLLECTED: &str = "2026-12-10T00:00:00Z";

fn copy_tree(from: &Path, to: &Path) {
    std::fs::create_dir_all(to).unwrap();
    for e in std::fs::read_dir(from).unwrap() {
        let e = e.unwrap();
        let dst = to.join(e.file_name());
        if e.file_type().unwrap().is_dir() {
            copy_tree(&e.path(), &dst);
        } else {
            std::fs::copy(e.path(), dst).unwrap();
        }
    }
}

/// A fresh copy of the fixture estate, so that tests never share files.
fn estate(name: &str) -> PathBuf {
    let root = Path::new(env!("CARGO_TARGET_TMPDIR")).join("plan").join(name);
    let _ = std::fs::remove_dir_all(&root);
    copy_tree(&Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/estate"), &root);
    root
}

fn judge(root: &Path, policy_id: &str, at: &str) -> (Vec<Observation>, Vec<Verdict>, policy::Bundle, EvalContext) {
    let r = scan(&[root], &ScanOptions { collected_at: Some(COLLECTED.into()), ..Default::default() }).unwrap();
    let bundle = bundles::load(policy_id).unwrap();
    let class = bundle.class(None).unwrap();
    let ctx = EvalContext { at: Date::parse(at).unwrap(), system_class: class, exceptions: vec![] };
    let verdicts = policy::evaluate(&r.observations, &bundle, &ctx);
    (r.observations, verdicts, bundle, ctx)
}

fn build(root: &Path, policy_id: &str, at: &str) -> Plan {
    let (o, v, b, c) = judge(root, policy_id, at);
    plan::build(&o, &v, &b, &c, &|p| std::fs::read(p).ok())
}

/// The path below the test's own copy: `<tmp>/plan/<name>/apache/ssl.conf`
/// becomes `apache/ssl.conf`, whichever separator the platform uses.
fn rel(p: &str) -> String {
    let p = p.replace('\\', "/");
    let tail = p.rfind("/plan/").map_or(p.as_str(), |i| &p[i + "/plan/".len()..]);
    tail.split_once('/').map_or(tail, |(_, rest)| rest).to_string()
}

fn edits(p: &Plan) -> Vec<(String, u32, String)> {
    p.items
        .iter()
        .filter(|i| i.action == PlanAction::Edit)
        .map(|i| (rel(&i.path), i.line.unwrap(), i.after.clone().unwrap().trim().to_string()))
        .collect()
}

/// A small, independent patch applier: checks every context and removed line against
/// the original and returns the patched text per file.
fn apply(patch: &str, read: impl Fn(&str) -> String) -> BTreeMap<String, String> {
    let mut out = BTreeMap::new();
    let lines: Vec<&str> = patch.split('\n').collect();
    let mut i = 0;
    while i < lines.len() {
        let Some(path) = lines[i].strip_prefix("--- ") else {
            i += 1;
            continue;
        };
        assert_eq!(lines[i + 1], format!("+++ {path}"));
        i += 2;
        let original = read(path);
        let src: Vec<&str> = original.split_inclusive('\n').collect();
        let mut result = String::new();
        let mut pos = 0usize;
        while i < lines.len() && lines[i].starts_with("@@ ") {
            let start: usize = lines[i][4..].split(',').next().unwrap().parse().unwrap();
            while pos < start - 1 {
                result.push_str(src[pos]);
                pos += 1;
            }
            i += 1;
            while i < lines.len() && !lines[i].starts_with("@@ ") && !lines[i].starts_with("--- ") && !lines[i].is_empty() {
                let (tag, body) = lines[i].split_at(1);
                let eol = if lines.get(i + 1).is_some_and(|n| n.starts_with('\\')) { "" } else { "\n" };
                match tag {
                    " " | "-" => {
                        assert_eq!(src[pos].trim_end_matches('\n'), body, "context mismatch in {path}");
                        if tag == " " {
                            result.push_str(src[pos]);
                        }
                        pos += 1;
                    }
                    "+" => {
                        result.push_str(body);
                        result.push_str(eol);
                    }
                    "\\" => {}
                    other => panic!("unexpected diff line tag {other:?}"),
                }
                i += 1;
            }
        }
        while pos < src.len() {
            result.push_str(src[pos]);
            pos += 1;
        }
        out.insert(path.to_string(), result);
    }
    out
}

fn digests(root: &Path) -> BTreeMap<PathBuf, String> {
    fn walk(d: &Path, out: &mut BTreeMap<PathBuf, String>) {
        for e in std::fs::read_dir(d).unwrap() {
            let p = e.unwrap().path();
            if p.is_dir() {
                walk(&p, out);
            } else {
                out.insert(p.clone(), sha256_hex(&std::fs::read(&p).unwrap()));
            }
        }
    }
    let mut m = BTreeMap::new();
    walk(root, &mut m);
    m
}

#[test]
fn nist_plan_puts_the_x25519_hybrid_first_on_three_lines() {
    let root = estate("nist");
    let before = digests(&root);
    let p = build(&root, "us-nist-ir8547", "2031-01-01");
    assert_eq!(
        edits(&p),
        [
            ("apache/ssl.conf".to_string(), 5, "SSLOpenSSLConfCmd Groups X25519MLKEM768:secp384r1:ffdhe2048".to_string()),
            ("haproxy/haproxy.cfg".to_string(), 7, "bind :443 ssl crt /etc/haproxy/site.pem curves X25519MLKEM768:X448".to_string()),
            ("java/java.security".to_string(), 4, "jdk.tls.namedGroups=X25519MLKEM768, x25519, secp256r1, \\".to_string()),
        ]
    );
    // Lists that already lead with a hybrid are reviewed, not edited.
    let reviewed: Vec<_> = p.items.iter().filter(|i| i.action == PlanAction::Review).map(|i| rel(&i.path)).collect();
    assert_eq!(reviewed, ["nginx/nginx.conf", "openssl/openssl.cnf", "ssh/sshd_config"]);
    // Every edit carries its standard, requirements, and checks before and after.
    for i in p.items.iter().filter(|i| i.action == PlanAction::Edit) {
        assert_eq!(i.proposed.as_deref(), Some("X25519MLKEM768"));
        assert!(i.standard.as_deref().unwrap().contains("RFC 10024"));
        assert!(!i.requires.is_empty() && !i.check.is_empty() && !i.verify.is_empty());
    }
    // The plan reads and never writes.
    assert_eq!(before, digests(&root));
}

#[test]
fn patch_applies_to_the_scanned_files_and_changes_only_the_planned_lines() {
    let root = estate("apply");
    let p = build(&root, "us-nist-ir8547", "2031-01-01");
    let patched = apply(&p.patch, |path| std::fs::read_to_string(path).unwrap());
    assert_eq!(patched.len(), 3);
    for i in p.items.iter().filter(|i| i.action == PlanAction::Edit) {
        let original = std::fs::read_to_string(&i.path).unwrap();
        let new = &patched[&i.path];
        let a: Vec<&str> = original.lines().collect();
        let b: Vec<&str> = new.lines().collect();
        assert_eq!(a.len(), b.len());
        for (n, (x, y)) in a.iter().zip(&b).enumerate() {
            if n as u32 + 1 == i.line.unwrap() {
                assert_eq!(*y, i.after.as_deref().unwrap());
            } else {
                assert_eq!(x, y, "{}:{} must not change", i.path, n + 1);
            }
        }
    }
}

#[test]
fn the_policy_chooses_the_replacement() {
    // CNSA 2.0 disallows ML-KEM-768 hybrids and leaves the ML-KEM-1024 hybrids
    // undetermined, so the only TLS candidate it allows is pure ML-KEM-1024, and
    // no SSH or Java candidate is allowed at all.
    let root = estate("cnsa");
    let p = build(&root, "us-cnsa-2.0", "2027-06-01");
    let proposed: Vec<_> = p.items.iter().filter_map(|i| i.proposed.as_deref()).collect();
    assert!(!proposed.is_empty());
    assert!(proposed.iter().all(|c| *c == "ML-KEM-1024"), "{proposed:?}");
    assert!(p.patch.contains("MLKEM1024:"));
    assert!(!p.patch.contains("+KexAlgorithms"));
    let none: Vec<_> = p
        .items
        .iter()
        .filter(|i| i.summary == "No standard replacement is allowed by this policy")
        .map(|i| rel(&i.path))
        .collect();
    assert_eq!(none, ["ssh/sshd_config", "java/java.security"]);
}

#[test]
fn a_file_changed_after_the_scan_is_not_edited() {
    let root = estate("changed");
    let (o, v, b, c) = judge(&root, "us-nist-ir8547", "2031-01-01");
    let p = plan::build(&o, &v, &b, &c, &|path| {
        let mut bytes = std::fs::read(path).ok()?;
        if path.ends_with("apache/ssl.conf") {
            bytes.extend_from_slice(b"# edited by someone else\n");
        }
        Some(bytes)
    });
    assert!(!p.patch.contains("apache/ssl.conf"));
    let item = p.items.iter().find(|i| i.path.ends_with("apache/ssl.conf") && i.line == Some(5)).unwrap();
    assert_eq!(item.action, PlanAction::Manual);
    assert!(item.detail.contains("changed after it was scanned"), "{}", item.detail);
}

#[test]
fn a_judged_cbom_gets_no_edits_because_it_carries_no_digest() {
    // A CBOM names paths but not the digest of the file that was judged. A local file at
    // the same path may be a different file, so the plan must not edit it.
    let root = estate("cbom");
    let (o, v, b, c) = judge(&root, "us-nist-ir8547", "2031-01-01");
    let doc = rust_pqc_transformer::cbom::export(COLLECTED, &o, &v, &b, &c);
    let imported = rust_pqc_transformer::cbom::import(&doc.to_string()).unwrap();
    let verdicts = policy::evaluate(&imported, &b, &c);
    let p = plan::build(&imported, &verdicts, &b, &c, &|path| std::fs::read(path).ok());
    assert!(!p.items.is_empty());
    assert_eq!(p.count(PlanAction::Edit), 0, "{:#?}", p.items);
    assert!(p.patch.is_empty());
    assert!(p.items.iter().any(|i| i.detail.contains("no digest of the source was recorded")));
}

#[test]
fn tls_1_2_only_server_gets_tls_1_3_and_the_hybrid_with_crlf_kept() {
    let root = Path::new(env!("CARGO_TARGET_TMPDIR")).join("plan").join("tls12");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).unwrap();
    let conf = root.join("site.conf");
    std::fs::write(&conf, "server {\r\n    ssl_protocols TLSv1.2;\r\n    ssl_ecdh_curve X25519:prime256v1;  # tuned\r\n}\r\n").unwrap();
    let p = build(&root, "us-nist-ir8547", "2031-01-01");
    let e: Vec<_> = p.items.iter().filter(|i| i.action == PlanAction::Edit).map(|i| (i.line.unwrap(), i.after.clone().unwrap())).collect();
    assert_eq!(
        e,
        [
            (3, "    ssl_ecdh_curve X25519MLKEM768:X25519:prime256v1;  # tuned".to_string()),
            (2, "    ssl_protocols TLSv1.2 TLSv1.3;".to_string()),
        ]
    );
    let patched = apply(&p.patch, |path| std::fs::read_to_string(path).unwrap());
    assert_eq!(
        patched.values().next().unwrap(),
        "server {\r\n    ssl_protocols TLSv1.2 TLSv1.3;\r\n    ssl_ecdh_curve X25519MLKEM768:X25519:prime256v1;  # tuned\r\n}\r\n"
    );
}

#[test]
fn ssh_list_without_a_hybrid_gets_mlkem768x25519_first() {
    let root = Path::new(env!("CARGO_TARGET_TMPDIR")).join("plan").join("ssh");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).unwrap();
    std::fs::write(root.join("sshd_config"), "KexAlgorithms curve25519-sha256,diffie-hellman-group14-sha256\nKexAlgorithms +diffie-hellman-group1-sha1\n").unwrap();
    let p = build(&root, "us-nist-ir8547", "2031-01-01");
    let e = p.items.iter().find(|i| i.action == PlanAction::Edit).unwrap();
    assert_eq!(e.after.as_deref(), Some("KexAlgorithms mlkem768x25519-sha256,curve25519-sha256,diffie-hellman-group14-sha256"));
    assert!(e.standard.as_deref().unwrap().contains("RFC 10042"));
    assert!(e.check.iter().any(|c| c.starts_with("sshd -t -f ")));
    let appended = p.items.iter().find(|i| i.line == Some(2)).unwrap();
    assert_eq!(appended.action, PlanAction::Review);
}

#[test]
fn plan_is_deterministic() {
    let root = estate("determinism");
    let a = serde_json::to_string(&build(&root, "us-nist-ir8547", "2031-01-01")).unwrap();
    let b = serde_json::to_string(&build(&root, "us-nist-ir8547", "2031-01-01")).unwrap();
    assert_eq!(a, b);
}

#[test]
fn nothing_to_change_gives_an_empty_patch() {
    let root = Path::new(env!("CARGO_TARGET_TMPDIR")).join("plan").join("clean");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).unwrap();
    std::fs::write(root.join("site.conf"), "ssl_protocols TLSv1.3;\nssl_ecdh_curve X25519MLKEM768;\n").unwrap();
    let p = build(&root, "us-nist-ir8547", "2031-01-01");
    assert!(p.items.is_empty(), "{:#?}", p.items);
    assert!(p.patch.is_empty());
}
