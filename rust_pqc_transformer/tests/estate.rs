//! End-to-end checks against tests/fixtures/estate and its answer key.
//! These are the stage 1 acceptance checks listed in the README.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use rust_pqc_transformer::observation::Action;
use rust_pqc_transformer::{
    bundles, cbom, exit, exit_code, policy, report,
    scan::{scan, ScanOptions, ScanResult},
    Date, EvalContext, Observation, ObservationKind, Subject, VerdictResult,
};

const COLLECTED: &str = "2026-12-08T00:00:00Z";

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

/// PEM armour for key material, assembled at run time so that no file in the
/// repository ever contains a private-key header.
const KEY_BEGIN: &str = concat!("-----BEGIN ", "PRIVATE KEY-----");
const KEY_END: &str = concat!("-----END ", "PRIVATE KEY-----");

/// Deterministic stand-in for key bytes. It is not a key: the scanner must never
/// decode key blocks, so any bytes serve, and none of them are secret.
fn fake_key_body(seed: u64, lines: usize) -> String {
    use base64::Engine;
    let mut x = seed;
    let mut bytes = Vec::new();
    for _ in 0..lines * 48 {
        x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        bytes.push((x >> 56) as u8);
    }
    let b64 = base64::engine::general_purpose::STANDARD.encode(bytes);
    b64.as_bytes().chunks(64).map(|c| String::from_utf8_lossy(c).into_owned()).collect::<Vec<_>>().join("\n")
}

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

/// A copy of tests/fixtures/estate under target/tmp with key material added:
/// a private-key file, a PEM file holding a certificate and a key block, and a
/// PKCS#12 store. Built once per test process.
fn estate() -> PathBuf {
    use std::sync::OnceLock;
    static DIR: OnceLock<PathBuf> = OnceLock::new();
    DIR.get_or_init(|| {
        let root = Path::new(env!("CARGO_TARGET_TMPDIR")).join("prepared");
        let _ = std::fs::remove_dir_all(&root);
        let e = root.join("estate");
        copy_tree(&fixtures().join("estate"), &e);
        std::fs::create_dir_all(e.join("keys")).unwrap();
        std::fs::create_dir_all(e.join("keystore")).unwrap();
        let key = |seed| format!("{KEY_BEGIN}\n{}\n{KEY_END}\n", fake_key_body(seed, 20));
        std::fs::write(e.join("keys/server.key"), key(1)).unwrap();
        let cert = std::fs::read_to_string(e.join("certs/ec-p256.pem")).unwrap();
        std::fs::write(e.join("keys/combined.pem"), format!("{cert}{}", key(2))).unwrap();
        std::fs::write(e.join("keystore/app.p12"), fake_key_body(3, 30)).unwrap();
        e
    })
    .clone()
}

fn run_scan() -> ScanResult {
    scan(&[estate()], &ScanOptions { collected_at: Some(COLLECTED.into()), ..Default::default() }).unwrap()
}

#[test]
fn no_private_key_is_committed_to_the_repository() {
    fn walk(dir: &Path, hits: &mut Vec<PathBuf>) {
        for e in std::fs::read_dir(dir).unwrap() {
            let p = e.unwrap().path();
            let name = p.file_name().unwrap().to_string_lossy().into_owned();
            if p.is_dir() {
                if name != "target" && name != ".git" {
                    walk(&p, hits);
                }
            } else if let Ok(bytes) = std::fs::read(&p) {
                let text = String::from_utf8_lossy(&bytes);
                let has_header = text.lines().any(|l| {
                    let l = l.trim();
                    l.starts_with("-----BEGIN ") && l.ends_with(concat!("PRIVATE", " KEY-----"))
                });
                let key_file = matches!(
                    p.extension().and_then(|x| x.to_str()),
                    Some("key" | "p12" | "pfx" | "jks" | "p8" | "keystore")
                );
                if has_header || key_file {
                    hits.push(p);
                }
            }
        }
    }
    let mut hits = Vec::new();
    walk(Path::new(env!("CARGO_MANIFEST_DIR")), &mut hits);
    assert!(hits.is_empty(), "private key material in the repository: {hits:#?}");
}

fn ctx(at: &str) -> EvalContext {
    EvalContext { at: Date::parse(at).unwrap(), system_class: "general".into(), exceptions: vec![] }
}

fn rel(o: &Observation) -> String {
    let p = o.path.as_str();
    p[p.find("estate/").map(|i| i + "estate/".len()).unwrap_or(0)..].to_string()
}

fn label(o: &Observation) -> String {
    if o.kind == ObservationKind::CollectFailed {
        return "collect-failed".into();
    }
    match &o.subject {
        Subject::Algorithm { seen, algorithm: Some(a), action, .. } => {
            let act = match action {
                Some(Action::Sign) => "sign",
                Some(Action::Verify) => "verify",
                Some(Action::Agree) => "agree",
                Some(Action::Generate) => "generate",
                other => panic!("unexpected action {other:?} for {seen}"),
            };
            format!("{a}/{act}")
        }
        Subject::Algorithm { seen, algorithm: None, .. } => format!("unresolved:{seen}"),
        Subject::Certificate { .. } => "certificate".into(),
        Subject::Protocol { version, .. } => format!("protocol:{version}"),
        Subject::KeyMaterial { material, .. } => format!("key:{material}"),
        Subject::Unreadable => "collect-failed".into(),
    }
}

#[test]
fn finds_every_planted_item_and_nothing_else() {
    let text = std::fs::read_to_string(fixtures().join("answer.toml")).unwrap();
    let doc: toml::Value = toml::from_str(&text).unwrap();
    let expected: BTreeSet<(String, u32, String)> = doc["rows"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| {
            let r = r.as_array().unwrap();
            (r[0].as_str().unwrap().to_string(), r[1].as_integer().unwrap() as u32, r[2].as_str().unwrap().to_string())
        })
        .collect();
    let got: BTreeSet<(String, u32, String)> =
        run_scan().observations.iter().map(|o| (rel(o), o.line.unwrap_or(0), label(o))).collect();

    let missed: Vec<_> = expected.difference(&got).collect();
    let extra: Vec<_> = got.difference(&expected).collect();
    assert!(missed.is_empty() && extra.is_empty(), "missed: {missed:#?}\nextra (false positives): {extra:#?}");
}

#[test]
fn decoys_are_not_reported() {
    for o in run_scan().observations {
        let p = rel(&o);
        assert!(
            !p.starts_with("docs/") && !p.starts_with("csr/") && p != "kube/app-config.yaml",
            "decoy reported: {p}"
        );
    }
}

#[test]
fn one_certificate_in_two_places_is_one_asset_with_its_locations() {
    let r = run_scan();
    let bundle = bundles::load("us-nist-ir8547").unwrap();
    let c = ctx("2026-12-08");
    let v = policy::evaluate(&r.observations, &bundle, &c);
    let doc = cbom::export(&r.collected_at, &r.observations, &v, &bundle, &c);
    let rsa: Vec<_> = doc["components"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|c| c["name"] == "CN=rsa.example.test")
        .collect();
    assert_eq!(rsa.len(), 1, "the RSA certificate must be one component");
    let locs: BTreeSet<String> = rsa[0]["evidence"]["occurrences"]
        .as_array()
        .unwrap()
        .iter()
        .map(|o| o["location"].as_str().unwrap().rsplit("estate/").next().unwrap().to_string())
        .collect();
    assert!(locs.contains("site-a/server.crt") && locs.contains("site-b/server.crt"), "{locs:?}");
}

#[test]
fn unreadable_sources_are_collect_failed_and_force_exit_30() {
    let r = run_scan();
    let failed: Vec<_> = r.observations.iter().filter(|o| o.kind == ObservationKind::CollectFailed).collect();
    assert_eq!(failed.len(), 1);
    assert!(failed[0].path.ends_with("certs/broken.pem"));
    let v = policy::evaluate(&r.observations, &bundles::load("us-nist-ir8547").unwrap(), &ctx("2026-12-08"));
    assert_eq!(exit_code(&v), exit::UNKNOWN);
}

#[test]
fn missing_root_is_reported_not_fatal() {
    let r = scan(&[estate().join("does-not-exist")], &ScanOptions::default()).unwrap();
    assert_eq!(r.observations.len(), 1);
    assert_eq!(r.observations[0].kind, ObservationKind::CollectFailed);
}

/// Base64 body lines of every private key in the estate.
fn secret_lines() -> Vec<String> {
    let mut out = Vec::new();
    for f in ["keys/server.key", "keys/combined.pem"] {
        let text = std::fs::read_to_string(estate().join(f)).unwrap();
        let mut in_key = false;
        for l in text.lines() {
            if l.starts_with("-----BEGIN") {
                in_key = l.contains("PRIVATE KEY");
                continue;
            }
            if l.starts_with("-----END") {
                in_key = false;
                continue;
            }
            if in_key && l.len() >= 16 {
                out.push(l.to_string());
            }
        }
    }
    assert!(!out.is_empty());
    out
}

#[test]
fn no_secret_material_in_any_output() {
    let r = run_scan();
    let bundle = bundles::load("us-nist-ir8547").unwrap();
    let c = ctx("2031-01-01");
    let v = policy::evaluate(&r.observations, &bundle, &c);
    let outputs = [
        serde_json::to_string(&r).unwrap(),
        serde_json::to_string(&v).unwrap(),
        cbom::export(&r.collected_at, &r.observations, &v, &bundle, &c).to_string(),
        report::markdown(&r.collected_at, &r.observations, &v, &bundle, &c),
    ];
    for line in secret_lines() {
        for out in &outputs {
            assert!(!out.contains(&line), "secret key material leaked into output");
        }
    }
    // Key files are recorded from their name: no digest means the file was not read.
    for o in &r.observations {
        if let Subject::KeyMaterial { .. } = o.subject {
            if o.path.ends_with(".key") || o.path.ends_with(".p12") {
                assert!(o.source_digest.is_none(), "{} was read", o.path);
            }
        }
    }
}

#[test]
fn same_input_gives_byte_identical_output() {
    let bundle = bundles::load("us-nist-ir8547").unwrap();
    let c = ctx("2031-01-01");
    let render = || {
        let r = run_scan();
        let v = policy::evaluate(&r.observations, &bundle, &c);
        (
            serde_json::to_string(&v).unwrap(),
            cbom::export(&r.collected_at, &r.observations, &v, &bundle, &c).to_string(),
            report::markdown(&r.collected_at, &r.observations, &v, &bundle, &c),
        )
    };
    assert_eq!(render(), render());
}

#[test]
fn rsa_moves_from_allowed_to_deprecated_across_2030_12_31() {
    let r = run_scan();
    let bundle = bundles::load("us-nist-ir8547").unwrap();
    let rsa_sign = r
        .observations
        .iter()
        .find(|o| {
            o.path.ends_with("certs/rsa2048-sha256.pem")
                && matches!(&o.subject, Subject::Algorithm { algorithm: Some(a), action: Some(Action::Sign), .. } if a == "RSA")
        })
        .unwrap()
        .clone();
    let before = &policy::evaluate(std::slice::from_ref(&rsa_sign), &bundle, &ctx("2030-12-31"))[0];
    let after = &policy::evaluate(std::slice::from_ref(&rsa_sign), &bundle, &ctx("2031-01-01"))[0];
    assert_eq!(before.result, VerdictResult::Allowed);
    assert_eq!(after.result, VerdictResult::Deprecated);
    assert!(after.cite.as_deref().unwrap().contains("NIST IR 8547"));
}

#[test]
fn cbom_validates_against_cyclonedx_1_7_schema() {
    struct LocalSchemas;
    impl jsonschema::Retrieve for LocalSchemas {
        fn retrieve(
            &self,
            uri: &jsonschema::Uri<String>,
        ) -> Result<serde_json::Value, Box<dyn std::error::Error + Send + Sync>> {
            let name = uri.as_str().rsplit('/').next().unwrap_or("").to_string();
            let path = fixtures().parent().unwrap().join("schema").join(&name);
            let text = std::fs::read_to_string(&path).map_err(|e| format!("{name}: {e}"))?;
            Ok(serde_json::from_str(&text)?)
        }
    }
    let schema: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(fixtures().parent().unwrap().join("schema/bom-1.7.schema.json")).unwrap())
            .unwrap();
    let validator = jsonschema::options().with_retriever(LocalSchemas).build(&schema).unwrap();

    let r = run_scan();
    let bundle = bundles::load("us-nist-ir8547").unwrap();
    let c = ctx("2031-01-01");
    let v = policy::evaluate(&r.observations, &bundle, &c);
    let doc = cbom::export(&r.collected_at, &r.observations, &v, &bundle, &c);
    let errors: Vec<String> = validator.iter_errors(&doc).map(|e| format!("{} at {}", e, e.instance_path())).collect();
    assert!(errors.is_empty(), "{errors:#?}");

    // The validator must reject a broken document, or the check above proves nothing.
    let mut broken = doc.clone();
    broken["components"][0]["cryptoProperties"]["assetType"] = serde_json::json!("not-an-asset-type");
    assert!(!validator.is_valid(&broken), "schema validation accepted an invalid assetType");
    let mut broken = doc.clone();
    broken["components"][0]["cryptoProperties"]["algorithmProperties"]["nistQuantumSecurityLevel"] = serde_json::json!(9);
    assert!(!validator.is_valid(&broken), "schema validation accepted nistQuantumSecurityLevel 9");
}

#[test]
fn exported_cbom_round_trips_through_judge() {
    let r = run_scan();
    let bundle = bundles::load("us-nist-ir8547").unwrap();
    let c = ctx("2031-01-01");
    let direct = policy::evaluate(&r.observations, &bundle, &c);
    let doc = cbom::export(&r.collected_at, &r.observations, &direct, &bundle, &c);
    let imported = cbom::import(&doc.to_string()).unwrap();
    let again = policy::evaluate(&imported, &bundle, &c);

    let summary = |obs: &[Observation], v: &[rust_pqc_transformer::Verdict]| -> BTreeSet<(String, u32, String, String)> {
        v.iter()
            .filter_map(|v| {
                let o = obs.iter().find(|o| o.id == v.observation)?;
                Some((rel(o), o.line.unwrap_or(0), label(o), v.result.as_str().to_string()))
            })
            .collect()
    };
    assert_eq!(summary(&r.observations, &direct), summary(&imported, &again));
    assert_eq!(exit_code(&direct), exit_code(&again), "re-judging must not lose a collection failure");
}

#[test]
fn every_builtin_bundle_judges_the_estate() {
    let r = run_scan();
    for (id, _) in bundles::BUILTIN {
        let b = bundles::load(id).unwrap();
        let c = EvalContext { at: Date::parse("2032-01-01").unwrap(), system_class: b.meta.default_class.clone(), exceptions: vec![] };
        let v = policy::evaluate(&r.observations, &b, &c);
        assert!(!v.is_empty(), "{id}");
        assert!(v.iter().all(|v| v.bundle.id == *id));
    }
}

#[test]
fn cnsa_rejects_ml_kem_768_hybrids_and_leaves_1024_hybrids_open() {
    let r = run_scan();
    let b = bundles::load("us-cnsa-2.0").unwrap();
    let v = policy::evaluate(&r.observations, &b, &EvalContext { at: Date::parse("2026-12-08").unwrap(), system_class: "nss".into(), exceptions: vec![] });
    let verdict_for = |alg: &str| {
        let o = r
            .observations
            .iter()
            .find(|o| matches!(&o.subject, Subject::Algorithm { algorithm: Some(a), .. } if a == alg))
            .unwrap();
        v.iter().find(|v| v.observation == o.id).unwrap().result
    };
    assert_eq!(verdict_for("X25519MLKEM768"), VerdictResult::Disallowed);
    assert_eq!(verdict_for("SecP384r1MLKEM1024"), VerdictResult::Unknown);
    assert_eq!(verdict_for("ML-DSA-65"), VerdictResult::Disallowed);
}
