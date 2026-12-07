//! `rmt` CLI 안전 규칙 시험 (`--features cli` 일 때만).
#![cfg(feature = "cli")]

use std::path::{Path, PathBuf};
use std::process::Command;

fn rmt() -> Command {
    Command::new(env!("CARGO_BIN_EXE_rmt"))
}

/// 시험마다 대상 폴더 아래에 새 작업 폴더를 만든다 (사용자 파일과 섞이지 않게).
fn workdir(name: &str) -> PathBuf {
    let d = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("cli-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn write(p: &Path, s: &str) {
    std::fs::create_dir_all(p.parent().unwrap()).unwrap();
    std::fs::write(p, s).unwrap();
}

#[test]
fn batch_refuses_colliding_outputs_and_writes_nothing() {
    let d = workdir("collide");
    write(&d.join("in/report.md"), "# A\n");
    write(&d.join("in/report.html"), "<html><body><p>B</p></body></html>");
    let out = rmt().args(["batch"]).arg(d.join("in")).arg("-o").arg(d.join("out")).output().unwrap();
    assert!(!out.status.success());
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(err.contains("both map to"), "{err}");
    assert!(!d.join("out/report.md").exists(), "nothing written on plan failure");

    let ok = rmt().args(["batch", "--keep-ext"]).arg(d.join("in")).arg("-o").arg(d.join("out")).output().unwrap();
    assert!(ok.status.success(), "{}", String::from_utf8_lossy(&ok.stderr));
    assert!(d.join("out/report.md.md").exists() && d.join("out/report.html.md").exists());
}

#[test]
fn batch_protects_existing_files_and_inputs() {
    let d = workdir("protect");
    write(&d.join("in/a.html"), "<p>new</p>");
    write(&d.join("out/a.md"), "KEEP ME");
    let out = rmt().args(["batch"]).arg(d.join("in")).arg("-o").arg(d.join("out")).output().unwrap();
    assert!(!out.status.success());
    assert_eq!(std::fs::read_to_string(d.join("out/a.md")).unwrap(), "KEEP ME");

    let ow = rmt().args(["batch", "--overwrite"]).arg(d.join("in")).arg("-o").arg(d.join("out")).output().unwrap();
    assert!(ow.status.success());
    assert!(std::fs::read_to_string(d.join("out/a.md")).unwrap().contains("new"));

    // 입력과 출력이 같은 폴더: 원본 .md 는 --overwrite 로도 덮지 않는다.
    write(&d.join("same/doc.md"), "# original\n");
    let same = rmt().args(["batch", "--overwrite"]).arg(d.join("same")).arg("-o").arg(d.join("same")).output().unwrap();
    assert!(!same.status.success());
    assert!(String::from_utf8_lossy(&same.stderr).contains("would overwrite an input file"));
    assert_eq!(std::fs::read_to_string(d.join("same/doc.md")).unwrap(), "# original\n");
}

#[test]
fn convert_refuses_output_equal_to_input_and_reports_diagnostics() {
    let d = workdir("convert");
    let f = d.join("x.html");
    write(&f, "<p>a<span hidden>b</span></p>");
    let same = rmt().arg("convert").arg(&f).arg("-o").arg(&f).output().unwrap();
    assert!(!same.status.success());
    let out = rmt().arg("convert").arg(&f).output().unwrap();
    assert!(out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("html.hidden_removed"));
    assert!(String::from_utf8_lossy(&out.stdout).contains("\na\n"));
}

#[test]
fn chunk_rejects_bad_config() {
    let d = workdir("chunk");
    let f = d.join("x.md");
    write(&f, "# t\n\nbody\n");
    let out = rmt().arg("chunk").arg(&f).args(["--max-tokens", "8", "--overlap", "8"]).output().unwrap();
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("overlap_tokens"));
    let ok = rmt().arg("chunk").arg(&f).args(["--max-tokens", "16", "--overlap", "0", "--heading-context"]).output().unwrap();
    assert!(ok.status.success());
    let line = String::from_utf8_lossy(&ok.stdout).lines().next().unwrap().to_string();
    let v: serde_json::Value = serde_json::from_str(&line).unwrap();
    assert_eq!(v["index"], 0);
    assert!(v["embedding_text"].as_str().unwrap().starts_with("t\n\n"));
}
