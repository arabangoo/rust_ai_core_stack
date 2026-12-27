//! 측정 결과를 다음 실행까지 남기는 작은 텍스트 파일.
//!
//! 저장은 실패해도 계산에 지장이 없으므로 오류를 무시한다.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

pub(crate) fn default_dir() -> Option<PathBuf> {
    let var = |k: &str| {
        std::env::var_os(k)
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
    };
    if let Some(dir) = var("ACE_CACHE_DIR") {
        return Some(dir);
    }
    let base = if cfg!(windows) {
        var("LOCALAPPDATA")
    } else if cfg!(target_os = "macos") {
        var("HOME").map(|h| h.join("Library/Caches"))
    } else {
        var("XDG_CACHE_HOME").or_else(|| var("HOME").map(|h| h.join(".cache")))
    };
    base.map(|b| b.join("rust_adaptive_compute_engine"))
}

/// `이름<탭>값` 줄을 읽는다. 깨진 줄은 건너뛴다.
pub(crate) fn read(path: &Path) -> BTreeMap<String, String> {
    std::fs::read_to_string(path)
        .unwrap_or_default()
        .lines()
        .filter_map(|l| l.split_once('\t'))
        .map(|(k, v)| (k.to_owned(), v.to_owned()))
        .collect()
}

/// 파일에 `changes`를 합친다. 다른 프로세스가 반쯤 쓴 파일을 읽지 않도록 새 파일로 쓴 뒤 바꾼다.
pub(crate) fn merge(path: &Path, changes: &BTreeMap<String, String>) {
    let mut all = read(path);
    all.extend(changes.iter().map(|(k, v)| (k.clone(), v.clone())));
    let text: String = all.iter().map(|(k, v)| format!("{k}\t{v}\n")).collect();
    let _ = path.parent().map(std::fs::create_dir_all);
    let temp = path.with_extension(format!("{}.tmp", std::process::id()));
    if std::fs::write(&temp, text).is_err() || std::fs::rename(&temp, path).is_err() {
        let _ = std::fs::remove_file(&temp);
    }
}

/// 한 줄 값에 넣을 수 있게 줄바꿈과 탭을 없앤다.
pub(crate) fn line(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

pub(crate) fn now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}
