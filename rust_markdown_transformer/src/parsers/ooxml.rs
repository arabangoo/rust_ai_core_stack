//! OOXML/OWPML(ZIP + XML) 패키지 접근 — docx·pptx·hwpx 공통.
//!
//! 0.1 은 모든 엔트리를 한 번에 메모리로 풀었다. 지금은 **필요한 파트만 그때 읽고**, 읽는 동안
//! 실제 바이트를 세어 [`Limits`](crate::Limits) 의 엔트리 수·엔트리 크기·전체 해제량 상한을 적용한다
//! (헤더의 선언 크기는 믿지 않는다). `extract()` 를 쓰지 않으므로 심볼릭 링크 엔트리를 디스크에 풀지 않는다.

// 공용 도우미라 켜진 포맷 조합에 따라 일부가 쓰이지 않는다.
#![allow(dead_code)]

use std::collections::HashMap;
use std::io::{Cursor, Read};

use crate::error::ParseError;
use crate::options::Limits;

/// 관계(`.rels`) 한 줄.
#[derive(Debug, Clone)]
pub(crate) struct Rel {
    pub target: String,
    pub external: bool,
}

/// 열어 둔 ZIP 패키지.
pub(crate) struct ZipPackage {
    zip: zip::ZipArchive<Cursor<Vec<u8>>>,
    /// 정규화한 이름(앞 `/` 제거, `\` → `/`) → 엔트리 인덱스.
    index: HashMap<String, usize>,
    names: Vec<String>,
    limits: Limits,
    total_read: u64,
    fmt: &'static str,
}

impl ZipPackage {
    pub fn open(data: Vec<u8>, fmt: &'static str, limits: Limits) -> Result<Self, ParseError> {
        let zip = zip::ZipArchive::new(Cursor::new(data))
            .map_err(|e| ParseError::container(fmt, format!("zip open: {e}")))?;
        if zip.len() > limits.max_archive_entries {
            return Err(ParseError::limit(
                fmt,
                format!("{} zip entries > max_archive_entries {}", zip.len(), limits.max_archive_entries),
            ));
        }
        let raw: Vec<String> = zip.file_names().filter_map(Result::ok).map(|n| n.to_string()).collect();
        let mut index = HashMap::new();
        let mut names = Vec::new();
        for n in raw {
            // 인덱스는 원래 이름으로 다시 찾는다 (이름 목록 순서에 기대지 않는다).
            let Some(i) = zip.index_for_name(&n) else { continue };
            let norm = normalize(&n);
            if !index.contains_key(&norm) {
                index.insert(norm.clone(), i);
                names.push(norm);
            }
        }
        names.sort();
        Ok(ZipPackage { zip, index, names, limits, total_read: 0, fmt })
    }

    pub fn has(&self, name: &str) -> bool {
        self.index.contains_key(&normalize(name))
    }

    /// 엔트리 바이트 (없으면 `None`). 상한을 넘으면 오류.
    pub fn read(&mut self, name: &str) -> Result<Option<Vec<u8>>, ParseError> {
        let Some(&i) = self.index.get(&normalize(name)) else { return Ok(None) };
        let fmt = self.fmt;
        let mut f = self
            .zip
            .by_index(i)
            .map_err(|e| ParseError::container(fmt, format!("zip entry {name}: {e}")))?;
        if !f.is_file() {
            return Ok(None);
        }
        let cap = self.limits.max_entry_bytes;
        let mut buf = Vec::new();
        (&mut f)
            .take(cap.saturating_add(1))
            .read_to_end(&mut buf)
            .map_err(|e| ParseError::container(fmt, format!("read {name}: {e}")))?;
        if buf.len() as u64 > cap {
            return Err(ParseError::limit(fmt, format!("entry {name} expands beyond max_entry_bytes {cap}")));
        }
        self.total_read += buf.len() as u64;
        if self.total_read > self.limits.max_total_uncompressed_bytes {
            return Err(ParseError::limit(
                fmt,
                format!(
                    "uncompressed total exceeds max_total_uncompressed_bytes {}",
                    self.limits.max_total_uncompressed_bytes
                ),
            ));
        }
        Ok(Some(buf))
    }

    /// 엔트리를 문자열로 (UTF-8, UTF-8 BOM, UTF-16 BOM 지원).
    pub fn read_str(&mut self, name: &str) -> Result<Option<String>, ParseError> {
        let Some(bytes) = self.read(name)? else { return Ok(None) };
        decode_xml_bytes(&bytes, self.fmt, name).map(Some)
    }

    /// `prefix` 로 시작하고 `suffix` 로 끝나는 엔트리 이름들 (자연 정렬: slide2 < slide10).
    pub fn names_matching(&self, prefix: &str, suffix: &str) -> Vec<String> {
        let mut v: Vec<String> =
            self.names.iter().filter(|n| n.starts_with(prefix) && n.ends_with(suffix)).cloned().collect();
        v.sort_by(|a, b| natural_cmp(a, b));
        v
    }

    /// 경로 해석: 정확히 있으면 그것, 아니면 `/{suffix}` 로 끝나는 엔트리 중 가장 짧고 사전순으로 앞선 것.
    /// (HashMap 순회 순서에 기대지 않는 결정적 규칙)
    pub fn resolve_suffix(&self, path: &str) -> Option<String> {
        let p = normalize(path);
        if self.index.contains_key(&p) {
            return Some(p);
        }
        let needle = format!("/{p}");
        let mut c: Vec<&String> = self.names.iter().filter(|n| n.ends_with(&needle)).collect();
        c.sort_by(|a, b| a.len().cmp(&b.len()).then(a.cmp(b)));
        c.first().map(|s| s.to_string())
    }

    /// 파트의 관계 파일(`dir/_rels/file.rels`) → Id → [`Rel`]. 대상 경로는 패키지 절대 경로로 해석.
    pub fn rels_for(&mut self, part: &str, max_depth: usize) -> Result<HashMap<String, Rel>, ParseError> {
        use super::xml::{Ev, XmlReader};
        let (dir, file) = match part.rsplit_once('/') {
            Some((d, f)) => (d, f),
            None => ("", part),
        };
        let rels_path = if dir.is_empty() { format!("_rels/{file}.rels") } else { format!("{dir}/_rels/{file}.rels") };
        let mut map = HashMap::new();
        let Some(xml) = self.read_str(&rels_path)? else { return Ok(map) };
        let mut r = XmlReader::new(&xml, self.fmt, max_depth);
        loop {
            match r.next()? {
                Ev::Eof => break,
                Ev::Start(t) | Ev::Empty(t) if t.local == "Relationship" => {
                    let (Some(id), Some(target)) = (t.attr("Id"), t.attr("Target")) else { continue };
                    let external = t.attr("TargetMode") == Some("External");
                    let target = if external { target.to_string() } else { resolve_relative(dir, target) };
                    map.insert(id.to_string(), Rel { target, external });
                }
                _ => {}
            }
        }
        Ok(map)
    }
}

fn normalize(name: &str) -> String {
    name.replace('\\', "/").trim_start_matches('/').to_string()
}

/// XML 파트 바이트 → 문자열. BOM 으로 UTF-16 을 가르고, 그 밖에는 UTF-8 로 본다.
pub(crate) fn decode_xml_bytes(bytes: &[u8], fmt: &'static str, name: &str) -> Result<String, ParseError> {
    if bytes.len() >= 2 && (bytes[..2] == [0xFF, 0xFE] || bytes[..2] == [0xFE, 0xFF]) {
        let le = bytes[0] == 0xFF;
        let u16s: Vec<u16> = bytes[2..]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| if le { u16::from_le_bytes(*c) } else { u16::from_be_bytes(*c) })
            .collect();
        return String::from_utf16(&u16s).map_err(|e| ParseError::encoding(fmt, format!("{name}: {e}")));
    }
    let s = std::str::from_utf8(bytes).map_err(|e| ParseError::encoding(fmt, format!("{name}: {e}")))?;
    Ok(s.strip_prefix('\u{feff}').unwrap_or(s).to_string())
}

/// `.rels` 의 상대 Target 을 패키지 절대 파트 경로로 해석 (`..`/`.`/선두 `/` 처리).
pub(crate) fn resolve_relative(base_dir: &str, target: &str) -> String {
    if let Some(stripped) = target.strip_prefix('/') {
        return stripped.to_string();
    }
    let mut parts: Vec<&str> = if base_dir.is_empty() { Vec::new() } else { base_dir.split('/').collect() };
    for seg in target.split('/') {
        match seg {
            "" | "." => {}
            ".." => {
                parts.pop();
            }
            s => parts.push(s),
        }
    }
    parts.join("/")
}

/// 숫자 구간을 수치로 비교하는 자연 정렬 (slide2 < slide10).
pub(crate) fn natural_cmp(a: &str, b: &str) -> std::cmp::Ordering {
    let mut ai = a.chars().peekable();
    let mut bi = b.chars().peekable();
    loop {
        match (ai.peek().copied(), bi.peek().copied()) {
            (None, None) => return std::cmp::Ordering::Equal,
            (None, Some(_)) => return std::cmp::Ordering::Less,
            (Some(_), None) => return std::cmp::Ordering::Greater,
            (Some(ca), Some(cb)) => {
                if ca.is_ascii_digit() && cb.is_ascii_digit() {
                    let na = take_number(&mut ai);
                    let nb = take_number(&mut bi);
                    match na.cmp(&nb) {
                        std::cmp::Ordering::Equal => continue,
                        ord => return ord,
                    }
                } else {
                    match ca.cmp(&cb) {
                        std::cmp::Ordering::Equal => {
                            ai.next();
                            bi.next();
                        }
                        ord => return ord,
                    }
                }
            }
        }
    }
}

fn take_number(it: &mut std::iter::Peekable<std::str::Chars>) -> u64 {
    let mut n: u64 = 0;
    while let Some(c) = it.peek().copied() {
        if c.is_ascii_digit() {
            n = n.saturating_mul(10).saturating_add((c as u8 - b'0') as u64);
            it.next();
        } else {
            break;
        }
    }
    n
}

/// 이미지 엔트리 → [`ImageData`](crate::ir::ImageData). 옵션에 따라 base64 로 읽거나 경로만 남긴다.
/// 상한(수·크기)을 넘은 이미지는 경로 참조로 남기고 진단 문자열을 돌려준다.
pub(crate) struct ImageLoader {
    pub extract: bool,
    pub count: usize,
    pub skipped: Vec<String>,
}

impl ImageLoader {
    pub fn new(extract: bool) -> Self {
        ImageLoader { extract, count: 0, skipped: Vec::new() }
    }

    pub fn load(&mut self, pkg: &mut ZipPackage, path: &str) -> Result<Option<crate::ir::ImageData>, ParseError> {
        use crate::ir::ImageData;
        let Some(path) = pkg.resolve_suffix(path) else { return Ok(None) };
        let mime = super::media::mime_from_path(&path);
        if !self.extract {
            return Ok(Some(ImageData::Path(path)));
        }
        if self.count >= pkg.limits.max_images {
            self.skipped.push(format!("{path} (max_images {})", pkg.limits.max_images));
            return Ok(Some(ImageData::Path(path)));
        }
        let size = pkg.index.get(&path).and_then(|&i| pkg.zip.by_index(i).ok().map(|f| f.size())).unwrap_or(0);
        if size > pkg.limits.max_image_bytes {
            self.skipped.push(format!("{path} ({size} bytes > max_image_bytes)"));
            return Ok(Some(ImageData::Path(path)));
        }
        let Some(bytes) = pkg.read(&path)? else { return Ok(None) };
        if bytes.len() as u64 > pkg.limits.max_image_bytes {
            self.skipped.push(format!("{path} ({} bytes > max_image_bytes)", bytes.len()));
            return Ok(Some(ImageData::Path(path)));
        }
        self.count += 1;
        let mime = if mime == "application/octet-stream" { super::media::sniff_image_mime(&bytes) } else { mime };
        Ok(Some(ImageData::Base64 { mime: mime.to_string(), data: super::media::base64_encode(&bytes) }))
    }

    /// 상한 때문에 건너뛴 이미지가 있으면 진단으로 남긴다.
    pub fn report(&self, doc: &mut crate::ir::Document) {
        if !self.skipped.is_empty() {
            doc.diagnose(
                "image.limit_skipped",
                format!("{} image(s) kept as path references only: {}", self.skipped.len(), self.skipped.join(", ")),
                None,
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::decode_xml_bytes;

    #[test]
    fn utf16_parts_with_bom() {
        let le = [0xFF, 0xFE, b'<', 0, 0x00, 0xAC, b'>', 0];
        assert_eq!(decode_xml_bytes(&le, "t", "x").unwrap(), "<가>");
        let be = [0xFE, 0xFF, 0, b'a', 0xAC, 0x00];
        assert_eq!(decode_xml_bytes(&be, "t", "x").unwrap(), "a가");
        let utf8 = "\u{feff}<a/>".as_bytes();
        assert_eq!(decode_xml_bytes(utf8, "t", "x").unwrap(), "<a/>");
    }
}
