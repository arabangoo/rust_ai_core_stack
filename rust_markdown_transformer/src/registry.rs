//! 플러그인 트레이트 + 런타임 레지스트리 — README §4, §6.
//!
//! 새 포맷을 추가하려면 [`FormatParser`] 하나만 구현해 [`ParserRegistry::register`] 로 끼우면 된다.
//! 코어(IR/렌더러/청커)는 전혀 건드리지 않는다.
//!
//! 디스패치 규칙:
//! 1. 입력 전체를 [`Limits::max_input_bytes`](crate::Limits) 안에서 한 번만 읽는다.
//! 2. ZIP 컨테이너면 내부 구조(`word/document.xml`, `ppt/presentation.xml`, `xl/workbook.xml`,
//!    HWPX `mimetype`)로 실제 형식을 판별하고, 확장자와 다르면 **내용을 따르고** 진단을 남긴다.
//! 3. 그 밖에는 확장자 → 매직 바이트 순.
//! 4. 파서 패닉은 격리해 [`ParseError::Internal`] 로 바꾼다.

use std::io::{Cursor, Read};
use std::path::Path;

use crate::error::{ConvertError, ParseError};
use crate::ir::Document;
use crate::options::ParseOptions;
use crate::renderer::{MarkdownRenderer, RenderOptions};

/// 하나의 문서 포맷을 IR 로 변환하는 플러그인.
///
/// 서드파티 파서는 `parse` 만 구현하면 된다. 내장 파서는 소유 버퍼를 받는 [`parse_owned`]
/// 를 구현해 입력 복사를 피하고 [`ParseOptions`] 의 상한을 적용한다.
///
/// [`parse_owned`]: FormatParser::parse_owned
pub trait FormatParser: Send + Sync {
    /// 이 파서가 처리하는 확장자 목록 (소문자, 점 없이 — 예: `["docx"]`).
    fn supported_extensions(&self) -> &[&str];

    /// 매직 바이트 기반 식별 (확장자 없음 / 위조 대비). ZIP 계열은 레지스트리가 내부 구조로 판별하므로
    /// 여기서 ZIP 시그니처를 주장하지 않는다.
    fn can_parse_bytes(&self, header: &[u8]) -> bool;

    /// 사람이 읽는 파서 이름 (로그/디버깅용).
    fn name(&self) -> &'static str;

    /// 스트리밍 입력 → IR.
    fn parse(&self, input: &mut dyn Read, filename: &str) -> Result<Document, ParseError>;

    /// 옵션을 받는 변환. 기본 구현은 옵션을 무시하고 [`parse`](FormatParser::parse) 를 부른다.
    fn parse_with(
        &self,
        input: &mut dyn Read,
        filename: &str,
        _opts: &ParseOptions,
    ) -> Result<Document, ParseError> {
        self.parse(input, filename)
    }

    /// 이미 메모리에 있는 입력(소유권 이전) → IR. 레지스트리는 항상 이것을 부른다.
    fn parse_owned(
        &self,
        data: Vec<u8>,
        filename: &str,
        opts: &ParseOptions,
    ) -> Result<Document, ParseError> {
        self.parse_with(&mut Cursor::new(data), filename, opts)
    }
}

/// 등록된 파서들을 보관하고 입력을 적절한 파서로 디스패치하는 레지스트리.
#[derive(Default)]
pub struct ParserRegistry {
    parsers: Vec<Box<dyn FormatParser>>,
    options: ParseOptions,
}

impl ParserRegistry {
    /// 빈 레지스트리.
    pub fn empty() -> Self {
        ParserRegistry { parsers: Vec::new(), options: ParseOptions::default() }
    }

    /// 활성화된 feature 의 기본 파서들을 모두 등록한 레지스트리 (기본 옵션).
    pub fn with_defaults() -> Self {
        Self::with_options(ParseOptions::default())
    }

    /// 옵션(상한 등)을 지정한 기본 레지스트리.
    pub fn with_options(options: ParseOptions) -> Self {
        #[allow(unused_mut)] // 포맷 기능을 하나도 켜지 않은 빌드
        let mut r = ParserRegistry { parsers: Vec::new(), options };
        #[cfg(feature = "docx")]
        r.register(Box::new(crate::parsers::DocxParser));
        #[cfg(feature = "pptx")]
        r.register(Box::new(crate::parsers::PptxParser));
        #[cfg(feature = "xlsx")]
        r.register(Box::new(crate::parsers::XlsxParser));
        #[cfg(feature = "hwpx")]
        r.register(Box::new(crate::parsers::HwpxParser));
        #[cfg(feature = "pdf")]
        r.register(Box::new(crate::parsers::PdfParser));
        #[cfg(feature = "html")]
        r.register(Box::new(crate::parsers::HtmlParser));
        #[cfg(feature = "markdown")]
        r.register(Box::new(crate::parsers::MarkdownParser));
        r
    }

    /// 현재 옵션.
    pub fn options(&self) -> &ParseOptions {
        &self.options
    }

    /// 옵션 교체.
    pub fn set_options(&mut self, options: ParseOptions) {
        self.options = options;
    }

    /// 서드파티/커스텀 파서 등록.
    pub fn register(&mut self, parser: Box<dyn FormatParser>) {
        self.parsers.push(parser);
    }

    /// 등록된 파서 이름 목록.
    pub fn parser_names(&self) -> Vec<&'static str> {
        self.parsers.iter().map(|p| p.name()).collect()
    }

    /// 확장자/내용으로 이 입력을 처리할 수 있는지 여부 (파일 전체를 읽지 않는다).
    pub fn is_supported(&self, path: &Path) -> bool {
        let ext = extension_of(path);
        if self.find_by_ext(&ext).is_some() {
            return true;
        }
        let Ok(mut f) = std::fs::File::open(path) else { return false };
        let mut header = [0u8; 512];
        let n = read_up_to(&mut f, &mut header);
        if is_zip(&header[..n]) {
            // ZIP 은 중앙 디렉터리만 읽어 판별한다.
            return std::fs::File::open(path)
                .ok()
                .and_then(|f| sniff_zip_reader(f))
                .and_then(|e| self.find_by_ext(e))
                .is_some();
        }
        self.find_by_magic(&header[..n]).is_some()
    }

    /// 파일 경로 → IR.
    pub fn parse_to_ir(&self, path: &Path) -> Result<Document, ConvertError> {
        let filename = path.file_name().and_then(|n| n.to_str()).unwrap_or("").to_string();
        let meta = std::fs::metadata(path)?;
        let max = self.options.limits.max_input_bytes;
        if meta.len() > max {
            return Err(ParseError::limit("input", format!("{} bytes > max_input_bytes {max}", meta.len())).into());
        }
        let file = std::fs::File::open(path)?;
        let data = read_limited(file, max)?;
        self.dispatch(data, &filename, Some(&extension_of(path)))
    }

    /// 파일 경로 → Markdown 문자열.
    pub fn convert_to_markdown(&self, path: &Path) -> Result<String, ConvertError> {
        let doc = self.parse_to_ir(path)?;
        Ok(MarkdownRenderer::render(&doc))
    }

    /// 파일 경로 → Markdown 문자열 (렌더 옵션 지정).
    pub fn convert_to_markdown_with(&self, path: &Path, opts: &RenderOptions) -> Result<String, ConvertError> {
        let doc = self.parse_to_ir(path)?;
        Ok(MarkdownRenderer::render_with(&doc, opts))
    }

    /// 임의 reader → IR. 확장자를 모를 때 `ext_hint` (예: stdin 파이프 `--from pdf`) 를 준다.
    pub fn parse_reader(
        &self,
        reader: &mut dyn Read,
        filename: &str,
        ext_hint: Option<&str>,
    ) -> Result<Document, ConvertError> {
        let data = read_limited(reader, self.options.limits.max_input_bytes)?;
        self.parse_bytes(data, filename, ext_hint)
    }

    /// 메모리의 바이트 → IR (업로드 처리용, 파일을 쓰지 않는다).
    pub fn parse_bytes(
        &self,
        data: Vec<u8>,
        filename: &str,
        ext_hint: Option<&str>,
    ) -> Result<Document, ConvertError> {
        let max = self.options.limits.max_input_bytes;
        if data.len() as u64 > max {
            return Err(ParseError::limit("input", format!("{} bytes > max_input_bytes {max}", data.len())).into());
        }
        let hint = ext_hint
            .map(|e| e.trim_start_matches('.').to_ascii_lowercase())
            .or_else(|| Some(extension_of(Path::new(filename))).filter(|e| !e.is_empty()));
        self.dispatch(data, filename, hint.as_deref())
    }

    fn dispatch(&self, data: Vec<u8>, filename: &str, ext: Option<&str>) -> Result<Document, ConvertError> {
        let ext = ext.unwrap_or("");
        let mut mismatch: Option<(String, &'static str)> = None;
        let parser = if is_zip(&data) {
            match sniff_zip_reader(Cursor::new(&data[..])) {
                Some(kind) => {
                    if !ext.is_empty() && self.find_by_ext(ext).is_some() && !same_family(ext, kind) {
                        mismatch = Some((ext.to_string(), kind));
                    }
                    self.find_by_ext(kind).or_else(|| self.find_by_ext(ext))
                }
                None => self.find_by_ext(ext),
            }
        } else {
            self.find_by_ext(ext).or_else(|| self.find_by_magic(&data[..data.len().min(1024)]))
        };
        let parser = parser.ok_or_else(|| ConvertError::UnsupportedFormat(ext.to_string()))?;
        let opts = &self.options;
        let name = parser.name();
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            parser.parse_owned(data, filename, opts)
        }));
        let mut doc = match res {
            Ok(r) => r?,
            Err(p) => {
                let msg = p
                    .downcast_ref::<&str>()
                    .map(|s| s.to_string())
                    .or_else(|| p.downcast_ref::<String>().cloned())
                    .unwrap_or_else(|| "panic".to_string());
                return Err(ParseError::Internal { format: name, detail: msg }.into());
            }
        };
        if let Some((ext, kind)) = mismatch {
            doc.diagnose(
                "input.extension_mismatch",
                format!("file extension is .{ext} but the container is {kind}; parsed as {kind}"),
                None,
            );
        }
        Ok(doc)
    }

    fn find_by_ext(&self, ext: &str) -> Option<&dyn FormatParser> {
        if ext.is_empty() {
            return None;
        }
        self.parsers
            .iter()
            .find(|p| p.supported_extensions().contains(&ext))
            .map(|b| b.as_ref())
    }

    fn find_by_magic(&self, header: &[u8]) -> Option<&dyn FormatParser> {
        self.parsers.iter().find(|p| p.can_parse_bytes(header)).map(|b| b.as_ref())
    }
}

fn same_family(ext: &str, kind: &str) -> bool {
    ext == kind
        || matches!((ext, kind), ("xlsm", "xlsx") | ("xlsx", "xlsm") | ("docm", "docx") | ("pptm", "pptx"))
}

fn is_zip(data: &[u8]) -> bool {
    data.starts_with(b"PK\x03\x04") || data.starts_with(b"PK\x05\x06")
}

/// ZIP 중앙 디렉터리의 이름 목록으로 문서 형식을 판별한다. 판별 불가면 `None`
/// (일반 ZIP 을 문서로 오인하지 않는다).
#[cfg(any(feature = "docx", feature = "pptx", feature = "hwpx"))]
fn sniff_zip_reader<R: Read + std::io::Seek>(reader: R) -> Option<&'static str> {
    let mut zip = zip::ZipArchive::new(reader).ok()?;
    let names: Vec<String> = zip.file_names().filter_map(Result::ok).map(|n| n.to_string()).collect();
    let has = |n: &str| names.iter().any(|x| x.trim_start_matches('/') == n);
    let has_prefix = |p: &str| names.iter().any(|x| x.trim_start_matches('/').starts_with(p));

    if has("mimetype") {
        if let Ok(mut f) = zip.by_name("mimetype") {
            let mut buf = Vec::new();
            let _ = (&mut f).take(128).read_to_end(&mut buf);
            let m = String::from_utf8_lossy(&buf);
            let m = m.trim();
            if m == "application/hwp+zip" {
                return Some("hwpx");
            }
            if m == "application/vnd.oasis.opendocument.spreadsheet" {
                return Some("ods");
            }
        }
    }
    if has("word/document.xml") {
        return Some("docx");
    }
    if has("ppt/presentation.xml") || has_prefix("ppt/slides/") {
        return Some("pptx");
    }
    if has("xl/workbook.xml") {
        return Some("xlsx");
    }
    if has("xl/workbook.bin") {
        return Some("xlsb");
    }
    if has("Contents/header.xml") || has_prefix("Contents/section") {
        return Some("hwpx");
    }
    None
}

#[cfg(not(any(feature = "docx", feature = "pptx", feature = "hwpx")))]
fn sniff_zip_reader<R: Read + std::io::Seek>(_reader: R) -> Option<&'static str> {
    None
}

fn read_up_to(r: &mut dyn Read, buf: &mut [u8]) -> usize {
    let mut n = 0;
    while n < buf.len() {
        match r.read(&mut buf[n..]) {
            Ok(0) | Err(_) => break,
            Ok(k) => n += k,
        }
    }
    n
}

/// `max` 바이트를 넘으면 실제로 읽은 양 기준으로 거부한다.
fn read_limited<R: Read>(reader: R, max: u64) -> Result<Vec<u8>, ConvertError> {
    let mut buf = Vec::new();
    reader.take(max.saturating_add(1)).read_to_end(&mut buf)?;
    if buf.len() as u64 > max {
        return Err(ParseError::limit("input", format!("input exceeds max_input_bytes {max}")).into());
    }
    Ok(buf)
}

/// 경로에서 소문자 확장자 추출 (점 제외).
fn extension_of(path: &Path) -> String {
    path.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase()
}
