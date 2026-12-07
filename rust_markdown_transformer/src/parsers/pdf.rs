//! PDF 파서 — README §7 (기본 빌드: pure Rust, zero FFI).
//!
//! - 텍스트: `pdf-extract`(lopdf 기반) 의 글자 콜백으로 좌표·크기·유니코드를 모으고(한글 CID/ToUnicode 포함)
//!   [`super::pdf_layout`] 이 읽기 순서·헤딩·표·머리글을 복원한다. 페이지마다 따로 돌려 한 쪽이 깨져도
//!   나머지는 변환하고, 깨진 쪽은 진단에 남긴다.
//! - 페이지: 빈 쪽을 포함해 쪽마다 `PageBreak` 하나 → 청크의 `page_start`/`page_end` 가 실제 쪽 번호다.
//! - 이미지: 그 쪽 글 뒤에 둔다 (DCT=JPEG, JPX=JPEG2000 만 원본 그대로. 나머지 필터는 세고 건너뛴다).
//! - 메타데이터: /Info Title·Author·CreationDate, 카탈로그 /Lang, 목차(/Outlines)는 헤딩 수준에 쓴다.
//! - 암호: 빈 사용자 암호로 열리는 문서만 연다. 그 밖에는 `Unsupported`.
//! - 텍스트 층이 없는 쪽(스캔)은 `pdf.no_text` 진단을 남긴다 (OCR 은 이 크레이트 범위 밖).
//!
//! 알고리즘은 ISO 32000-1 텍스트 모델과 공개 논문 기반 clean-room 이다 (poppler/MuPDF 미열람).

use std::io::Read;

use crate::error::ParseError;
use crate::ir::*;
use crate::options::ParseOptions;
use crate::registry::FormatParser;

const FMT: &str = "pdf";

pub struct PdfParser;

impl FormatParser for PdfParser {
    fn supported_extensions(&self) -> &[&str] {
        &["pdf"]
    }

    fn name(&self) -> &'static str {
        "pdf"
    }

    fn can_parse_bytes(&self, header: &[u8]) -> bool {
        // 앞쪽 1KB 안의 "%PDF-" (앞에 잡바이트가 붙은 PDF 도 리더들은 연다).
        header.windows(5).take(1024).any(|w| w == b"%PDF-")
    }

    fn parse(&self, input: &mut dyn Read, filename: &str) -> Result<Document, ParseError> {
        self.parse_with(input, filename, &ParseOptions::default())
    }

    fn parse_with(&self, input: &mut dyn Read, filename: &str, opts: &ParseOptions) -> Result<Document, ParseError> {
        let data = super::read_all(input, opts.limits.max_input_bytes, FMT)?;
        self.parse_owned(data, filename, opts)
    }

    fn parse_owned(&self, data: Vec<u8>, filename: &str, opts: &ParseOptions) -> Result<Document, ParseError> {
        let loaded = std::panic::catch_unwind(|| lopdf::Document::load_mem(&data))
            .map_err(|_| ParseError::Internal { format: FMT, detail: "lopdf panicked while loading".into() })?;
        let mut pdf = loaded.map_err(|e| ParseError::container(FMT, format!("load: {e}")))?;
        if pdf.is_encrypted() && pdf.decrypt("").is_err() {
            return Err(ParseError::unsupported(FMT, "encrypted PDF requires a password"));
        }

        let mut doc = Document::new(DocumentMetadata::new(SourceFormat::Pdf, filename));
        let pages = pdf.get_pages();
        if pages.len() > opts.limits.max_pdf_pages {
            return Err(ParseError::limit(
                FMT,
                format!("{} pages > max_pdf_pages {}", pages.len(), opts.limits.max_pdf_pages),
            ));
        }
        fill_metadata(&pdf, &mut doc.metadata);
        doc.metadata.page_count = Some(pages.len());

        let toc: Vec<(String, usize)> = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| pdf.get_toc()))
            .ok()
            .and_then(Result::ok)
            .map(|t| t.toc.into_iter().map(|e| (e.title, e.level)).collect())
            .unwrap_or_default();

        let layout = super::pdf_layout::extract(&pdf, opts, &toc)?;
        let images = collect_images(&pdf, opts, &mut doc);

        let n = pages.len();
        for i in 0..n {
            if i > 0 {
                doc.blocks.push(Block::PageBreak);
            }
            if let Some(b) = layout.pages.get(i) {
                doc.blocks.extend(b.iter().cloned());
            }
            if let Some(imgs) = images.get(i) {
                doc.blocks.extend(imgs.iter().cloned());
            }
        }
        doc.diagnostics.extend(layout.diagnostics);
        Ok(doc)
    }
}

fn fill_metadata(doc: &lopdf::Document, meta: &mut DocumentMetadata) {
    meta.title = info_field(doc, b"Title");
    meta.author = info_field(doc, b"Author");
    meta.created_at = info_field(doc, b"CreationDate").and_then(|d| parse_pdf_date(&d));
    meta.language = doc
        .catalog()
        .ok()
        .and_then(|c| c.get(b"Lang").ok())
        .and_then(|o| match o {
            lopdf::Object::String(b, _) => Some(decode_pdf_text(b)),
            _ => None,
        })
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
}

fn info_field(doc: &lopdf::Document, key: &[u8]) -> Option<String> {
    let info_obj = doc.trailer.get(b"Info").ok()?;
    let info = match info_obj {
        lopdf::Object::Reference(id) => doc.get_object(*id).ok()?,
        other => other,
    };
    let dict = info.as_dict().ok()?;
    if let lopdf::Object::String(bytes, _) = dict.get(key).ok()? {
        let s = decode_pdf_text(bytes);
        let s = s.trim().trim_matches('\0').to_string();
        if !s.is_empty() {
            return Some(s);
        }
    }
    None
}

/// PDF 날짜 `D:YYYYMMDDHHmmSSOHH'mm'` → UTC.
fn parse_pdf_date(s: &str) -> Option<chrono::DateTime<chrono::Utc>> {
    let s = s.trim().strip_prefix("D:").unwrap_or(s.trim());
    let digits: String = s.chars().take_while(|c| c.is_ascii_digit()).collect();
    if digits.len() < 4 {
        return None;
    }
    let num = |a: usize, b: usize, d: u32| digits.get(a..b).and_then(|x| x.parse::<u32>().ok()).unwrap_or(d);
    let date = chrono::NaiveDate::from_ymd_opt(num(0, 4, 1970) as i32, num(4, 6, 1), num(6, 8, 1))?;
    let time = chrono::NaiveTime::from_hms_opt(num(8, 10, 0), num(10, 12, 0), num(12, 14, 0))?;
    let naive = chrono::NaiveDateTime::new(date, time);
    let rest = &s[digits.len()..];
    let offset_secs = match rest.chars().next() {
        Some(sign @ ('+' | '-')) => {
            let r: String = rest[1..].chars().filter(|c| c.is_ascii_digit()).collect();
            let h: i32 = r.get(0..2).and_then(|x| x.parse().ok()).unwrap_or(0);
            let m: i32 = r.get(2..4).and_then(|x| x.parse().ok()).unwrap_or(0);
            let v = h * 3600 + m * 60;
            if sign == '-' {
                -v
            } else {
                v
            }
        }
        _ => 0,
    };
    let off = chrono::FixedOffset::east_opt(offset_secs)?;
    naive.and_local_timezone(off).single().map(|d| d.with_timezone(&chrono::Utc))
}

/// 쪽별 이미지 블록.
fn collect_images(doc: &lopdf::Document, opts: &ParseOptions, out: &mut Document) -> Vec<Vec<Block>> {
    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut pages: Vec<Vec<Block>> = Vec::new();
        let mut count = 0usize;
        let mut unsupported = 0usize;
        let mut over = 0usize;
        for (pno, (_num, page_id)) in doc.get_pages().into_iter().enumerate() {
            let mut blocks = Vec::new();
            let images = doc.get_page_images(page_id).unwrap_or_default();
            for (k, img) in images.into_iter().enumerate() {
                let mime = match img.filters.as_ref() {
                    Some(f) if f.iter().any(|x| x == "DCTDecode") => "image/jpeg",
                    Some(f) if f.iter().any(|x| x == "JPXDecode") => "image/jp2",
                    _ => {
                        unsupported += 1;
                        continue;
                    }
                };
                if !opts.extract_images {
                    continue;
                }
                if count >= opts.limits.max_images || img.content.len() as u64 > opts.limits.max_image_bytes {
                    over += 1;
                    continue;
                }
                count += 1;
                blocks.push(Block::Image {
                    alt: format!("page {} image {}", pno + 1, k + 1),
                    data: ImageData::Base64 { mime: mime.to_string(), data: super::media::base64_encode(img.content) },
                });
            }
            pages.push(blocks);
        }
        (pages, unsupported, over)
    }));
    match res {
        Ok((pages, unsupported, over)) => {
            if unsupported > 0 {
                out.diagnose(
                    "pdf.images_unsupported_filter",
                    format!("{unsupported} image(s) use filters other than DCT/JPX and were not extracted"),
                    None,
                );
            }
            if over > 0 {
                out.diagnose("image.limit_skipped", format!("{over} PDF image(s) skipped by max_images/max_image_bytes"), None);
            }
            pages
        }
        Err(_) => {
            out.diagnose("pdf.images_failed", "image extraction panicked and was skipped", None);
            Vec::new()
        }
    }
}

/// PDF 문자열 디코딩: UTF-16BE(BOM FE FF), UTF-8(BOM EF BB BF) 또는 PDFDocEncoding(~Latin1).
pub(crate) fn decode_pdf_text(bytes: &[u8]) -> String {
    if bytes.len() >= 2 && bytes[0] == 0xFE && bytes[1] == 0xFF {
        let u16s: Vec<u16> =
            bytes[2..].chunks(2).map(|c| ((c[0] as u16) << 8) | (*c.get(1).unwrap_or(&0) as u16)).collect();
        String::from_utf16_lossy(&u16s)
    } else if bytes.starts_with(&[0xEF, 0xBB, 0xBF]) {
        String::from_utf8_lossy(&bytes[3..]).into_owned()
    } else {
        bytes.iter().map(|&b| b as char).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::parse_pdf_date;

    #[test]
    fn pdf_dates() {
        let d = parse_pdf_date("D:20151210012345+09'00'").unwrap();
        assert_eq!(d.to_rfc3339(), "2015-12-09T16:23:45+00:00");
        assert!(parse_pdf_date("garbage").is_none());
    }
}
