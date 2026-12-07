//! 포맷별 구체 파서들. 각 파서는 feature flag 로 게이트되며 [`FormatParser`](crate::FormatParser)
//! 를 구현한다 (모두 pure Rust, zero FFI).

#[cfg(any(feature = "docx", feature = "pptx", feature = "hwpx"))]
pub(crate) mod xml;

#[cfg(any(feature = "docx", feature = "pptx", feature = "hwpx"))]
pub(crate) mod ooxml;

// OMML(Word 수식) → LaTeX.
#[cfg(feature = "docx")]
pub(crate) mod omml;

// 한글 수식(EqEdit) → LaTeX.
#[cfg(feature = "hwpx")]
pub(crate) mod eqedit;

// 임베디드 이미지(base64/MIME) 공통 헬퍼 — docx/pptx/hwpx/pdf 가 공유.
#[cfg(any(feature = "docx", feature = "pptx", feature = "hwpx", feature = "pdf"))]
pub(crate) mod media;

// 목록 항목(레벨 포함)을 중첩 IR 목록으로 조립.
#[cfg(any(feature = "docx", feature = "hwpx"))]
pub(crate) mod lists;

#[cfg(feature = "docx")]
mod docx;
#[cfg(feature = "docx")]
pub use docx::DocxParser;

#[cfg(feature = "pptx")]
mod pptx;
#[cfg(feature = "pptx")]
pub use pptx::PptxParser;

#[cfg(feature = "xlsx")]
mod xlsx;
#[cfg(feature = "xlsx")]
pub use xlsx::XlsxParser;

#[cfg(feature = "hwpx")]
mod hwpx;
#[cfg(feature = "hwpx")]
pub use hwpx::HwpxParser;

#[cfg(feature = "pdf")]
mod pdf;
#[cfg(feature = "pdf")]
mod pdf_layout;
#[cfg(feature = "pdf")]
pub use pdf::PdfParser;

#[cfg(feature = "html")]
mod html;
#[cfg(feature = "html")]
pub use html::HtmlParser;

#[cfg(feature = "markdown")]
mod markdown;
#[cfg(feature = "markdown")]
pub use markdown::MarkdownParser;

/// 입력 전체를 상한 안에서 읽는다 (서드파티용 `parse` 경로에서 쓰인다).
#[allow(dead_code)]
pub(crate) fn read_all(
    input: &mut dyn std::io::Read,
    max: u64,
    fmt: &'static str,
) -> Result<Vec<u8>, crate::ParseError> {
    use std::io::Read;
    let mut buf = Vec::new();
    input.take(max.saturating_add(1)).read_to_end(&mut buf)?;
    if buf.len() as u64 > max {
        return Err(crate::ParseError::limit(fmt, format!("input exceeds max_input_bytes {max}")));
    }
    Ok(buf)
}
