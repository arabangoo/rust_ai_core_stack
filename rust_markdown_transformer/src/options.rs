//! 변환 옵션과 자원 상한.
//!
//! 상한의 기본값은 "평범한 업무 문서를 거부하지 않는 안전 천장"으로 잡은 값이다.
//! 실측한 문서 분포에서 유도한 값이 아니므로, 서비스는 자기 입력 크기와 동시 처리 수에 맞춰
//! [`Limits`] 를 직접 정해 [`ParserRegistry::with_options`](crate::ParserRegistry::with_options) 로 넘긴다.

/// 입력과 압축 해제, 처리량의 상한. 넘으면 [`ParseError::Limit`](crate::ParseError::Limit) 으로 거부한다
/// (조용히 일부만 변환하지 않는다). 이미지 상한만 예외로, 넘친 이미지는 건너뛰고 진단을 남긴다.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Limits {
    /// 입력 파일(바이트) 최대 크기.
    pub max_input_bytes: u64,
    /// ZIP 컨테이너(docx/pptx/hwpx)의 엔트리 수.
    pub max_archive_entries: usize,
    /// ZIP 엔트리 하나를 실제로 풀었을 때의 최대 바이트 (헤더 선언값이 아니라 읽은 양으로 센다).
    pub max_entry_bytes: u64,
    /// 한 문서에서 풀어내는 전체 바이트 합.
    pub max_total_uncompressed_bytes: u64,
    /// XML 요소 중첩 깊이, HTML DOM 재귀 깊이, 중첩 목록 깊이.
    pub max_nesting_depth: usize,
    /// PDF 페이지 수.
    pub max_pdf_pages: usize,
    /// PDF 에서 모으는 글자 수 합.
    pub max_pdf_chars: usize,
    /// 스프레드시트 한 시트의 셀 수 (행 × 열).
    pub max_sheet_cells: usize,
    /// 문서 하나에서 꺼내는 이미지 수.
    pub max_images: usize,
    /// 이미지 하나의 최대 바이트.
    pub max_image_bytes: u64,
}

impl Default for Limits {
    fn default() -> Self {
        Limits {
            max_input_bytes: 512 * 1024 * 1024,
            max_archive_entries: 10_000,
            max_entry_bytes: 256 * 1024 * 1024,
            max_total_uncompressed_bytes: 1024 * 1024 * 1024,
            max_nesting_depth: 256,
            max_pdf_pages: 10_000,
            max_pdf_chars: 50_000_000,
            max_sheet_cells: 10_000_000,
            max_images: 5_000,
            max_image_bytes: 64 * 1024 * 1024,
        }
    }
}

/// 파서 동작 옵션.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParseOptions {
    pub limits: Limits,
    /// 이미지 바이트를 읽어 base64 로 담는다. `false` 면 패키지 내부 경로만 참조로 남긴다
    /// (메모리와 시간을 아끼고 싶을 때).
    pub extract_images: bool,
    /// 숨김 내용(HTML `hidden`·`display:none`, 숨김 시트)을 본문에 포함한다. 기본은 제외하고 진단을 남긴다.
    pub include_hidden: bool,
    /// PDF 의 반복 머리글·바닥글과 쪽 번호를 본문에서 뺀다 (뺀 내용은 진단에 남긴다).
    pub strip_page_furniture: bool,
}

impl Default for ParseOptions {
    fn default() -> Self {
        ParseOptions {
            limits: Limits::default(),
            extract_images: true,
            include_hidden: false,
            strip_page_furniture: true,
        }
    }
}

/// 이미지를 Markdown 으로 내보내는 방식.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ImageMode {
    /// base64 이미지는 `data:` URI 로 그대로 싣는다 (0.1 동작).
    #[default]
    Embed,
    /// base64 이미지는 `![alt]()` 로 대체문만 남긴다. URL·경로 참조는 그대로 둔다.
    Placeholder,
    /// 이미지 블록을 출력하지 않는다.
    Omit,
}

impl std::str::FromStr for ImageMode {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.to_ascii_lowercase().as_str() {
            "embed" => Ok(ImageMode::Embed),
            "placeholder" => Ok(ImageMode::Placeholder),
            "omit" | "none" => Ok(ImageMode::Omit),
            other => Err(format!("unknown image mode '{other}' (expected embed, placeholder or omit)")),
        }
    }
}
