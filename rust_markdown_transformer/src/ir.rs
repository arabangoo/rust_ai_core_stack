//! 공통 IR(Internal Representation) — README §5.
//!
//! 모든 구체 파서는 포맷 고유 구조를 이 포맷 중립 IR 로 변환하고,
//! [`MarkdownRenderer`](crate::MarkdownRenderer) 와 [`SemanticChunker`](crate::SemanticChunker)
//! 는 오직 이 IR 만 본다 → 파서와 렌더러/청커가 완전히 분리된다.
//!
//! IR 은 `serde` 직렬화를 지원하므로 그대로 `*.ir.json` (Dual-track 안전망, README §1)
//! 으로 떨어뜨릴 수 있다. 0.2.0 에서 추가된 필드는 모두 `serde(default)` 라 0.1 의 IR JSON 도 읽힌다.

use serde::{Deserialize, Serialize};

/// 문서를 포맷 중립적으로 표현하는 최상위 IR.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Document {
    pub metadata: DocumentMetadata,
    pub blocks: Vec<Block>,
    /// 변환 중 생긴 손실·생략·경고 기록 (숨김 텍스트 제외, 머리글 제거, 미지원 요소 등).
    /// 조용히 잃는 내용이 없도록 파서가 여기에 남긴다.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub diagnostics: Vec<Diagnostic>,
}

impl Document {
    /// 메타데이터만 주고 빈 블록으로 시작.
    pub fn new(metadata: DocumentMetadata) -> Self {
        Document { metadata, blocks: Vec::new(), diagnostics: Vec::new() }
    }

    /// 블록을 push 하는 빌더 스타일 헬퍼.
    pub fn push(&mut self, block: Block) {
        self.blocks.push(block);
    }

    /// 진단 기록 추가.
    pub fn diagnose(&mut self, code: &str, message: impl Into<String>, page: Option<usize>) {
        self.diagnostics.push(Diagnostic { code: code.to_string(), message: message.into(), page });
    }
}

/// 변환 진단 1건. `code` 는 기계가 가르는 값(예: `html.hidden_removed`), `message` 는 사람용.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Diagnostic {
    pub code: String,
    pub message: String,
    /// 1-기반 페이지 번호 (페이지가 있는 포맷에서만).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub page: Option<usize>,
}

/// 문서 메타데이터. Markdown frontmatter / 벡터 DB 메타데이터로 직결된다.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DocumentMetadata {
    pub title: Option<String>,
    pub author: Option<String>,
    pub created_at: Option<chrono::DateTime<chrono::Utc>>,
    pub source_format: SourceFormat,
    pub original_filename: String,
    pub page_count: Option<usize>,
    pub language: Option<String>,
}

impl DocumentMetadata {
    /// 포맷과 파일명만으로 최소 메타데이터 생성.
    pub fn new(source_format: SourceFormat, original_filename: impl Into<String>) -> Self {
        DocumentMetadata {
            title: None,
            author: None,
            created_at: None,
            source_format,
            original_filename: original_filename.into(),
            page_count: None,
            language: None,
        }
    }
}

/// 원본 포맷 식별자.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SourceFormat {
    Docx,
    Pptx,
    Xlsx,
    Hwp,
    Hwpx,
    Pdf,
    Html,
    Markdown,
    Epub,
    Rtf,
    Odt,
    Unknown,
}

impl SourceFormat {
    /// `PageBreak` 가 실제 페이지(슬라이드) 경계를 뜻하는 포맷인가.
    pub fn is_paginated(self) -> bool {
        matches!(self, SourceFormat::Pdf | SourceFormat::Pptx)
    }
}

/// 블록 레벨 요소 (Markdown 표현 범위와 거의 1:1 대응).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum Block {
    /// `#`~`######` (level 1~6).
    Heading { level: u8, text: String },
    /// 인라인 요소들로 구성된 단락.
    Paragraph(Vec<Inline>),
    /// 표.
    Table(Table),
    /// 순서/비순서 목록.
    List { ordered: bool, items: Vec<ListItem> },
    /// 펜스 코드 블록.
    CodeBlock { lang: Option<String>, code: String },
    /// 인용구.
    Quote(Vec<Inline>),
    /// 수평선 `---`.
    HorizontalRule,
    /// 이미지 (base64 또는 경로/URL 참조).
    Image { alt: String, data: ImageData },
    /// 디스플레이 수식(LaTeX). 문장 안 수식은 [`Inline::Math`].
    Math { latex: String, display: bool },
    /// 페이지 경계 (PPT 슬라이드 / PDF 페이지). PDF·PPTX 에서는 빈 페이지에도 하나씩 들어가
    /// "앞선 PageBreak 개수 + 1 = 페이지 번호" 가 성립한다.
    PageBreak,
    /// 각주 정의. 본문 참조는 [`Inline::FootnoteRef`].
    Footnote { id: String, content: Vec<Inline> },
}

/// 인라인 레벨 요소.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum Inline {
    Text(String),
    Bold(Box<Inline>),
    Italic(Box<Inline>),
    Strike(Box<Inline>),
    Code(String),
    Link { text: String, url: String },
    LineBreak,
    /// 각주 참조 (`[^id]`).
    FootnoteRef(String),
    /// 문장 안 수식 (LaTeX).
    Math(String),
}

impl Inline {
    /// 일반 텍스트 헬퍼.
    pub fn text(s: impl Into<String>) -> Self {
        Inline::Text(s.into())
    }

    /// 서식을 벗긴 평문 (링크는 텍스트만, 수식은 원문).
    pub fn plain(&self) -> String {
        let mut s = String::new();
        self.push_plain(&mut s);
        s
    }

    fn push_plain(&self, out: &mut String) {
        match self {
            Inline::Text(t) | Inline::Code(t) | Inline::Math(t) => out.push_str(t),
            Inline::Bold(i) | Inline::Italic(i) | Inline::Strike(i) => i.push_plain(out),
            Inline::Link { text, .. } => out.push_str(text),
            Inline::LineBreak => out.push(' '),
            Inline::FootnoteRef(id) => {
                out.push_str("[^");
                out.push_str(id);
                out.push(']');
            }
        }
    }
}

/// 인라인 목록의 평문.
pub fn plain_text(inlines: &[Inline]) -> String {
    let mut s = String::new();
    for i in inlines {
        i.push_plain(&mut s);
    }
    s
}

/// 목록 항목. `sublist` 로 중첩 목록을 표현한다.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ListItem {
    pub content: Vec<Inline>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sublist: Option<Box<NestedList>>,
}

impl ListItem {
    pub fn new(content: Vec<Inline>) -> Self {
        ListItem { content, sublist: None }
    }
}

/// 중첩 목록 (항목 내부에 들어가는 하위 목록).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NestedList {
    pub ordered: bool,
    pub items: Vec<ListItem>,
}

/// 표. 격자는 직사각형이다: 병합으로 가려진 칸은 빈 문자열이고, 병합 정보는 `spans` 에 있다.
/// `spans` 가 비어 있으면 Markdown 파이프 표로, 있으면 HTML `<table>` 로 렌더된다.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Table {
    pub headers: Vec<String>,
    pub rows: Vec<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub caption: Option<String>,
    /// 병합 셀. 행 번호 0 은 `headers`, 1 부터는 `rows[0]..` 이다.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub spans: Vec<CellSpan>,
}

impl Table {
    /// 병합 없는 표.
    pub fn new(headers: Vec<String>, rows: Vec<Vec<String>>) -> Self {
        Table { headers, rows, caption: None, spans: Vec::new() }
    }

    /// 열 수 (헤더와 모든 행 중 최댓값).
    pub fn width(&self) -> usize {
        self.headers.len().max(self.rows.iter().map(Vec::len).max().unwrap_or(0))
    }

    /// 병합을 풀어 가려진 칸에 원래 값을 복사한 표. 행 단위로 잘라도 각 행이 자기완결적이다.
    #[allow(clippy::needless_range_loop)]
    pub fn expanded(&self) -> Table {
        let w = self.width();
        let mut grid: Vec<Vec<String>> = std::iter::once(&self.headers)
            .chain(self.rows.iter())
            .map(|r| {
                let mut r = r.clone();
                r.resize(w, String::new());
                r
            })
            .collect();
        for s in &self.spans {
            let Some(v) = grid.get(s.row).and_then(|r| r.get(s.col)).cloned() else { continue };
            for r in s.row..(s.row + s.rows).min(grid.len()) {
                for c in s.col..(s.col + s.cols).min(w) {
                    if (r, c) != (s.row, s.col) {
                        grid[r][c] = v.clone();
                    }
                }
            }
        }
        let headers = if grid.is_empty() { Vec::new() } else { grid.remove(0) };
        Table { headers, rows: grid, caption: self.caption.clone(), spans: Vec::new() }
    }
}

/// 병합 셀 하나: `(row, col)` 에서 시작해 `rows` × `cols` 칸을 덮는다.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct CellSpan {
    pub row: usize,
    pub col: usize,
    pub rows: usize,
    pub cols: usize,
}

/// 이미지 데이터 표현.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum ImageData {
    /// base64 인코딩된 인라인 데이터 (`mime` 예: `image/png`).
    Base64 { mime: String, data: String },
    /// 로컬/상대 경로 참조 (패키지 내부 경로 포함).
    Path(String),
    /// 외부 URL 참조.
    Url(String),
}

/// 병합 셀을 가진 표를 격자로 조립하는 도우미. 파서마다 병합 표기가 달라
/// (DOCX vMerge, HTML rowspan, HWPX cellAddr, PPTX hMerge) 절대 좌표 배치 하나로 모은다.
#[derive(Debug, Default)]
pub struct TableBuilder {
    cells: Vec<Vec<Option<String>>>,
    occupied: Vec<Vec<bool>>,
    spans: Vec<CellSpan>,
}

impl TableBuilder {
    pub fn new() -> Self {
        Self::default()
    }

    fn ensure(&mut self, row: usize, col: usize) {
        while self.cells.len() <= row {
            self.cells.push(Vec::new());
            self.occupied.push(Vec::new());
        }
        for r in [&mut self.cells[row]] {
            while r.len() <= col {
                r.push(None);
            }
        }
        let o = &mut self.occupied[row];
        while o.len() <= col {
            o.push(false);
        }
    }

    /// 이 행에서 `from` 이상인 첫 빈 칸 (rowspan 으로 덮인 칸을 건너뛴다).
    pub fn next_free(&self, row: usize, from: usize) -> usize {
        let mut c = from;
        while self.occupied.get(row).and_then(|r| r.get(c)).copied().unwrap_or(false) {
            c += 1;
        }
        c
    }

    /// 절대 좌표에 셀 배치. 이미 덮인 칸이면 텍스트를 기존 칸에 덧붙이지 않고 무시한다.
    pub fn place(&mut self, row: usize, col: usize, text: String, rows: usize, cols: usize) {
        let rows = rows.max(1);
        let cols = cols.max(1);
        self.ensure(row, col);
        if self.occupied[row][col] {
            return;
        }
        for r in row..row + rows {
            for c in col..col + cols {
                self.ensure(r, c);
                self.occupied[r][c] = true;
            }
        }
        self.cells[row][col] = Some(text);
        if rows > 1 || cols > 1 {
            self.spans.push(CellSpan { row, col, rows, cols });
        }
    }

    /// 기존 병합 셀의 세로 범위를 한 칸 늘린다 (DOCX `vMerge` continue 용).
    /// `(row, col)` 바로 위쪽에서 그 열을 덮는 병합의 시작 셀을 찾아 늘리고, 찾으면 true.
    pub fn extend_down(&mut self, row: usize, col: usize) -> bool {
        if row == 0 {
            return false;
        }
        // (row-1, col) 을 덮는 병합 또는 단일 셀 찾기.
        let target = self
            .spans
            .iter()
            .position(|s| s.col == col && s.row + s.rows == row)
            .map(Some)
            .unwrap_or(None);
        let cols = match target {
            Some(i) => {
                self.spans[i].rows += 1;
                self.spans[i].cols
            }
            None => {
                // 위 칸이 단일 셀이면 새 병합으로 승격.
                let above_has = self.cells.get(row - 1).and_then(|r| r.get(col)).map(|c| c.is_some());
                if above_has != Some(true) {
                    return false;
                }
                // 위 셀이 다른 병합의 일부가 아닌지 확인.
                let start = (0..row).rev().find(|&r| {
                    self.cells.get(r).and_then(|x| x.get(col)).map(|c| c.is_some()).unwrap_or(false)
                });
                let Some(start) = start else { return false };
                self.spans.push(CellSpan { row: start, col, rows: row - start + 1, cols: 1 });
                1
            }
        };
        for c in col..col + cols {
            self.ensure(row, c);
            self.occupied[row][c] = true;
        }
        true
    }

    /// 격자 → [`Table`]. 첫 행이 헤더가 된다. 빈 표면 `None`.
    pub fn build(self) -> Option<Table> {
        let width = self.cells.iter().map(Vec::len).max().unwrap_or(0);
        if width == 0 || self.cells.is_empty() {
            return None;
        }
        let mut grid: Vec<Vec<String>> = self
            .cells
            .into_iter()
            .map(|r| {
                let mut v: Vec<String> = r.into_iter().map(Option::unwrap_or_default).collect();
                v.resize(width, String::new());
                v
            })
            .collect();
        if grid.iter().all(|r| r.iter().all(|c| c.trim().is_empty())) {
            return None;
        }
        let headers = grid.remove(0);
        let rows = grid.len() + 1;
        let spans = self
            .spans
            .into_iter()
            .filter(|s| s.row < rows && s.col < width)
            .map(|mut s| {
                s.rows = s.rows.min(rows - s.row);
                s.cols = s.cols.min(width - s.col);
                s
            })
            .filter(|s| s.rows > 1 || s.cols > 1)
            .collect();
        Some(Table { headers, rows: grid, caption: None, spans })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builder_rowspan_and_colspan() {
        let mut b = TableBuilder::new();
        b.place(0, 0, "A".into(), 2, 1);
        b.place(0, 1, "B".into(), 1, 2);
        let c = b.next_free(1, 0);
        assert_eq!(c, 1);
        b.place(1, c, "x".into(), 1, 1);
        b.place(1, 2, "y".into(), 1, 1);
        let t = b.build().unwrap();
        assert_eq!(t.headers, vec!["A", "B", ""]);
        assert_eq!(t.rows, vec![vec!["", "x", "y"]]);
        assert_eq!(t.spans.len(), 2);
        let e = t.expanded();
        assert_eq!(e.headers, vec!["A", "B", "B"]);
        assert_eq!(e.rows, vec![vec!["A", "x", "y"]]);
    }

    #[test]
    fn builder_extend_down() {
        let mut b = TableBuilder::new();
        b.place(0, 0, "h".into(), 1, 1);
        b.place(1, 0, "m".into(), 1, 1);
        assert!(b.extend_down(2, 0));
        assert!(b.extend_down(3, 0));
        b.place(3, 1, "z".into(), 1, 1);
        let t = b.build().unwrap();
        assert_eq!(t.spans, vec![CellSpan { row: 1, col: 0, rows: 3, cols: 1 }]);
    }
}
