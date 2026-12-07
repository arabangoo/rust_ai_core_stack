//! IR → Markdown 렌더러 — README §6.
//!
//! 출력은 **결정적(deterministic)** 이고 CommonMark(+GFM 표·취소선, `$` 수식) 로 다시 파싱했을 때
//! 원래 IR 의 의미가 보존되도록 문맥별로 이스케이프한다 (평문의 `*x*` 가 기울임으로 바뀌지 않는다).
//! 규격: <https://spec.commonmark.org/0.31.2/>

use crate::ir::*;
use crate::options::ImageMode;

/// 렌더 옵션.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RenderOptions {
    /// 이미지 출력 방식.
    pub images: ImageMode,
    /// `render` 에서 YAML frontmatter 를 앞에 붙인다.
    pub frontmatter: bool,
}

impl Default for RenderOptions {
    fn default() -> Self {
        RenderOptions { images: ImageMode::Embed, frontmatter: true }
    }
}

/// IR 을 벡터 DB 친화적 Markdown 문자열로 렌더링한다.
pub struct MarkdownRenderer;

impl MarkdownRenderer {
    /// 문서 전체를 frontmatter 포함 Markdown 으로 렌더링 (이미지는 base64 그대로).
    pub fn render(doc: &Document) -> String {
        Self::render_with(doc, &RenderOptions::default())
    }

    /// 옵션을 주어 문서 전체를 렌더링.
    pub fn render_with(doc: &Document, opts: &RenderOptions) -> String {
        let mut out = String::new();
        if opts.frontmatter {
            out.push_str(&render_frontmatter(&doc.metadata));
        }
        out.push_str(&Self::render_blocks_with(&doc.blocks, opts));
        // 말미 공백 정리 — 결정적 출력 보장.
        while out.ends_with('\n') {
            out.pop();
        }
        out.push('\n');
        out
    }

    /// frontmatter 없이 본문 블록만 렌더링 (테스트/조합용).
    pub fn render_blocks(blocks: &[Block]) -> String {
        Self::render_blocks_with(blocks, &RenderOptions::default())
    }

    /// 옵션을 주어 본문 블록만 렌더링. 블록 사이는 빈 줄 하나.
    pub fn render_blocks_with(blocks: &[Block], opts: &RenderOptions) -> String {
        let mut out = String::new();
        for block in blocks {
            let md = Self::render_block(block, opts);
            if md.is_empty() {
                continue;
            }
            out.push_str(&md);
            out.push('\n');
        }
        out
    }

    /// 블록 하나 → Markdown (끝에 개행 하나, 출력할 것이 없으면 빈 문자열).
    pub fn render_block(block: &Block, opts: &RenderOptions) -> String {
        let s = match block {
            Block::Heading { level, text } => {
                let lvl = (*level).clamp(1, 6) as usize;
                let t = escape_heading(&collapse_ws(text));
                if t.is_empty() {
                    String::new()
                } else {
                    format!("{} {}", "#".repeat(lvl), t)
                }
            }
            Block::Paragraph(inlines) => render_inlines(inlines, true, ""),
            Block::Table(t) => render_table(t),
            Block::List { ordered, items } => render_list(*ordered, items, 1, ""),
            Block::CodeBlock { lang, code } => render_code_block(lang.as_deref(), code),
            Block::Quote(inlines) => {
                let body = render_inlines(inlines, true, "> ");
                if body.trim().is_empty() {
                    String::new()
                } else {
                    format!("> {body}")
                }
            }
            Block::HorizontalRule | Block::PageBreak => "---".to_string(),
            Block::Image { alt, data } => render_image(alt, data, opts.images).unwrap_or_default(),
            Block::Math { latex, .. } => {
                let l = latex.trim();
                if l.is_empty() {
                    String::new()
                } else {
                    format!("$$\n{l}\n$$")
                }
            }
            Block::Footnote { id, content } => {
                let body = render_inlines(content, false, "    ");
                format!("[^{}]: {}", footnote_id(id), body)
            }
        };
        let s = s.trim_end().to_string();
        if s.trim().is_empty() {
            String::new()
        } else {
            s + "\n"
        }
    }
}

fn render_frontmatter(meta: &DocumentMetadata) -> String {
    // 모든 문자열은 JSON 문자열로 인용한다. YAML 1.2 는 JSON 의 상위집합이라 그대로 유효하고,
    // `true`, `null`, 개행·제어 문자가 섞인 제목도 문자열로 남는다.
    let q = |s: &str| serde_json::to_string(s).unwrap_or_else(|_| "\"\"".to_string());
    let mut fm = String::from("---\n");
    fm.push_str(&format!("title: {}\n", q(meta.title.as_deref().unwrap_or(""))));
    fm.push_str(&format!("author: {}\n", q(meta.author.as_deref().unwrap_or(""))));
    let fmt = serde_json::to_value(meta.source_format)
        .ok()
        .and_then(|v| v.as_str().map(str::to_string))
        .unwrap_or_else(|| "unknown".to_string());
    fm.push_str(&format!("source_format: {fmt}\n"));
    fm.push_str(&format!("original_filename: {}\n", q(&meta.original_filename)));
    if let Some(p) = meta.page_count {
        fm.push_str(&format!("page_count: {p}\n"));
    }
    if let Some(lang) = &meta.language {
        fm.push_str(&format!("language: {}\n", q(lang)));
    }
    if let Some(ts) = &meta.created_at {
        fm.push_str(&format!("created_at: {}\n", q(&ts.to_rfc3339())));
    }
    fm.push_str("---\n\n");
    fm
}

// ── 인라인 ───────────────────────────────────────────────────

/// 인라인 목록 → Markdown. `line_start` 면 첫 글자가 줄머리에 오므로 블록 문법 문자를 이스케이프하고,
/// 줄바꿈(`LineBreak`) 뒤에는 `cont` (목록 들여쓰기, 인용 `> `) 를 붙인다.
pub fn render_inlines(inlines: &[Inline], line_start: bool, cont: &str) -> String {
    let mut w = InlineWriter { out: String::new(), at_line_start: line_start, cont: cont.to_string() };
    w.write_all(inlines);
    w.out
}

struct InlineWriter {
    out: String,
    at_line_start: bool,
    cont: String,
}

#[derive(PartialEq, Clone, Copy)]
enum Wrap {
    Bold,
    Italic,
    Strike,
}

fn wrap_of(i: &Inline) -> Option<(Wrap, &Inline)> {
    match i {
        Inline::Bold(x) => Some((Wrap::Bold, x)),
        Inline::Italic(x) => Some((Wrap::Italic, x)),
        Inline::Strike(x) => Some((Wrap::Strike, x)),
        _ => None,
    }
}

impl InlineWriter {
    fn write_all(&mut self, inlines: &[Inline]) {
        let mut i = 0;
        while i < inlines.len() {
            if let Some((kind, _)) = wrap_of(&inlines[i]) {
                // 같은 서식이 이어지면 한 번만 감싼다 (`**a****b**` 같은 모호한 구분자 방지).
                let mut inner: Vec<Inline> = Vec::new();
                while i < inlines.len() {
                    match wrap_of(&inlines[i]) {
                        Some((k, x)) if k == kind => {
                            inner.push(x.clone());
                            i += 1;
                        }
                        _ => break,
                    }
                }
                self.write_wrapped(kind, &inner);
            } else {
                self.write_one(&inlines[i]);
                i += 1;
            }
        }
    }

    fn write_wrapped(&mut self, kind: Wrap, inner: &[Inline]) {
        let mut sub = InlineWriter { out: String::new(), at_line_start: false, cont: self.cont.clone() };
        sub.write_all(inner);
        let s = sub.out;
        let core = s.trim();
        if core.is_empty() {
            self.push_raw(&s);
            return;
        }
        // 구분자 안쪽 공백은 CommonMark 에서 서식을 깨므로 바깥으로 뺀다.
        let lead = &s[..s.len() - s.trim_start().len()];
        let trail = &s[s.trim_end().len()..];
        let d = match kind {
            Wrap::Bold => "**",
            Wrap::Italic => "*",
            Wrap::Strike => "~~",
        };
        self.push_raw(lead);
        self.push_raw(&format!("{d}{core}{d}"));
        self.push_raw(trail);
    }

    fn push_raw(&mut self, s: &str) {
        if s.is_empty() {
            return;
        }
        self.out.push_str(s);
        self.at_line_start = false;
    }

    fn write_one(&mut self, inline: &Inline) {
        match inline {
            Inline::Text(s) => {
                let e = escape_text(s, self.at_line_start);
                self.push_raw(&e);
            }
            Inline::Code(s) => {
                let c = code_span(s);
                self.push_raw(&c);
            }
            Inline::Link { text, url } => {
                let t = escape_text(&collapse_ws(text), self.at_line_start);
                if url.trim().is_empty() {
                    self.push_raw(&t);
                } else if !t.is_empty() {
                    let s = format!("[{}]({})", t, link_dest(url));
                    self.push_raw(&s);
                }
            }
            Inline::LineBreak => {
                if !self.out.is_empty() && !self.at_line_start {
                    self.out.push_str("  \n");
                    self.out.push_str(&self.cont);
                    self.at_line_start = true;
                }
            }
            Inline::FootnoteRef(id) => {
                let s = format!("[^{}]", footnote_id(id));
                self.push_raw(&s);
            }
            Inline::Math(latex) => {
                let l = latex.trim();
                if !l.is_empty() {
                    let s = format!("${}$", l.replace('$', "\\$"));
                    self.push_raw(&s);
                }
            }
            Inline::Bold(_) | Inline::Italic(_) | Inline::Strike(_) => {
                self.write_all(std::slice::from_ref(inline));
            }
        }
    }
}

/// 평문 → 인라인 Markdown 이스케이프.
///
/// 항상: `\` `` ` `` `*` `[` `]` `<` `$` `|` `~`. 단어 경계의 `_`, 엔티티처럼 보이는 `&`.
/// 줄머리일 때만: `#` `>` `-` `+` `=` 와 `1.`/`1)` 꼴의 목록 표지, 앞 공백(4칸이면 코드 블록이 된다).
pub fn escape_text(s: &str, line_start: bool) -> String {
    let s: String = s.chars().map(|c| if c == '\n' || c == '\r' { ' ' } else { c }).collect();
    let s = if line_start { s.trim_start().to_string() } else { s };
    let chars: Vec<char> = s.chars().collect();
    let mut out = String::with_capacity(s.len() + 8);

    // 줄머리의 순서 목록 표지 `123.` / `123)` → 마침표 앞에 역슬래시.
    let mut ordered_marker_at: Option<usize> = None;
    if line_start {
        let digits = chars.iter().take_while(|c| c.is_ascii_digit()).count();
        if (1..=9).contains(&digits) && matches!(chars.get(digits), Some('.') | Some(')')) {
            ordered_marker_at = Some(digits);
        }
    }

    for (i, &c) in chars.iter().enumerate() {
        let prev = if i > 0 { Some(chars[i - 1]) } else { None };
        let next = chars.get(i + 1).copied();
        let esc = match c {
            '\\' | '`' | '*' | '[' | ']' | '<' | '$' | '|' | '~' => true,
            '_' => !(prev.is_some_and(char::is_alphanumeric) && next.is_some_and(char::is_alphanumeric)),
            '&' => looks_like_entity(&chars[i + 1..]),
            '#' | '>' | '-' | '+' | '=' => line_start && i == 0,
            '.' | ')' => ordered_marker_at == Some(i),
            _ => false,
        };
        if esc {
            out.push('\\');
        }
        out.push(c);
    }
    out
}

fn looks_like_entity(rest: &[char]) -> bool {
    let semi = match rest.iter().position(|&c| c == ';') {
        Some(p) if p > 0 && p <= 32 => p,
        _ => return false,
    };
    let body = &rest[..semi];
    if body[0] == '#' {
        let digits = &body[1..];
        if let Some(hex) = digits.strip_prefix(&['x'][..]).or_else(|| digits.strip_prefix(&['X'][..])) {
            return !hex.is_empty() && hex.iter().all(|c| c.is_ascii_hexdigit());
        }
        return !digits.is_empty() && digits.iter().all(|c| c.is_ascii_digit());
    }
    body[0].is_ascii_alphabetic() && body.iter().all(|c| c.is_ascii_alphanumeric())
}

fn escape_heading(s: &str) -> String {
    let mut e = escape_text(s, false);
    // 끝의 `#` 묶음은 닫는 표지로 지워지므로(앞이 공백이거나 전부 `#` 일 때) 첫 `#` 을 이스케이프.
    let trimmed_len = e.trim_end_matches('#').len();
    if trimmed_len < e.len() {
        let before = e[..trimmed_len].chars().last();
        if before.is_none() || before.is_some_and(char::is_whitespace) {
            e.insert(trimmed_len, '\\');
        }
    }
    e
}

fn code_span(s: &str) -> String {
    let s = s.replace(['\n', '\r'], " ");
    if s.is_empty() {
        return String::new();
    }
    let run = max_run(&s, '`');
    let fence = "`".repeat(run + 1);
    let pad = s.starts_with('`')
        || s.ends_with('`')
        || (s.starts_with(' ') && s.ends_with(' ') && !s.trim().is_empty());
    if pad {
        format!("{fence} {s} {fence}")
    } else {
        format!("{fence}{s}{fence}")
    }
}

fn max_run(s: &str, ch: char) -> usize {
    let mut best = 0;
    let mut cur = 0;
    for c in s.chars() {
        if c == ch {
            cur += 1;
            best = best.max(cur);
        } else {
            cur = 0;
        }
    }
    best
}

fn link_dest(url: &str) -> String {
    let u: String = url.trim().chars().filter(|c| *c != '\n' && *c != '\r').collect();
    let needs_angle = u.is_empty()
        || u.chars().any(|c| c.is_whitespace() || c == '(' || c == ')' || c == '<' || c == '>');
    if needs_angle {
        format!("<{}>", u.replace('<', "%3C").replace('>', "%3E"))
    } else {
        u.replace('\\', "%5C")
    }
}

fn footnote_id(id: &str) -> String {
    let s: String = id
        .chars()
        .map(|c| if c.is_alphanumeric() || c == '-' || c == '_' { c } else { '-' })
        .collect();
    if s.is_empty() {
        "note".to_string()
    } else {
        s
    }
}

// ── 블록 ─────────────────────────────────────────────────────

fn render_image(alt: &str, data: &ImageData, mode: ImageMode) -> Option<String> {
    let alt = escape_text(&collapse_ws(alt), false);
    match (mode, data) {
        (ImageMode::Omit, _) => None,
        (ImageMode::Placeholder, ImageData::Base64 { .. }) => Some(format!("![{alt}]()")),
        (_, ImageData::Base64 { mime, data }) => Some(format!("![{alt}](data:{mime};base64,{data})")),
        (_, ImageData::Path(p)) | (_, ImageData::Url(p)) => Some(format!("![{alt}]({})", link_dest(p))),
    }
}

fn render_code_block(lang: Option<&str>, code: &str) -> String {
    let lang = lang
        .map(|l| l.split_whitespace().next().unwrap_or("").to_string())
        .unwrap_or_default();
    let body = code.trim_end_matches(['\n', '\r']);
    let (ch, n) = if lang.contains('`') {
        ('~', (max_run(body, '~') + 1).max(3))
    } else {
        ('`', (max_run(body, '`') + 1).max(3))
    };
    let fence: String = std::iter::repeat_n(ch, n).collect();
    format!("{fence}{lang}\n{body}\n{fence}")
}

/// 목록 렌더링. `start` 는 순서 목록의 첫 번호, `indent` 는 이 목록이 놓일 들여쓰기.
pub(crate) fn render_list(ordered: bool, items: &[ListItem], start: usize, indent: &str) -> String {
    let mut out = String::new();
    for (i, item) in items.iter().enumerate() {
        let marker = if ordered { format!("{}.", start + i) } else { "-".to_string() };
        // CommonMark: 하위 내용은 표지 뒤 내용 열에 맞춰 들여써야 같은 항목에 속한다.
        let child_indent = format!("{indent}{}", " ".repeat(marker.len() + 1));
        let body = render_inlines(&item.content, true, &child_indent);
        if body.trim().is_empty() {
            out.push_str(&format!("{indent}{marker}\n"));
        } else {
            out.push_str(&format!("{indent}{marker} {body}\n"));
        }
        if let Some(sub) = &item.sublist {
            out.push_str(&render_list(sub.ordered, &sub.items, 1, &child_indent));
        }
    }
    out
}

fn render_table(t: &Table) -> String {
    let mut out = String::new();
    if let Some(cap) = &t.caption {
        let c = escape_text(&collapse_ws(cap), false);
        if !c.is_empty() {
            out.push_str(&format!("**{c}**\n\n"));
        }
    }
    let width = t.width();
    if width == 0 {
        return out;
    }
    if !t.spans.is_empty() {
        out.push_str(&render_html_table(t, width));
        return out;
    }
    let row = |cells: &[String]| {
        let mut v: Vec<String> = cells.iter().map(|c| escape_text(&collapse_ws(c), false)).collect();
        v.resize(width, String::new());
        format!("| {} |\n", v.join(" | "))
    };
    out.push_str(&row(&t.headers));
    out.push_str(&format!("| {} |\n", vec!["---"; width].join(" | ")));
    for r in &t.rows {
        out.push_str(&row(r));
    }
    out
}

/// 병합 셀이 있는 표는 Markdown 파이프 표로 표현할 수 없으므로 HTML 표로 낸다.
#[allow(clippy::needless_range_loop)]
/// (빈 줄이 없어야 CommonMark HTML 블록이 끊기지 않는다.)
fn render_html_table(t: &Table, width: usize) -> String {
    let nrows = t.rows.len() + 1;
    let mut covered = vec![vec![false; width]; nrows];
    let mut span_at = std::collections::HashMap::new();
    for s in &t.spans {
        for r in s.row..(s.row + s.rows).min(nrows) {
            for c in s.col..(s.col + s.cols).min(width) {
                if (r, c) != (s.row, s.col) {
                    covered[r][c] = true;
                }
            }
        }
        span_at.insert((s.row, s.col), *s);
    }
    let mut out = String::from("<table>\n");
    for (ri, cells) in std::iter::once(&t.headers).chain(t.rows.iter()).enumerate() {
        let tag = if ri == 0 { "th" } else { "td" };
        out.push_str("<tr>");
        for ci in 0..width {
            if covered[ri][ci] {
                continue;
            }
            let text = html_escape(&collapse_ws(cells.get(ci).map(String::as_str).unwrap_or("")));
            let mut attrs = String::new();
            if let Some(s) = span_at.get(&(ri, ci)) {
                if s.rows > 1 {
                    attrs.push_str(&format!(" rowspan=\"{}\"", s.rows));
                }
                if s.cols > 1 {
                    attrs.push_str(&format!(" colspan=\"{}\"", s.cols));
                }
            }
            out.push_str(&format!("<{tag}{attrs}>{text}</{tag}>"));
        }
        out.push_str("</tr>\n");
    }
    out.push_str("</table>\n");
    out
}

fn html_escape(s: &str) -> String {
    s.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;").replace('"', "&quot;")
}

/// 연속 공백/개행을 단일 공백으로 접는다 (헤딩/표 셀용).
pub(crate) fn collapse_ws(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn escapes_emphasis_and_line_start_markers() {
        assert_eq!(escape_text("*literal*", true), "\\*literal\\*");
        assert_eq!(escape_text("# not heading", true), "\\# not heading");
        assert_eq!(escape_text("1. not list", true), "1\\. not list");
        assert_eq!(escape_text("1. mid", false), "1. mid");
        assert_eq!(escape_text("snake_case and _x_", false), "snake_case and \\_x\\_");
        assert_eq!(escape_text("R&D &amp; co", false), "R&D \\&amp; co");
        assert_eq!(escape_text("1~3", false), "1\\~3");
    }

    #[test]
    fn code_fence_longer_than_content_run() {
        let md = render_code_block(None, "before\n````\nafter");
        assert!(md.starts_with("`````\n"), "{md}");
        assert!(md.ends_with("\n`````"), "{md}");
        assert_eq!(code_span("a`b"), "``a`b``");
        assert_eq!(code_span("`x`"), "`` `x` ``");
    }

    #[test]
    fn heading_trailing_hash() {
        assert_eq!(escape_heading("Issue #"), "Issue \\#");
        assert_eq!(escape_heading("C#"), "C#");
    }
}
