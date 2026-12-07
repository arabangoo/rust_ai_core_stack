//! Markdown 파서/재정규화기 — README §7. `pulldown-cmark` 이벤트 → IR.
//!
//! 이미 Markdown 인 파일도 IR 을 거쳐 **재정규화**한다 (헤딩 레벨/표 정렬/공백 정리).
//! GFM 표·취소선·작업 목록, 각주(`[^1]`), `$` 수식, 머리말 YAML 블록(`title:` 를 제목으로)을 읽는다.
//! HTML 조각은 태그를 걷어내고 글만 남긴다 (0.1 은 통째로 버렸다).

use std::io::Read;

use pulldown_cmark::{CodeBlockKind, Event, MetadataBlockKind, Options, Parser, Tag, TagEnd};

use crate::error::ParseError;
use crate::ir::*;
use crate::options::ParseOptions;
use crate::registry::FormatParser;

const FMT: &str = "markdown";

pub struct MarkdownParser;

impl FormatParser for MarkdownParser {
    fn supported_extensions(&self) -> &[&str] {
        &["md", "markdown", "mdown", "mkd"]
    }

    fn name(&self) -> &'static str {
        "markdown"
    }

    fn can_parse_bytes(&self, _header: &[u8]) -> bool {
        false // Markdown 은 매직바이트가 없다 → 확장자로만.
    }

    fn parse(&self, input: &mut dyn Read, filename: &str) -> Result<Document, ParseError> {
        self.parse_with(input, filename, &ParseOptions::default())
    }

    fn parse_with(&self, input: &mut dyn Read, filename: &str, opts: &ParseOptions) -> Result<Document, ParseError> {
        let data = super::read_all(input, opts.limits.max_input_bytes, FMT)?;
        self.parse_owned(data, filename, opts)
    }

    fn parse_owned(&self, data: Vec<u8>, filename: &str, opts: &ParseOptions) -> Result<Document, ParseError> {
        let mut text = String::from_utf8(data).map_err(|e| ParseError::encoding(FMT, e.to_string()))?;
        if text.starts_with('\u{feff}') {
            text.remove(0);
        }
        let o = Options::ENABLE_TABLES
            | Options::ENABLE_STRIKETHROUGH
            | Options::ENABLE_TASKLISTS
            | Options::ENABLE_FOOTNOTES
            | Options::ENABLE_MATH
            | Options::ENABLE_YAML_STYLE_METADATA_BLOCKS;
        let mut st = MdState { max_list_depth: opts.limits.max_nesting_depth.clamp(1, 32), ..Default::default() };
        for ev in Parser::new_ext(&text, o) {
            st.handle(ev);
        }
        st.flush_paragraph();

        let mut doc = Document::new(DocumentMetadata::new(SourceFormat::Markdown, filename));
        doc.metadata.title = st.title.take();
        doc.blocks = st.blocks;
        doc.blocks.extend(st.footnotes);
        if st.html_stripped > 0 {
            doc.diagnose(
                "markdown.html_stripped",
                format!("{} raw HTML fragment(s): tags removed, text kept", st.html_stripped),
                None,
            );
        }
        Ok(doc)
    }
}

#[derive(Default)]
struct MdState {
    blocks: Vec<Block>,
    footnotes: Vec<Block>,
    inline: Vec<Inline>,
    bold: u32,
    italic: u32,
    strike: u32,
    heading: Option<u8>,
    in_quote: bool,
    code: Option<(Option<String>, String)>,
    link: Option<(String, String)>,
    image: Option<(String, String)>,
    lists: Vec<ListBuild>,
    table: Option<TableBuild>,
    footnote: Option<(String, Vec<Inline>)>,
    metadata: Option<String>,
    title: Option<String>,
    max_list_depth: usize,
    html_stripped: usize,
}

struct ListBuild {
    ordered: bool,
    items: Vec<ListItem>,
    cur: Vec<Inline>,
    cur_sublist: Option<Box<NestedList>>,
}

#[derive(Default)]
struct TableBuild {
    headers: Vec<String>,
    rows: Vec<Vec<String>>,
    cur_row: Vec<String>,
    cell: String,
    in_head: bool,
}

impl MdState {
    fn handle(&mut self, ev: Event) {
        match ev {
            Event::Start(tag) => self.start(tag),
            Event::End(tag) => self.end(tag),
            Event::Text(t) => {
                if let Some(m) = &mut self.metadata {
                    m.push_str(&t);
                    return;
                }
                self.text(&t)
            }
            Event::Code(t) => {
                if self.link.is_some() || self.image.is_some() {
                    self.text(&t);
                } else {
                    self.push_inline(Inline::Code(t.to_string()));
                }
            }
            Event::InlineMath(t) => self.push_inline(Inline::Math(t.to_string())),
            Event::DisplayMath(t) => {
                if self.table.is_some() || !self.lists.is_empty() || self.footnote.is_some() {
                    self.push_inline(Inline::Math(t.to_string()));
                } else {
                    self.flush_paragraph();
                    self.blocks.push(Block::Math { latex: t.trim().to_string(), display: true });
                }
            }
            Event::FootnoteReference(id) => self.push_inline(Inline::FootnoteRef(id.to_string())),
            Event::Html(h) | Event::InlineHtml(h) => {
                let t = strip_tags(&h);
                self.html_stripped += 1;
                if !t.trim().is_empty() {
                    self.text(&t);
                }
            }
            Event::SoftBreak => self.text(" "),
            Event::HardBreak => self.push_inline(Inline::LineBreak),
            Event::Rule => {
                self.flush_paragraph();
                self.blocks.push(Block::HorizontalRule);
            }
            Event::TaskListMarker(checked) => {
                let mark = if checked { "[x] " } else { "[ ] " };
                self.push_inline(Inline::Text(mark.to_string()));
            }
        }
    }

    fn start(&mut self, tag: Tag) {
        match tag {
            Tag::Heading { level, .. } => {
                self.flush_paragraph();
                self.inline.clear();
                self.heading = Some(level as u8);
            }
            Tag::BlockQuote(_) => {
                self.flush_paragraph();
                self.in_quote = true;
            }
            Tag::CodeBlock(kind) => {
                let lang = match kind {
                    CodeBlockKind::Fenced(info) => {
                        let l = info.split_whitespace().next().unwrap_or("").to_string();
                        if l.is_empty() {
                            None
                        } else {
                            Some(l)
                        }
                    }
                    CodeBlockKind::Indented => None,
                };
                self.flush_paragraph();
                self.code = Some((lang, String::new()));
            }
            Tag::List(start) => {
                self.flush_paragraph();
                self.lists.push(ListBuild { ordered: start.is_some(), items: Vec::new(), cur: Vec::new(), cur_sublist: None });
            }
            Tag::Item => {
                if let Some(lb) = self.lists.last_mut() {
                    lb.cur = Vec::new();
                    lb.cur_sublist = None;
                }
            }
            Tag::Emphasis => self.italic += 1,
            Tag::Strong => self.bold += 1,
            Tag::Strikethrough => self.strike += 1,
            Tag::Link { dest_url, .. } => self.link = Some((dest_url.to_string(), String::new())),
            Tag::Image { dest_url, .. } => self.image = Some((dest_url.to_string(), String::new())),
            Tag::Table(_) => self.table = Some(TableBuild::default()),
            Tag::TableHead => {
                if let Some(t) = &mut self.table {
                    t.in_head = true;
                    t.cur_row.clear();
                }
            }
            Tag::TableRow => {
                if let Some(t) = &mut self.table {
                    t.cur_row.clear();
                }
            }
            Tag::TableCell => {
                if let Some(t) = &mut self.table {
                    t.cell.clear();
                }
            }
            Tag::FootnoteDefinition(id) => {
                self.flush_paragraph();
                self.footnote = Some((id.to_string(), Vec::new()));
            }
            Tag::MetadataBlock(MetadataBlockKind::YamlStyle) => self.metadata = Some(String::new()),
            Tag::MetadataBlock(_) => self.metadata = Some(String::new()),
            _ => {}
        }
    }

    fn end(&mut self, tag: TagEnd) {
        match tag {
            TagEnd::Heading(_) => {
                let text = plain_text(&self.inline).split_whitespace().collect::<Vec<_>>().join(" ");
                let level = self.heading.take().unwrap_or(1);
                if !text.is_empty() {
                    self.blocks.push(Block::Heading { level, text });
                }
                self.inline.clear();
            }
            TagEnd::Paragraph => {
                if let Some((_, inl)) = &mut self.footnote {
                    if !inl.is_empty() {
                        inl.push(Inline::Text(" ".to_string()));
                    }
                } else if !self.lists.is_empty() {
                    if let Some(lb) = self.lists.last_mut() {
                        if !lb.cur.is_empty() {
                            lb.cur.push(Inline::Text(" ".to_string()));
                        }
                    }
                } else if self.in_quote {
                    if !self.inline.is_empty() {
                        self.inline.push(Inline::Text(" ".to_string()));
                    }
                } else {
                    self.flush_paragraph();
                }
            }
            TagEnd::BlockQuote(_) => {
                self.in_quote = false;
                let inl = trim_ws(std::mem::take(&mut self.inline));
                if !plain_text(&inl).trim().is_empty() {
                    self.blocks.push(Block::Quote(inl));
                }
            }
            TagEnd::CodeBlock => {
                if let Some((lang, code)) = self.code.take() {
                    self.blocks.push(Block::CodeBlock { lang, code: code.trim_end_matches('\n').to_string() });
                }
            }
            TagEnd::List(_) => {
                if let Some(lb) = self.lists.pop() {
                    let items = lb.items;
                    let too_deep = self.lists.len() >= self.max_list_depth;
                    if let Some(parent) = self.lists.last_mut() {
                        if too_deep {
                            // 깊이 상한: 더 깊은 목록은 부모 항목들로 편다.
                            parent.items.extend(items);
                        } else {
                            parent.cur_sublist = Some(Box::new(NestedList { ordered: lb.ordered, items }));
                        }
                    } else if !items.is_empty() {
                        self.blocks.push(Block::List { ordered: lb.ordered, items });
                    }
                }
            }
            TagEnd::Item => {
                if let Some(lb) = self.lists.last_mut() {
                    let content = trim_ws(std::mem::take(&mut lb.cur));
                    let sublist = lb.cur_sublist.take();
                    if !plain_text(&content).trim().is_empty() || sublist.is_some() {
                        lb.items.push(ListItem { content, sublist });
                    }
                }
            }
            TagEnd::Emphasis => self.italic = self.italic.saturating_sub(1),
            TagEnd::Strong => self.bold = self.bold.saturating_sub(1),
            TagEnd::Strikethrough => self.strike = self.strike.saturating_sub(1),
            TagEnd::Link => {
                if let Some((url, text)) = self.link.take() {
                    let text = text.trim().to_string();
                    if !text.is_empty() {
                        self.push_inline(Inline::Link { text, url });
                    }
                }
            }
            TagEnd::Image => {
                if let Some((url, alt)) = self.image.take() {
                    let data = if url.starts_with("http://") || url.starts_with("https://") {
                        ImageData::Url(url)
                    } else if let Some(rest) = url.strip_prefix("data:") {
                        match rest.split_once(";base64,") {
                            Some((m, d)) => ImageData::Base64 { mime: m.to_string(), data: d.to_string() },
                            None => ImageData::Url(url.clone()),
                        }
                    } else {
                        ImageData::Path(url)
                    };
                    if self.table.is_some() || !self.lists.is_empty() || self.footnote.is_some() || self.link.is_some() {
                        self.text(&alt);
                    } else {
                        self.flush_paragraph();
                        self.blocks.push(Block::Image { alt, data });
                    }
                }
            }
            TagEnd::TableCell => {
                if let Some(t) = &mut self.table {
                    let cell = t.cell.split_whitespace().collect::<Vec<_>>().join(" ");
                    t.cur_row.push(cell);
                    t.cell.clear();
                }
            }
            TagEnd::TableHead => {
                if let Some(t) = &mut self.table {
                    t.headers = std::mem::take(&mut t.cur_row);
                    t.in_head = false;
                }
            }
            TagEnd::TableRow => {
                if let Some(t) = &mut self.table {
                    if !t.in_head {
                        t.rows.push(std::mem::take(&mut t.cur_row));
                    }
                }
            }
            TagEnd::Table => {
                if let Some(t) = self.table.take() {
                    self.blocks.push(Block::Table(Table::new(t.headers, t.rows)));
                }
            }
            TagEnd::FootnoteDefinition => {
                if let Some((id, inl)) = self.footnote.take() {
                    self.footnotes.push(Block::Footnote { id, content: trim_ws(inl) });
                }
            }
            TagEnd::MetadataBlock(_) => {
                if let Some(m) = self.metadata.take() {
                    for line in m.lines() {
                        if let Some(v) = line.strip_prefix("title:") {
                            let v = v.trim().trim_matches(['"', '\'']).trim();
                            if !v.is_empty() {
                                self.title = Some(v.to_string());
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }

    fn text(&mut self, s: &str) {
        if let Some((_, buf)) = &mut self.code {
            buf.push_str(s);
            return;
        }
        if let Some((_, a)) = &mut self.image {
            a.push_str(s);
            return;
        }
        if let Some((_, t)) = &mut self.link {
            t.push_str(s);
            return;
        }
        let inl = self.styled(s.to_string());
        self.push_inline(inl);
    }

    fn styled(&self, s: String) -> Inline {
        let mut i = Inline::Text(s);
        if self.strike > 0 {
            i = Inline::Strike(Box::new(i));
        }
        if self.italic > 0 {
            i = Inline::Italic(Box::new(i));
        }
        if self.bold > 0 {
            i = Inline::Bold(Box::new(i));
        }
        i
    }

    fn push_inline(&mut self, inl: Inline) {
        if let Some(t) = &mut self.table {
            t.cell.push_str(&inl.plain());
        } else if let Some((_, f)) = &mut self.footnote {
            f.push(inl);
        } else if let Some(lb) = self.lists.last_mut() {
            lb.cur.push(inl);
        } else {
            self.inline.push(inl);
        }
    }

    fn flush_paragraph(&mut self) {
        if self.heading.is_some() || self.code.is_some() || self.in_quote {
            return;
        }
        let inl = trim_ws(std::mem::take(&mut self.inline));
        if !plain_text(&inl).trim().is_empty() || inl.iter().any(|i| matches!(i, Inline::Math(_))) {
            self.blocks.push(Block::Paragraph(inl));
        }
    }
}

fn trim_ws(mut v: Vec<Inline>) -> Vec<Inline> {
    while matches!(v.last(), Some(Inline::Text(t)) if t.trim().is_empty()) || matches!(v.last(), Some(Inline::LineBreak)) {
        v.pop();
    }
    v
}

/// 태그와 주석을 지우고 글만 남긴다.
fn strip_tags(h: &str) -> String {
    let mut out = String::new();
    let mut in_tag = false;
    let mut in_comment = false;
    let cs: Vec<char> = h.chars().collect();
    let mut i = 0;
    while i < cs.len() {
        if in_comment {
            if cs[i..].starts_with(&['-', '-', '>']) {
                in_comment = false;
                i += 3;
                continue;
            }
        } else if in_tag {
            if cs[i] == '>' {
                in_tag = false;
            }
        } else if cs[i..].starts_with(&['<', '!', '-', '-']) {
            in_comment = true;
        } else if cs[i] == '<' {
            in_tag = true;
        } else {
            out.push(cs[i]);
        }
        i += 1;
    }
    out
}
