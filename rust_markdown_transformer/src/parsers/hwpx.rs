//! HWPX(한컴 OWPML, KS X 6101) 파서 — README §7.
//!
//! - `Contents/header.xml`
//!   - `hh:style engName="Outline N"` → 헤딩 레벨
//!   - `hh:charPr` 의 `hh:bold`/`hh:italic`/`hh:strikeout` → 글자 서식 (`hp:run charPrIDRef`)
//!   - `hh:paraPr` 의 `hh:heading type=OUTLINE|NUMBER|BULLET level` → 개요 헤딩 / 번호·글머리 목록
//! - `Contents/section{N}.xml`
//!   - 문단은 **스택**과 컨테이너(표 셀, 각주)로 다룬다. 표·그림이 문단 한가운데 있어도
//!     앞 글 → 표 → 뒤 글 순서가 지켜진다 (0.1 은 표 앞 글과 각주 앞 글을 잃었다).
//!   - 표: `hp:cellAddr`(절대 위치) + `hp:cellSpan`(병합).
//!   - 각주·미주 `hp:footNote`/`hp:endNote` → 본문 `[^n]` + 문서 끝 `Footnote`.
//!   - 수식 `hp:equation/hp:script` → EqEdit → LaTeX ([`super::eqedit`]).
//!   - 머리말·꼬리말(`hp:header`/`hp:footer`)과 숨은 설명은 본문에서 뺀다.
//! - `Contents/content.hpf`: 제목·작성자·언어, 이미지 매니페스트.
//!
//! 요소 이름은 공개 OWPML 규격과 MIT `rhwp` 의 구조 학습을 바탕으로 한 clean-room 재구현이다.

use std::collections::HashMap;
use std::io::Read;

use crate::error::ParseError;
use crate::ir::*;
use crate::options::ParseOptions;
use crate::parsers::lists::{build_list, FlatItem};
use crate::parsers::ooxml::{ImageLoader, ZipPackage};
use crate::parsers::xml::{Ev, Tag, XmlReader};
use crate::registry::FormatParser;

const FMT: &str = "hwpx";

pub struct HwpxParser;

impl FormatParser for HwpxParser {
    fn supported_extensions(&self) -> &[&str] {
        &["hwpx"]
    }

    fn name(&self) -> &'static str {
        "hwpx"
    }

    fn can_parse_bytes(&self, _header: &[u8]) -> bool {
        false
    }

    fn parse(&self, input: &mut dyn Read, filename: &str) -> Result<Document, ParseError> {
        self.parse_with(input, filename, &ParseOptions::default())
    }

    fn parse_with(&self, input: &mut dyn Read, filename: &str, opts: &ParseOptions) -> Result<Document, ParseError> {
        let data = super::read_all(input, opts.limits.max_input_bytes, FMT)?;
        self.parse_owned(data, filename, opts)
    }

    fn parse_owned(&self, data: Vec<u8>, filename: &str, opts: &ParseOptions) -> Result<Document, ParseError> {
        let mut pkg = ZipPackage::open(data, FMT, opts.limits)?;
        let depth = opts.limits.max_nesting_depth;
        let head = parse_header(&mut pkg, depth)?;
        let sections = pkg.names_matching("Contents/section", ".xml");
        if sections.is_empty() {
            return Err(ParseError::container(FMT, "no Contents/section*.xml"));
        }
        let mut doc = Document::new(DocumentMetadata::new(SourceFormat::Hwpx, filename));
        let manifest = parse_manifest(&mut pkg, &mut doc.metadata, depth)?;

        let mut st = State {
            head: &head,
            manifest: &manifest,
            images: ImageLoader::new(opts.extract_images),
            notes: Vec::new(),
            note_seq: 0,
            depth,
            skipped: 0,
        };
        for section in &sections {
            let xml = pkg
                .read_str(section)?
                .ok_or_else(|| ParseError::container(FMT, format!("missing {section}")))?;
            let blocks = parse_section(&xml, &mut pkg, &mut st)?;
            doc.blocks.extend(blocks);
        }
        for (id, content) in std::mem::take(&mut st.notes) {
            doc.blocks.push(Block::Footnote { id, content });
        }
        if st.skipped > 0 {
            doc.diagnose(
                "hwpx.header_footer_removed",
                format!("{} header/footer/hidden-comment block(s) excluded from the body", st.skipped),
                None,
            );
        }
        st.images.report(&mut doc);
        Ok(doc)
    }
}

#[derive(Clone, Copy, PartialEq)]
enum ParaKind {
    Outline,
    Number,
    Bullet,
}

#[derive(Default)]
struct Head {
    heading: HashMap<String, u8>,
    chars: HashMap<String, (bool, bool, bool)>,
    paras: HashMap<String, (ParaKind, usize)>,
}

fn parse_header(pkg: &mut ZipPackage, depth: usize) -> Result<Head, ParseError> {
    let mut h = Head::default();
    let Some(xml) = pkg.read_str("Contents/header.xml")? else { return Ok(h) };
    let mut r = XmlReader::new(&xml, FMT, depth);
    let mut char_id: Option<String> = None;
    let mut cur_char = (false, false, false);
    let mut para_id: Option<String> = None;
    loop {
        match r.next()? {
            Ev::Eof => break,
            Ev::Start(t) | Ev::Empty(t) => match t.local.as_str() {
                "style" => {
                    let id = t.attr("id");
                    let eng = t.attr("engName").unwrap_or("");
                    let name = t.attr("name").unwrap_or("");
                    if let (Some(id), Some(l)) = (id, heading_level(eng).or_else(|| heading_level_ko(name))) {
                        h.heading.insert(id.to_string(), l);
                    }
                }
                "charPr" => {
                    char_id = t.attr("id").map(str::to_string);
                    cur_char = (false, false, false);
                }
                "bold" if char_id.is_some() => cur_char.0 = true,
                "italic" if char_id.is_some() => cur_char.1 = true,
                "strikeout" if char_id.is_some() => {
                    cur_char.2 = !matches!(t.attr("shape"), Some("NONE") | None);
                }
                "paraPr" => para_id = t.attr("id").map(str::to_string),
                "heading" if para_id.is_some() => {
                    let kind = match t.attr("type") {
                        Some("OUTLINE") => Some(ParaKind::Outline),
                        Some("NUMBER") => Some(ParaKind::Number),
                        Some("BULLET") => Some(ParaKind::Bullet),
                        _ => None,
                    };
                    let level = t.attr("level").and_then(|v| v.parse().ok()).unwrap_or(0);
                    if let (Some(k), Some(id)) = (kind, para_id.clone()) {
                        h.paras.insert(id, (k, level));
                    }
                }
                _ => {}
            },
            Ev::End(n) if n == "charPr" => {
                if let Some(id) = char_id.take() {
                    h.chars.insert(id, cur_char);
                }
            }
            Ev::End(n) if n == "paraPr" => para_id = None,
            _ => {}
        }
    }
    Ok(h)
}

/// content.hpf: 메타데이터 + 이미지 매니페스트(id → href).
fn parse_manifest(
    pkg: &mut ZipPackage,
    meta: &mut DocumentMetadata,
    depth: usize,
) -> Result<HashMap<String, String>, ParseError> {
    let mut out = HashMap::new();
    let Some(xml) = pkg.read_str("Contents/content.hpf")? else { return Ok(out) };
    let mut r = XmlReader::new(&xml, FMT, depth);
    let mut cur = String::new();
    loop {
        match r.next()? {
            Ev::Eof => break,
            Ev::Start(t) | Ev::Empty(t) if t.local == "item" => {
                let (Some(id), Some(href)) = (t.attr("id"), t.attr("href")) else { continue };
                let media = t.attr("media-type").unwrap_or("");
                if media.starts_with("image/") || super::media::mime_from_path(href).starts_with("image/") {
                    out.insert(id.to_string(), href.to_string());
                }
            }
            Ev::Start(t) => cur = t.local,
            Ev::Text(s) if !s.trim().is_empty() => {
                let v = s.trim().to_string();
                match cur.as_str() {
                    "title" => meta.title = Some(v),
                    "creator" => meta.author = Some(v),
                    "language" => meta.language = Some(v),
                    _ => {}
                }
            }
            Ev::End(_) => cur.clear(),
            _ => {}
        }
    }
    Ok(out)
}

struct State<'h> {
    head: &'h Head,
    manifest: &'h HashMap<String, String>,
    images: ImageLoader,
    notes: Vec<(String, Vec<Inline>)>,
    note_seq: usize,
    depth: usize,
    skipped: usize,
}

#[derive(Default)]
struct Para {
    runs: Vec<Inline>,
    style: Option<String>,
    para_pr: Option<String>,
    continued: bool,
    /// 이 문단이 열릴 때의 컨테이너 깊이.
    cont: usize,
}

enum Cont {
    Cell { row: Option<usize>, col: Option<usize>, rows: usize, cols: usize, text: String },
    Note { inlines: Vec<Inline> },
}

struct TableCtx {
    b: TableBuilder,
    row: usize,
    started: bool,
}

struct Sec<'a, 'h> {
    st: &'a mut State<'h>,
    pkg: &'a mut ZipPackage,
    blocks: Vec<Block>,
    list: Vec<FlatItem>,
    paras: Vec<Para>,
    conts: Vec<Cont>,
    tables: Vec<TableCtx>,
    stack: Vec<String>,
    fmt: (bool, bool, bool),
    script: Option<String>,
}

fn parse_section(xml: &str, pkg: &mut ZipPackage, st: &mut State) -> Result<Vec<Block>, ParseError> {
    let mut r = XmlReader::new(xml, FMT, st.depth);
    let mut s = Sec {
        st,
        pkg,
        blocks: Vec::new(),
        list: Vec::new(),
        paras: Vec::new(),
        conts: Vec::new(),
        tables: Vec::new(),
        stack: Vec::new(),
        fmt: (false, false, false),
        script: None,
    };
    loop {
        match r.next()? {
            Ev::Eof => break,
            Ev::Start(t) => {
                if matches!(t.local.as_str(), "header" | "footer" | "hiddenComment" | "masterPage") {
                    s.st.skipped += 1;
                    r.skip_subtree()?;
                    continue;
                }
                s.start(&t)?;
                s.stack.push(t.local.clone());
            }
            Ev::Empty(t) => s.empty(&t)?,
            Ev::Text(txt) => s.text(&txt),
            Ev::End(name) => {
                s.stack.pop();
                s.end(&name);
            }
        }
    }
    s.flush_list();
    Ok(s.blocks)
}

impl Sec<'_, '_> {
    fn parent(&self) -> &str {
        self.stack.last().map(String::as_str).unwrap_or("")
    }

    fn push_inline(&mut self, i: Inline) {
        if self.paras.is_empty() {
            self.paras.push(Para { cont: self.conts.len(), ..Default::default() });
        }
        self.paras.last_mut().expect("non-empty").runs.push(i);
    }

    fn styled(&self, s: &str) -> Inline {
        let (b, i, k) = self.fmt;
        let mut x = Inline::Text(s.to_string());
        if k {
            x = Inline::Strike(Box::new(x));
        }
        if i {
            x = Inline::Italic(Box::new(x));
        }
        if b {
            x = Inline::Bold(Box::new(x));
        }
        x
    }

    fn flush_list(&mut self) {
        if !self.list.is_empty() {
            let items = std::mem::take(&mut self.list);
            if let Some(b) = build_list(items, self.st.depth) {
                self.blocks.push(b);
            }
        }
    }

    fn emit(&mut self, b: Block) {
        self.flush_list();
        self.blocks.push(b);
    }

    /// 같은 컨테이너의 열린 문단 앞부분을 내보낸다 (표·그림·안쪽 문단 앞에서).
    fn flush_partial(&mut self) {
        let depth = self.conts.len();
        let Some(top) = self.paras.last_mut() else { return };
        if top.cont != depth {
            return;
        }
        if plain_text(&top.runs).trim().is_empty() && !top.runs.iter().any(|i| matches!(i, Inline::Math(_) | Inline::FootnoteRef(_))) {
            return;
        }
        let runs = std::mem::take(&mut top.runs);
        let style = top.style.clone();
        let para_pr = top.para_pr.clone();
        let was_continued = top.continued;
        top.continued = true;
        let p = Para { runs, style, para_pr, continued: was_continued, cont: depth };
        self.finish(p);
    }

    fn finish(&mut self, p: Para) {
        let has = !plain_text(&p.runs).trim().is_empty()
            || p.runs.iter().any(|i| matches!(i, Inline::Math(_) | Inline::FootnoteRef(_)));
        match self.conts.last_mut() {
            Some(Cont::Cell { text, .. }) => {
                if has {
                    if !text.is_empty() {
                        text.push(' ');
                    }
                    text.push_str(plain_text(&p.runs).trim());
                }
                return;
            }
            Some(Cont::Note { inlines }) => {
                if has {
                    if !inlines.is_empty() {
                        inlines.push(Inline::Text(" ".into()));
                    }
                    inlines.extend(p.runs);
                }
                return;
            }
            None => {}
        }
        if !has {
            return;
        }
        let text_of = |runs: &[Inline]| plain_text(runs).split_whitespace().collect::<Vec<_>>().join(" ");
        if !p.continued {
            if let Some(level) = p.style.as_ref().and_then(|s| self.st.head.heading.get(s).copied()) {
                self.emit(Block::Heading { level, text: text_of(&p.runs) });
                return;
            }
            if let Some((kind, level)) = p.para_pr.as_ref().and_then(|id| self.st.head.paras.get(id).copied()) {
                match kind {
                    ParaKind::Outline => {
                        let l = (level + 1).clamp(1, 6) as u8;
                        self.emit(Block::Heading { level: l, text: text_of(&p.runs) });
                        return;
                    }
                    ParaKind::Number | ParaKind::Bullet => {
                        self.list.push(FlatItem { level, ordered: kind == ParaKind::Number, content: p.runs });
                        return;
                    }
                }
            }
        }
        self.emit(Block::Paragraph(p.runs));
    }

    fn start(&mut self, t: &Tag) -> Result<(), ParseError> {
        match t.local.as_str() {
            "p" => {
                self.flush_partial();
                self.paras.push(Para {
                    style: t.attr("styleIDRef").map(str::to_string),
                    para_pr: t.attr("paraPrIDRef").map(str::to_string),
                    cont: self.conts.len(),
                    ..Default::default()
                });
            }
            "run" => self.set_char(t),
            "tbl" => {
                // 같은 컨테이너에서 열린 문단의 앞 글을 표보다 먼저 내보낸다.
                self.flush_partial();
                self.tables.push(TableCtx { b: TableBuilder::new(), row: 0, started: false });
            }
            "tr" => {
                if let Some(tb) = self.tables.last_mut() {
                    if tb.started {
                        tb.row += 1;
                    }
                    tb.started = true;
                }
            }
            "tc" => self.conts.push(Cont::Cell { row: None, col: None, rows: 1, cols: 1, text: String::new() }),
            "footNote" | "endNote" => self.conts.push(Cont::Note { inlines: Vec::new() }),
            "equation" => self.script = Some(String::new()),
            "pic" => {}
            _ => self.attrs(t)?,
        }
        Ok(())
    }

    fn empty(&mut self, t: &Tag) -> Result<(), ParseError> {
        match t.local.as_str() {
            // 빈 <hp:t/> 는 글자가 없다 (0.1 은 이것을 여는 태그로 보고 뒤 글을 잘못 모았다).
            "t" | "p" => {}
            "run" => self.set_char(t),
            "tab" if self.parent() == "t" || self.parent() == "run" => self.push_inline(self.styled("\t")),
            "lineBreak" => self.push_inline(Inline::LineBreak),
            "nbSpace" | "fwSpace" => self.push_inline(self.styled(" ")),
            "hyphen" => self.push_inline(self.styled("-")),
            _ => self.attrs(t)?,
        }
        Ok(())
    }

    fn attrs(&mut self, t: &Tag) -> Result<(), ParseError> {
        match t.local.as_str() {
            "cellAddr" => {
                if let Some(Cont::Cell { row, col, .. }) = self.conts.last_mut() {
                    *row = t.attr("rowAddr").and_then(|v| v.parse().ok());
                    *col = t.attr("colAddr").and_then(|v| v.parse().ok());
                }
            }
            "cellSpan" => {
                if let Some(Cont::Cell { rows, cols, .. }) = self.conts.last_mut() {
                    *rows = t.attr("rowSpan").and_then(|v| v.parse().ok()).unwrap_or(1).max(1);
                    *cols = t.attr("colSpan").and_then(|v| v.parse().ok()).unwrap_or(1).max(1);
                }
            }
            "img" => {
                if let Some(href) = t.attr("binaryItemIDRef").and_then(|id| self.st.manifest.get(id)).cloned() {
                    let alt = super::media::stem_of(&href);
                    if matches!(self.conts.last(), Some(Cont::Cell { .. })) {
                        self.push_inline(Inline::Text(format!(" {alt} ")));
                    } else if let Some(data) = self.st.images.load(self.pkg, &href)? {
                        self.flush_partial();
                        self.emit(Block::Image { alt, data });
                    }
                }
            }
            _ => {}
        }
        Ok(())
    }

    fn set_char(&mut self, t: &Tag) {
        self.fmt = t
            .attr("charPrIDRef")
            .and_then(|id| self.st.head.chars.get(id).copied())
            .unwrap_or((false, false, false));
    }

    fn text(&mut self, s: &str) {
        match self.parent() {
            "t" => {
                let i = self.styled(s);
                self.push_inline(i);
            }
            "script" => {
                if let Some(sc) = self.script.as_mut() {
                    sc.push_str(s);
                }
            }
            _ => {}
        }
    }

    fn end(&mut self, name: &str) {
        match name {
            "p" => {
                if let Some(p) = self.paras.pop() {
                    self.finish(p);
                }
            }
            "equation" => {
                if let Some(sc) = self.script.take() {
                    let latex = super::eqedit::to_latex(&sc);
                    if !latex.is_empty() {
                        self.push_inline(Inline::Math(latex));
                    }
                }
            }
            "footNote" | "endNote" => {
                if let Some(Cont::Note { inlines }) = self.conts.pop() {
                    self.st.note_seq += 1;
                    let id = self.st.note_seq.to_string();
                    self.st.notes.push((id.clone(), inlines));
                    self.push_inline(Inline::FootnoteRef(id));
                }
            }
            "tc" => {
                if let Some(Cont::Cell { row, col, rows, cols, text }) = self.conts.pop() {
                    if let Some(tb) = self.tables.last_mut() {
                        let r = row.unwrap_or(tb.row);
                        let c = col.unwrap_or_else(|| tb.b.next_free(r, 0));
                        let text = text.split_whitespace().collect::<Vec<_>>().join(" ");
                        tb.b.place(r, c, text, rows, cols);
                    }
                }
            }
            "tbl" => {
                if let Some(ctx) = self.tables.pop() {
                    let table = ctx.b.build();
                    match self.conts.last_mut() {
                        Some(Cont::Cell { text, .. }) => {
                            if let Some(t) = table {
                                for row in std::iter::once(&t.headers).chain(t.rows.iter()) {
                                    text.push(' ');
                                    text.push_str(&row.join(" "));
                                }
                            }
                        }
                        _ => {
                            if let Some(t) = table {
                                self.emit(Block::Table(t));
                            }
                        }
                    }
                }
            }
            "run" => self.fmt = (false, false, false),
            _ => {}
        }
    }
}

/// engName → Heading 레벨. "Outline N"/"Heading N" → N(1~6), "Title"→1, "Subtitle"→2.
fn heading_level(eng_name: &str) -> Option<u8> {
    let s = eng_name.trim().to_ascii_lowercase();
    if s == "title" {
        return Some(1);
    }
    if s == "subtitle" {
        return Some(2);
    }
    for prefix in ["outline", "heading"] {
        if let Some(rest) = s.strip_prefix(prefix) {
            let n = rest.trim().parse::<u8>().unwrap_or(1);
            return Some(n.clamp(1, 6));
        }
    }
    None
}

/// 한글 스타일 이름 "개요 N" → N.
fn heading_level_ko(name: &str) -> Option<u8> {
    let rest = name.trim().strip_prefix("개요")?.trim();
    rest.parse::<u8>().ok().map(|n| n.clamp(1, 6))
}
