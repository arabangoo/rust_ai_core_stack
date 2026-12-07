//! DOCX 파서 — README §7.
//!
//! - `styles.xml`: 스타일 → 헤딩 레벨(이름 `heading N`/`Title`, `w:outlineLvl`), 스타일에 걸린 번호.
//! - `numbering.xml`: (numId, ilvl) → 순서/비순서.
//! - `document.xml`: 문단을 **스택**으로 다룬다. 글상자처럼 문단 안의 문단이 열리면 바깥 문단의
//!   앞부분을 먼저 내보내고, 안쪽이 끝나면 바깥 문단을 이어 받는다 (0.1 은 바깥 글을 지웠다).
//!   `mc:Fallback` 은 `mc:Choice` 와 같은 내용의 사본이라 건너뛴다. 삭제 변경(`w:del`, `w:moveFrom`)도 뺀다.
//! - 표: `w:gridSpan`(가로 병합), `w:vMerge`(세로 병합) → [`TableBuilder`].
//! - 링크: `w:hyperlink r:id` 와 필드 코드 `HYPERLINK "url"`.
//! - 각주·미주: `footnotes.xml`/`endnotes.xml` → [`Block::Footnote`], 본문에는 [`Inline::FootnoteRef`].
//! - 수식: OMML → LaTeX ([`super::omml`]).
//! - 요소·속성은 네임스페이스 접두사가 아닌 로컬 이름으로 비교한다.

use std::collections::HashMap;
use std::io::Read;

use crate::error::ParseError;
use crate::ir::*;
use crate::options::ParseOptions;
use crate::parsers::lists::{build_list, FlatItem};
use crate::parsers::ooxml::{ImageLoader, Rel, ZipPackage};
use crate::parsers::xml::{Ev, Tag, XmlReader};
use crate::registry::FormatParser;

const FMT: &str = "docx";

pub struct DocxParser;

impl FormatParser for DocxParser {
    fn supported_extensions(&self) -> &[&str] {
        &["docx", "docm", "dotx"]
    }

    fn name(&self) -> &'static str {
        "docx"
    }

    fn can_parse_bytes(&self, _header: &[u8]) -> bool {
        false // ZIP 은 레지스트리가 내부 구조로 판별한다.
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
        let doc_xml = pkg
            .read_str("word/document.xml")?
            .ok_or_else(|| ParseError::container(FMT, "missing word/document.xml"))?;

        let mut doc = Document::new(DocumentMetadata::new(SourceFormat::Docx, filename));
        parse_core_props(&mut pkg, &mut doc.metadata, depth)?;

        let mut sh = Shared {
            styles: parse_styles(&mut pkg, depth)?,
            numbering: parse_numbering(&mut pkg, depth)?,
            rels: pkg.rels_for("word/document.xml", depth)?,
            images: ImageLoader::new(opts.extract_images),
            note_refs: Vec::new(),
            opts,
            unsupported: 0,
        };

        let mut r = XmlReader::new(&doc_xml, FMT, depth);
        let mut blocks = walk(&mut r, None, &mut pkg, &mut sh)?;

        // 각주·미주 (참조된 순서대로 문서 끝에).
        if !sh.note_refs.is_empty() {
            let mut notes: HashMap<String, Vec<Inline>> = HashMap::new();
            for (part, prefix) in [("word/footnotes.xml", ""), ("word/endnotes.xml", "e")] {
                notes.extend(parse_notes(&mut pkg, &mut sh, part, prefix)?);
            }
            for id in sh.note_refs.clone() {
                if let Some(content) = notes.remove(&id) {
                    blocks.push(Block::Footnote { id, content });
                }
            }
        }
        doc.blocks = blocks;
        sh.images.report(&mut doc);
        Ok(doc)
    }
}

struct Shared<'o> {
    styles: Styles,
    numbering: HashMap<(String, usize), bool>,
    rels: HashMap<String, Rel>,
    images: ImageLoader,
    note_refs: Vec<String>,
    opts: &'o ParseOptions,
    #[allow(dead_code)]
    unsupported: usize,
}

#[derive(Default)]
struct Styles {
    heading: HashMap<String, u8>,
    num: HashMap<String, (String, usize)>,
}

// ── 스타일·번호·속성 ──────────────────────────────────────────

fn parse_styles(pkg: &mut ZipPackage, depth: usize) -> Result<Styles, ParseError> {
    let mut st = Styles::default();
    let Some(xml) = pkg.read_str("word/styles.xml")? else { return Ok(st) };
    let mut r = XmlReader::new(&xml, FMT, depth);
    let mut cur: Option<String> = None;
    let mut cur_num: (Option<String>, usize) = (None, 0);
    loop {
        match r.next()? {
            Ev::Eof => break,
            Ev::Start(t) if t.local == "style" => {
                cur = t.attr("styleId").map(str::to_string);
                cur_num = (None, 0);
                if let Some(id) = &cur {
                    if let Some(l) = heading_from_name(id) {
                        st.heading.insert(id.clone(), l);
                    }
                }
            }
            Ev::Start(t) | Ev::Empty(t) => {
                let Some(id) = cur.clone() else { continue };
                match t.local.as_str() {
                    "name" => {
                        if let Some(l) = t.attr("val").and_then(heading_from_name) {
                            st.heading.insert(id, l);
                        }
                    }
                    "outlineLvl" => {
                        if let Some(l) = t.attr("val").and_then(|v| v.parse::<u8>().ok()) {
                            if l < 9 {
                                st.heading.entry(id).or_insert((l + 1).min(6));
                            }
                        }
                    }
                    "numId" => cur_num.0 = t.attr("val").map(str::to_string),
                    "ilvl" => cur_num.1 = t.attr("val").and_then(|v| v.parse().ok()).unwrap_or(0),
                    _ => {}
                }
            }
            Ev::End(n) if n == "style" => {
                if let (Some(id), (Some(num), lvl)) = (cur.take(), cur_num.clone()) {
                    if num != "0" {
                        st.num.insert(id, (num, lvl));
                    }
                }
            }
            _ => {}
        }
    }
    Ok(st)
}

fn heading_from_name(name: &str) -> Option<u8> {
    let s = name.trim().to_ascii_lowercase().replace(' ', "");
    if s == "title" {
        return Some(1);
    }
    if s == "subtitle" {
        return Some(2);
    }
    let rest = s.strip_prefix("heading")?;
    if rest.is_empty() {
        return Some(1);
    }
    rest.parse::<u8>().ok().map(|n| n.clamp(1, 6))
}

/// (numId, ilvl) → 순서 목록 여부.
fn parse_numbering(pkg: &mut ZipPackage, depth: usize) -> Result<HashMap<(String, usize), bool>, ParseError> {
    let mut out = HashMap::new();
    let Some(xml) = pkg.read_str("word/numbering.xml")? else { return Ok(out) };
    let mut r = XmlReader::new(&xml, FMT, depth);
    let mut abs: HashMap<String, HashMap<usize, bool>> = HashMap::new();
    let mut num_to_abs: Vec<(String, String)> = Vec::new();
    let mut cur_abs: Option<String> = None;
    let mut cur_lvl: usize = 0;
    let mut cur_num: Option<String> = None;
    loop {
        match r.next()? {
            Ev::Eof => break,
            Ev::Start(t) | Ev::Empty(t) => match t.local.as_str() {
                "abstractNum" => cur_abs = t.attr("abstractNumId").map(str::to_string),
                "lvl" => cur_lvl = t.attr("ilvl").and_then(|v| v.parse().ok()).unwrap_or(0),
                "numFmt" => {
                    if let Some(a) = &cur_abs {
                        let ordered = !matches!(t.attr("val"), Some("bullet") | Some("none") | None);
                        abs.entry(a.clone()).or_default().insert(cur_lvl, ordered);
                    }
                }
                "num" => cur_num = t.attr("numId").map(str::to_string),
                "abstractNumId" => {
                    if let (Some(n), Some(a)) = (cur_num.clone(), t.attr("val")) {
                        num_to_abs.push((n, a.to_string()));
                    }
                }
                _ => {}
            },
            Ev::End(n) if n == "abstractNum" => cur_abs = None,
            Ev::End(n) if n == "num" => cur_num = None,
            _ => {}
        }
    }
    for (n, a) in num_to_abs {
        if let Some(levels) = abs.get(&a) {
            for (lvl, ord) in levels {
                out.insert((n.clone(), *lvl), *ord);
            }
        }
    }
    Ok(out)
}

fn parse_core_props(pkg: &mut ZipPackage, meta: &mut DocumentMetadata, depth: usize) -> Result<(), ParseError> {
    let Some(xml) = pkg.read_str("docProps/core.xml")? else { return Ok(()) };
    let mut r = XmlReader::new(&xml, FMT, depth);
    let mut cur = String::new();
    loop {
        match r.next()? {
            Ev::Eof => break,
            Ev::Start(t) => cur = t.local,
            Ev::Text(s) => {
                let v = s.trim().to_string();
                if v.is_empty() {
                    continue;
                }
                match cur.as_str() {
                    "title" => meta.title = Some(v),
                    "creator" => meta.author = Some(v),
                    "language" => meta.language = Some(v),
                    "created" => {
                        meta.created_at = chrono::DateTime::parse_from_rfc3339(&v)
                            .ok()
                            .map(|d| d.with_timezone(&chrono::Utc));
                    }
                    _ => {}
                }
            }
            Ev::End(_) => cur.clear(),
            _ => {}
        }
    }
    Ok(())
}

fn parse_notes(
    pkg: &mut ZipPackage,
    sh: &mut Shared,
    part: &str,
    prefix: &str,
) -> Result<HashMap<String, Vec<Inline>>, ParseError> {
    let mut out = HashMap::new();
    let Some(xml) = pkg.read_str(part)? else { return Ok(out) };
    let depth = sh.opts.limits.max_nesting_depth;
    // 각주 파트는 자기 관계 파일을 가진다 (rId 가 본문과 다르다).
    let own_rels = pkg.rels_for(part, depth)?;
    let body_rels = std::mem::replace(&mut sh.rels, own_rels);
    let res = parse_notes_inner(pkg, sh, &xml, prefix, depth, &mut out);
    sh.rels = body_rels;
    res?;
    Ok(out)
}

fn parse_notes_inner(
    pkg: &mut ZipPackage,
    sh: &mut Shared,
    xml: &str,
    prefix: &str,
    depth: usize,
    out: &mut HashMap<String, Vec<Inline>>,
) -> Result<(), ParseError> {
    let mut r = XmlReader::new(xml, FMT, depth);
    loop {
        match r.next()? {
            Ev::Eof => break,
            Ev::Start(t) if t.local == "footnote" || t.local == "endnote" => {
                let kind = t.attr("type").unwrap_or("normal");
                let id = t.attr("id").unwrap_or("").to_string();
                let local = t.local.clone();
                let blocks = walk(&mut r, Some(&local), pkg, sh)?;
                if kind != "normal" || id.is_empty() {
                    continue;
                }
                let mut content: Vec<Inline> = Vec::new();
                for b in blocks {
                    let inl = match b {
                        Block::Paragraph(i) | Block::Quote(i) => i,
                        Block::Heading { text, .. } => vec![Inline::Text(text)],
                        Block::Math { latex, .. } => vec![Inline::Math(latex)],
                        _ => continue,
                    };
                    if !content.is_empty() {
                        content.push(Inline::Text(" ".into()));
                    }
                    content.extend(inl);
                }
                out.insert(format!("{prefix}{id}"), content);
            }
            _ => {}
        }
    }
    Ok(())
}

// ── 본문 순회 ────────────────────────────────────────────────

#[derive(Default)]
struct Para {
    runs: Vec<Inline>,
    style: Option<String>,
    num: Option<(String, usize)>,
    outline: Option<u8>,
    continued: bool,
}

#[derive(Clone, Copy, PartialEq)]
enum VMerge {
    No,
    Restart,
    Continue,
}

struct TableCtx {
    b: TableBuilder,
    row: Option<usize>,
    col: usize,
    in_cell: bool,
    cell: String,
    grid_span: usize,
    vmerge: VMerge,
}

impl TableCtx {
    fn new() -> Self {
        TableCtx { b: TableBuilder::new(), row: None, col: 0, in_cell: false, cell: String::new(), grid_span: 1, vmerge: VMerge::No }
    }
}

struct Field {
    instr: String,
    url: Option<String>,
    start: Option<usize>,
}

struct Walker<'a, 'o> {
    pkg: &'a mut ZipPackage,
    sh: &'a mut Shared<'o>,
    blocks: Vec<Block>,
    list: Vec<FlatItem>,
    paras: Vec<Para>,
    tables: Vec<TableCtx>,
    stack: Vec<String>,
    bold: bool,
    italic: bool,
    strike: bool,
    links: Vec<(Option<String>, usize)>,
    fields: Vec<Field>,
    alt: Option<String>,
}

/// `until` 요소의 End 까지(없으면 문서 끝까지) 순회해 블록을 돌려준다.
fn walk(r: &mut XmlReader, until: Option<&str>, pkg: &mut ZipPackage, sh: &mut Shared) -> Result<Vec<Block>, ParseError> {
    let mut w = Walker {
        pkg,
        sh,
        blocks: Vec::new(),
        list: Vec::new(),
        paras: Vec::new(),
        tables: Vec::new(),
        stack: Vec::new(),
        bold: false,
        italic: false,
        strike: false,
        links: Vec::new(),
        fields: Vec::new(),
        alt: None,
    };
    loop {
        match r.next()? {
            Ev::Eof => break,
            Ev::Start(t) => {
                match t.local.as_str() {
                    // 같은 내용의 대체 사본 / 삭제 변경 → 건너뛴다.
                    "Fallback" | "del" | "moveFrom" => {
                        r.skip_subtree()?;
                        continue;
                    }
                    "oMathPara" => {
                        let node = r.read_subtree(t)?;
                        let latex = super::omml::to_latex(&node);
                        w.flush_partial();
                        if !latex.is_empty() {
                            if w.in_cell() {
                                w.push_inline(Inline::Math(latex));
                            } else {
                                w.emit_block(Block::Math { latex, display: true });
                            }
                        }
                        continue;
                    }
                    "oMath" => {
                        let node = r.read_subtree(t)?;
                        let latex = super::omml::to_latex(&node);
                        if !latex.is_empty() {
                            w.push_inline(Inline::Math(latex));
                        }
                        continue;
                    }
                    _ => {}
                }
                w.start(&t)?;
                w.stack.push(t.local.clone());
            }
            Ev::Empty(t) => w.empty(&t)?,
            Ev::Text(s) => w.text(&s),
            Ev::End(name) => {
                w.stack.pop();
                if until == Some(name.as_str()) && !w.stack.iter().any(|n| n == &name) {
                    w.end(&name)?;
                    break;
                }
                w.end(&name)?;
            }
        }
    }
    w.flush_list();
    Ok(w.blocks)
}

impl Walker<'_, '_> {
    fn parent(&self) -> &str {
        self.stack.last().map(String::as_str).unwrap_or("")
    }

    fn grandparent(&self) -> &str {
        if self.stack.len() >= 2 {
            &self.stack[self.stack.len() - 2]
        } else {
            ""
        }
    }

    fn in_cell(&self) -> bool {
        self.tables.last().is_some_and(|t| t.in_cell)
    }

    fn push_inline(&mut self, i: Inline) {
        if self.paras.is_empty() {
            self.paras.push(Para::default());
        }
        self.paras.last_mut().expect("non-empty").runs.push(i);
    }

    fn styled(&self, s: &str) -> Inline {
        let mut i = Inline::Text(s.to_string());
        if self.strike {
            i = Inline::Strike(Box::new(i));
        }
        if self.italic {
            i = Inline::Italic(Box::new(i));
        }
        if self.bold {
            i = Inline::Bold(Box::new(i));
        }
        i
    }

    fn flush_list(&mut self) {
        if self.list.is_empty() {
            return;
        }
        let items = std::mem::take(&mut self.list);
        if let Some(b) = build_list(items, self.sh.opts.limits.max_nesting_depth) {
            self.blocks.push(b);
        }
    }

    fn emit_block(&mut self, b: Block) {
        self.flush_list();
        self.blocks.push(b);
    }

    /// 열린 문단의 앞부분을 내보낸다 (문단 안의 문단·그림 앞에서).
    fn flush_partial(&mut self) {
        let Some(top) = self.paras.last_mut() else { return };
        if plain_text(&top.runs).trim().is_empty() && !top.runs.iter().any(is_atomic) {
            return;
        }
        let runs = std::mem::take(&mut top.runs);
        top.continued = true;
        let p = Para { runs, continued: true, ..Default::default() };
        self.finish_para(p);
    }

    fn finish_para(&mut self, p: Para) {
        let has_content = !plain_text(&p.runs).trim().is_empty() || p.runs.iter().any(is_atomic);
        if self.in_cell() {
            if has_content {
                let t = self.tables.last_mut().expect("in cell");
                if !t.cell.is_empty() {
                    t.cell.push(' ');
                }
                t.cell.push_str(plain_text(&p.runs).trim());
            }
            return;
        }
        if !has_content {
            return;
        }
        let heading = if p.continued {
            None
        } else {
            p.outline
                .or_else(|| p.style.as_ref().and_then(|s| self.sh.styles.heading.get(s).copied()))
        };
        if let Some(level) = heading {
            let text = plain_text(&p.runs).split_whitespace().collect::<Vec<_>>().join(" ");
            self.emit_block(Block::Heading { level, text });
            return;
        }
        let num = p.num.clone().or_else(|| p.style.as_ref().and_then(|s| self.sh.styles.num.get(s).cloned()));
        if let Some((num_id, lvl)) = num.filter(|(n, _)| n != "0") {
            if !p.continued {
                let ordered = self.sh.numbering.get(&(num_id, lvl)).copied().unwrap_or(false);
                self.list.push(FlatItem { level: lvl, ordered, content: trim_runs(p.runs) });
                return;
            }
        }
        self.emit_block(Block::Paragraph(trim_runs(p.runs)));
    }

    fn start(&mut self, t: &Tag) -> Result<(), ParseError> {
        let parent = self.parent().to_string();
        match t.local.as_str() {
            "p" => {
                if !self.paras.is_empty() {
                    self.flush_partial();
                }
                self.paras.push(Para::default());
            }
            "r" => {
                self.bold = false;
                self.italic = false;
                self.strike = false;
            }
            "tbl" => {
                if !self.in_cell() {
                    self.flush_partial();
                }
                self.tables.push(TableCtx::new());
            }
            "tr" => {
                if let Some(tb) = self.tables.last_mut() {
                    tb.row = Some(tb.row.map_or(0, |r| r + 1));
                    tb.col = 0;
                }
            }
            "tc" => {
                if let Some(tb) = self.tables.last_mut() {
                    tb.in_cell = true;
                    tb.cell.clear();
                    tb.grid_span = 1;
                    tb.vmerge = VMerge::No;
                }
            }
            "hyperlink" => {
                let url = t
                    .attr_ns("id")
                    .and_then(|id| self.sh.rels.get(id))
                    .filter(|r| r.external || r.target.starts_with("http") || r.target.starts_with("mailto:"))
                    .map(|r| r.target.clone());
                let start = self.paras.last().map(|p| p.runs.len()).unwrap_or(0);
                self.links.push((url, start));
            }
            "fldSimple" => {
                let url = t.attr("instr").and_then(hyperlink_from_instr);
                let start = self.paras.last().map(|p| p.runs.len()).unwrap_or(0);
                self.links.push((url, start));
            }
            "docPr" => self.capture_alt(t),
            "blip" | "imagedata" => self.image(t)?,
            _ => self.prop(t, &parent),
        }
        Ok(())
    }

    fn empty(&mut self, t: &Tag) -> Result<(), ParseError> {
        let parent = self.parent().to_string();
        match t.local.as_str() {
            "p" => {
                // 빈 문단 <w:p/>.
            }
            "tab" if parent == "r" => self.push_inline(self.styled("\t")),
            "br" | "cr" if parent == "r" => {
                if self.in_cell() {
                    self.push_inline(Inline::Text(" ".into()));
                } else {
                    self.push_inline(Inline::LineBreak);
                }
            }
            "noBreakHyphen" => self.push_inline(self.styled("-")),
            "footnoteReference" | "endnoteReference" => {
                if let Some(id) = t.attr("id") {
                    let id = if t.local == "endnoteReference" { format!("e{id}") } else { id.to_string() };
                    if !self.sh.note_refs.contains(&id) {
                        self.sh.note_refs.push(id.clone());
                    }
                    self.push_inline(Inline::FootnoteRef(id));
                }
            }
            "fldChar" => self.field_char(t),
            "docPr" => self.capture_alt(t),
            "blip" | "imagedata" => self.image(t)?,
            _ => self.prop(t, &parent),
        }
        Ok(())
    }

    /// 속성 요소 (pPr / rPr / tcPr 하위).
    fn prop(&mut self, t: &Tag, parent: &str) {
        let val = t.attr("val");
        match t.local.as_str() {
            "pStyle" if parent == "pPr" => {
                if let Some(p) = self.paras.last_mut() {
                    p.style = val.map(str::to_string);
                }
            }
            "outlineLvl" if parent == "pPr" => {
                if let (Some(p), Some(l)) = (self.paras.last_mut(), val.and_then(|v| v.parse::<u8>().ok())) {
                    if l < 9 {
                        p.outline = Some((l + 1).min(6));
                    }
                }
            }
            "ilvl" if parent == "numPr" => {
                if let Some(p) = self.paras.last_mut() {
                    let lvl = val.and_then(|v| v.parse().ok()).unwrap_or(0);
                    let id = p.num.as_ref().map(|n| n.0.clone()).unwrap_or_default();
                    p.num = Some((id, lvl));
                }
            }
            "numId" if parent == "numPr" => {
                if let Some(p) = self.paras.last_mut() {
                    let lvl = p.num.as_ref().map(|n| n.1).unwrap_or(0);
                    p.num = Some((val.unwrap_or("0").to_string(), lvl));
                }
            }
            "b" | "bCs" if parent == "rPr" && self.grandparent() == "r" => {
                if t.local == "b" {
                    self.bold = !is_off(val);
                }
            }
            "i" if parent == "rPr" && self.grandparent() == "r" => self.italic = !is_off(val),
            "strike" | "dstrike" if parent == "rPr" && self.grandparent() == "r" => self.strike = !is_off(val),
            "gridSpan" if parent == "tcPr" => {
                if let Some(tb) = self.tables.last_mut() {
                    tb.grid_span = val.and_then(|v| v.parse().ok()).unwrap_or(1).max(1);
                }
            }
            "vMerge" if parent == "tcPr" => {
                if let Some(tb) = self.tables.last_mut() {
                    tb.vmerge = if val == Some("restart") { VMerge::Restart } else { VMerge::Continue };
                }
            }
            _ => {}
        }
    }

    fn text(&mut self, s: &str) {
        match self.parent() {
            "t" => {
                let i = self.styled(s);
                self.push_inline(i);
            }
            "instrText" => {
                if let Some(f) = self.fields.last_mut() {
                    f.instr.push_str(s);
                }
            }
            _ => {}
        }
    }

    fn field_char(&mut self, t: &Tag) {
        match t.attr("fldCharType") {
            Some("begin") => self.fields.push(Field { instr: String::new(), url: None, start: None }),
            Some("separate") => {
                let start = self.paras.last().map(|p| p.runs.len()).unwrap_or(0);
                if let Some(f) = self.fields.last_mut() {
                    f.url = hyperlink_from_instr(&f.instr);
                    f.start = Some(start);
                }
            }
            Some("end") => {
                if let Some(f) = self.fields.pop() {
                    if let (Some(url), Some(start)) = (f.url, f.start) {
                        self.wrap_link(url, start);
                    }
                }
            }
            _ => {}
        }
    }

    fn wrap_link(&mut self, url: String, start: usize) {
        let Some(p) = self.paras.last_mut() else { return };
        if start > p.runs.len() {
            return;
        }
        let inner: Vec<Inline> = p.runs.split_off(start);
        let text = plain_text(&inner);
        if text.trim().is_empty() {
            p.runs.extend(inner);
            return;
        }
        p.runs.push(Inline::Link { text: text.trim().to_string(), url });
    }

    fn capture_alt(&mut self, t: &Tag) {
        let a = t.attr("descr").filter(|s| !s.trim().is_empty()).or_else(|| t.attr("title"));
        self.alt = a.map(|s| s.trim().to_string()).filter(|s| !s.is_empty());
    }

    fn image(&mut self, t: &Tag) -> Result<(), ParseError> {
        let id = t.attr("embed").or_else(|| t.attr_ns("id"));
        let Some(target) = id.and_then(|i| self.sh.rels.get(i)).filter(|r| !r.external).map(|r| r.target.clone())
        else {
            return Ok(());
        };
        let alt = self.alt.take().unwrap_or_else(|| super::media::stem_of(&target));
        if self.in_cell() {
            self.push_inline(Inline::Text(format!(" {alt} ")));
            return Ok(());
        }
        let Some(data) = self.sh.images.load(self.pkg, &target)? else { return Ok(()) };
        self.flush_partial();
        self.emit_block(Block::Image { alt, data });
        Ok(())
    }

    fn end(&mut self, name: &str) -> Result<(), ParseError> {
        match name {
            "p" => {
                if let Some(p) = self.paras.pop() {
                    self.finish_para(p);
                }
            }
            "hyperlink" | "fldSimple" => {
                if let Some((Some(url), start)) = self.links.pop() {
                    self.wrap_link(url, start);
                }
            }
            "tc" => {
                if let Some(tb) = self.tables.last_mut() {
                    tb.in_cell = false;
                    let row = tb.row.unwrap_or(0);
                    let text = std::mem::take(&mut tb.cell).split_whitespace().collect::<Vec<_>>().join(" ");
                    let span = tb.grid_span;
                    let col = tb.b.next_free(row, tb.col);
                    let merged = tb.vmerge == VMerge::Continue && tb.b.extend_down(row, col);
                    if !merged {
                        tb.b.place(row, col, text, 1, span);
                    }
                    tb.col = col + span;
                }
            }
            "tbl" => {
                if let Some(ctx) = self.tables.pop() {
                    let table = ctx.b.build();
                    if let Some(parent) = self.tables.last_mut().filter(|p| p.in_cell) {
                        // 중첩 표 → 부모 셀에 평문으로.
                        if let Some(t) = table {
                            for row in std::iter::once(&t.headers).chain(t.rows.iter()) {
                                parent.cell.push(' ');
                                parent.cell.push_str(&row.join(" "));
                            }
                        }
                    } else if let Some(t) = table {
                        self.emit_block(Block::Table(t));
                    }
                }
            }
            _ => {}
        }
        Ok(())
    }
}

fn is_atomic(i: &Inline) -> bool {
    matches!(i, Inline::Math(_) | Inline::FootnoteRef(_))
}

fn trim_runs(mut runs: Vec<Inline>) -> Vec<Inline> {
    while matches!(runs.last(), Some(Inline::LineBreak)) {
        runs.pop();
    }
    while matches!(runs.first(), Some(Inline::LineBreak)) {
        runs.remove(0);
    }
    runs
}

/// `<w:b w:val="false"/>` / `"0"` → 끔. 그 외(빈 태그 포함) → 켬.
fn is_off(val: Option<&str>) -> bool {
    matches!(val, Some("false") | Some("0") | Some("none") | Some("off"))
}

/// 필드 명령 ` HYPERLINK "http://..." \o "tip" ` 에서 주소.
fn hyperlink_from_instr(instr: &str) -> Option<String> {
    let s = instr.trim();
    let rest = s.strip_prefix("HYPERLINK").or_else(|| s.strip_prefix("hyperlink"))?.trim();
    if rest.starts_with("\\l") {
        return None; // 문서 안 책갈피.
    }
    let start = rest.find('"')?;
    let end = rest[start + 1..].find('"')? + start + 1;
    let url = rest[start + 1..end].trim();
    if url.is_empty() {
        None
    } else {
        Some(url.to_string())
    }
}
