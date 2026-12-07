//! PPTX 파서 — README §7.
//!
//! - 슬라이드 순서는 `ppt/presentation.xml` 의 `p:sldIdLst` 와 그 관계 파일을 따른다 (발표 순서).
//!   파일 이름 순은 슬라이드를 재배열한 문서에서 틀리므로 목록이 없을 때만 쓴다.
//! - 슬라이드 사이에 `Block::PageBreak`. 제목 플레이스홀더(`title`, `ctrTitle`) → `Heading(2)`.
//! - 텍스트 상자 `<a:p>` → `Paragraph`, `<a:rPr b i strike>` → 서식, `<a:hlinkClick r:id>` → 링크.
//! - DrawingML 표 → `Table` (gridSpan·rowSpan 병합, hMerge·vMerge 자리는 덮인 칸).
//! - 그림 `<p:pic>` → 슬라이드 관계로 미디어를 찾아 `Image` (대체문은 `p:cNvPr descr`).

use std::collections::HashMap;
use std::io::Read;

use crate::error::ParseError;
use crate::ir::*;
use crate::options::ParseOptions;
use crate::parsers::ooxml::{ImageLoader, Rel, ZipPackage};
use crate::parsers::xml::{Ev, Tag, XmlReader};
use crate::registry::FormatParser;

const FMT: &str = "pptx";

pub struct PptxParser;

impl FormatParser for PptxParser {
    fn supported_extensions(&self) -> &[&str] {
        &["pptx", "pptm", "ppsx"]
    }

    fn name(&self) -> &'static str {
        "pptx"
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
        let slides = slide_order(&mut pkg, depth)?;
        let mut doc = Document::new(DocumentMetadata::new(SourceFormat::Pptx, filename));
        doc.metadata.page_count = Some(slides.len());
        read_core(&mut pkg, &mut doc.metadata, depth)?;
        let mut images = ImageLoader::new(opts.extract_images);
        for (i, slide) in slides.iter().enumerate() {
            if i > 0 {
                doc.blocks.push(Block::PageBreak);
            }
            let Some(xml) = pkg.read_str(slide)? else {
                doc.diagnose("pptx.slide_missing", format!("{slide} is listed but missing"), Some(i + 1));
                continue;
            };
            let rels = pkg.rels_for(slide, depth)?;
            let mut s = Slide::new(&rels);
            s.parse(&xml, depth, &mut pkg, &mut images)?;
            doc.blocks.extend(s.blocks);
        }
        images.report(&mut doc);
        Ok(doc)
    }
}

/// 발표 순서의 슬라이드 파트 경로.
fn slide_order(pkg: &mut ZipPackage, depth: usize) -> Result<Vec<String>, ParseError> {
    let mut out = Vec::new();
    if let Some(xml) = pkg.read_str("ppt/presentation.xml")? {
        let rels = pkg.rels_for("ppt/presentation.xml", depth)?;
        let mut r = XmlReader::new(&xml, FMT, depth);
        loop {
            match r.next()? {
                Ev::Eof => break,
                Ev::Start(t) | Ev::Empty(t) if t.local == "sldId" => {
                    if let Some(rel) = t.attr_ns("id").and_then(|id| rels.get(id)) {
                        if pkg.has(&rel.target) {
                            out.push(rel.target.clone());
                        }
                    }
                }
                _ => {}
            }
        }
    }
    if out.is_empty() {
        out = pkg.names_matching("ppt/slides/slide", ".xml");
    }
    Ok(out)
}

fn read_core(pkg: &mut ZipPackage, meta: &mut DocumentMetadata, depth: usize) -> Result<(), ParseError> {
    let Some(xml) = pkg.read_str("docProps/core.xml")? else { return Ok(()) };
    let mut r = XmlReader::new(&xml, FMT, depth);
    let mut cur = String::new();
    loop {
        match r.next()? {
            Ev::Eof => break,
            Ev::Start(t) => cur = t.local,
            Ev::Text(s) if !s.trim().is_empty() => match cur.as_str() {
                "title" => meta.title = Some(s.trim().to_string()),
                "creator" => meta.author = Some(s.trim().to_string()),
                _ => {}
            },
            Ev::End(_) => cur.clear(),
            _ => {}
        }
    }
    Ok(())
}

struct TableCtx {
    b: TableBuilder,
    row: Option<usize>,
    col: usize,
    cell: Option<(usize, usize, bool)>, // (rowSpan, gridSpan, covered)
    text: String,
}

struct Slide<'r> {
    rels: &'r HashMap<String, Rel>,
    blocks: Vec<Block>,
    stack: Vec<String>,
    runs: Vec<Inline>,
    title_shape: bool,
    bold: bool,
    italic: bool,
    strike: bool,
    run_start: usize,
    run_link: Option<String>,
    tables: Vec<TableCtx>,
    alt: Option<String>,
}

impl<'r> Slide<'r> {
    fn new(rels: &'r HashMap<String, Rel>) -> Self {
        Slide {
            rels,
            blocks: Vec::new(),
            stack: Vec::new(),
            runs: Vec::new(),
            title_shape: false,
            bold: false,
            italic: false,
            strike: false,
            run_start: 0,
            run_link: None,
            tables: Vec::new(),
            alt: None,
        }
    }

    fn parent(&self) -> &str {
        self.stack.last().map(String::as_str).unwrap_or("")
    }

    fn parse(&mut self, xml: &str, depth: usize, pkg: &mut ZipPackage, images: &mut ImageLoader) -> Result<(), ParseError> {
        let mut r = XmlReader::new(xml, FMT, depth);
        loop {
            match r.next()? {
                Ev::Eof => break,
                Ev::Start(t) => {
                    if t.local == "Fallback" {
                        r.skip_subtree()?;
                        continue;
                    }
                    self.tag(&t, true, pkg, images)?;
                    self.stack.push(t.local.clone());
                }
                Ev::Empty(t) => self.tag(&t, false, pkg, images)?,
                Ev::Text(s) => {
                    if self.parent() == "t" {
                        if let Some(tb) = self.tables.last_mut() {
                            tb.text.push_str(&s);
                        } else {
                            let mut i = Inline::Text(s);
                            if self.strike {
                                i = Inline::Strike(Box::new(i));
                            }
                            if self.italic {
                                i = Inline::Italic(Box::new(i));
                            }
                            if self.bold {
                                i = Inline::Bold(Box::new(i));
                            }
                            self.runs.push(i);
                        }
                    }
                }
                Ev::End(name) => {
                    self.stack.pop();
                    self.end(&name);
                }
            }
        }
        Ok(())
    }

    fn tag(&mut self, t: &Tag, is_start: bool, pkg: &mut ZipPackage, images: &mut ImageLoader) -> Result<(), ParseError> {
        let parent = self.parent().to_string();
        match t.local.as_str() {
            "sp" if is_start => self.title_shape = false,
            "ph" => {
                if matches!(t.attr("type"), Some("title") | Some("ctrTitle")) {
                    self.title_shape = true;
                }
            }
            "r" if is_start => {
                self.bold = false;
                self.italic = false;
                self.strike = false;
                self.run_link = None;
                self.run_start = self.runs.len();
            }
            "rPr" => {
                self.bold = matches!(t.attr("b"), Some("1") | Some("true"));
                self.italic = matches!(t.attr("i"), Some("1") | Some("true"));
                self.strike = matches!(t.attr("strike"), Some(s) if s != "noStrike");
            }
            "hlinkClick" if parent == "rPr" => {
                self.run_link = t
                    .attr_ns("id")
                    .and_then(|id| self.rels.get(id))
                    .filter(|r| r.external)
                    .map(|r| r.target.clone());
            }
            "p" if is_start && parent == "txBody" => self.runs.clear(),
            "br" => {
                if let Some(tb) = self.tables.last_mut() {
                    tb.text.push(' ');
                } else {
                    self.runs.push(Inline::LineBreak);
                }
            }
            "tbl" if is_start => self.tables.push(TableCtx { b: TableBuilder::new(), row: None, col: 0, cell: None, text: String::new() }),
            "tr" if is_start => {
                if let Some(tb) = self.tables.last_mut() {
                    tb.row = Some(tb.row.map_or(0, |r| r + 1));
                    tb.col = 0;
                }
            }
            "tc" => {
                if let Some(tb) = self.tables.last_mut() {
                    let rs = t.attr("rowSpan").and_then(|v| v.parse().ok()).unwrap_or(1);
                    let gs = t.attr("gridSpan").and_then(|v| v.parse().ok()).unwrap_or(1);
                    let covered = matches!(t.attr("hMerge"), Some("1") | Some("true"))
                        || matches!(t.attr("vMerge"), Some("1") | Some("true"));
                    tb.text.clear();
                    tb.cell = Some((rs, gs, covered));
                    if !is_start {
                        // 빈 셀 <a:tc/>.
                        Self::close_cell(tb);
                    }
                }
            }
            "cNvPr" => {
                let a = t.attr("descr").filter(|s| !s.trim().is_empty()).or_else(|| t.attr("title"));
                self.alt = a.map(|s| s.trim().to_string()).filter(|s| !s.is_empty());
            }
            "blip" => {
                let in_pic = self.stack.iter().any(|n| n == "pic");
                if !in_pic || !self.tables.is_empty() {
                    return Ok(());
                }
                let Some(rel) = t.attr("embed").and_then(|id| self.rels.get(id)).filter(|r| !r.external) else {
                    return Ok(());
                };
                let target = rel.target.clone();
                if let Some(data) = images.load(pkg, &target)? {
                    let alt = self.alt.take().unwrap_or_else(|| super::media::stem_of(&target));
                    self.blocks.push(Block::Image { alt, data });
                }
            }
            _ => {}
        }
        Ok(())
    }

    fn close_cell(tb: &mut TableCtx) {
        let Some((rs, gs, covered)) = tb.cell.take() else { return };
        let row = tb.row.unwrap_or(0);
        if !covered {
            let text = std::mem::take(&mut tb.text).split_whitespace().collect::<Vec<_>>().join(" ");
            tb.b.place(row, tb.col, text, rs, gs);
        }
        tb.col += 1;
    }

    fn end(&mut self, name: &str) {
        match name {
            "r" => {
                if let Some(url) = self.run_link.take() {
                    if self.run_start <= self.runs.len() {
                        let inner = self.runs.split_off(self.run_start);
                        let text = plain_text(&inner);
                        if text.trim().is_empty() {
                            self.runs.extend(inner);
                        } else {
                            self.runs.push(Inline::Link { text: text.trim().to_string(), url });
                        }
                    }
                }
            }
            "p" if self.parent() == "txBody" && self.tables.is_empty() => {
                let runs = std::mem::take(&mut self.runs);
                let plain = plain_text(&runs);
                if plain.trim().is_empty() {
                    return;
                }
                if self.title_shape {
                    let text = plain.split_whitespace().collect::<Vec<_>>().join(" ");
                    self.blocks.push(Block::Heading { level: 2, text });
                } else {
                    self.blocks.push(Block::Paragraph(runs));
                }
            }
            "p" if !self.tables.is_empty() => {
                if let Some(tb) = self.tables.last_mut() {
                    if !tb.text.is_empty() && !tb.text.ends_with(' ') {
                        tb.text.push(' ');
                    }
                }
            }
            "tc" => {
                if let Some(tb) = self.tables.last_mut() {
                    Self::close_cell(tb);
                }
            }
            "tbl" => {
                if let Some(ctx) = self.tables.pop() {
                    if let Some(t) = ctx.b.build() {
                        self.blocks.push(Block::Table(t));
                    }
                }
            }
            _ => {}
        }
    }
}
