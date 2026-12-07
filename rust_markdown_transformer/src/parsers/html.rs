//! HTML 파서 — README §7. `scraper`(html5ever 기반) DOM 순회 → IR.
//!
//! - 문자 인코딩: BOM → `<meta charset>` / `http-equiv` 선언 → UTF-8 순으로 정한다 (EUC-KR 페이지 지원).
//! - 주 콘텐츠: `<article>` → `<main>` → `<body>`. `script/style/nav/aside` 등은 건너뛰고,
//!   `header/footer` 는 페이지 전체(`body`)를 볼 때만 건너뛴다 (기사 안의 머리글은 제목을 담는다).
//! - 숨김: `hidden` 속성, 인라인 `display:none`, `visibility:hidden` 요소와 제로폭 문자(U+200B, U+2060,
//!   U+FEFF)는 `include_hidden` 이 아니면 뺀다. CSS 파일까지 계산하지는 않는다. 뺀 양은 진단에 남는다.
//! - 문단 안 이미지는 앞 글 → 이미지 → 뒤 글 순서의 블록으로 나눈다. 목록·표·링크 안의 이미지는 대체문으로.
//! - 표: `rowspan`/`colspan` → 병합, `<caption>` → 캡션. 중첩 표의 행은 바깥 표에 섞지 않는다.
//! - DOM 재귀 깊이는 `max_nesting_depth` 에서 멈추고 그 아래는 평문으로 모은다 (스택 넘침 방지).

use std::io::Read;

use scraper::{ElementRef, Html, Node};

use crate::error::ParseError;
use crate::ir::*;
use crate::options::ParseOptions;
use crate::registry::FormatParser;

const FMT: &str = "html";

pub struct HtmlParser;

impl FormatParser for HtmlParser {
    fn supported_extensions(&self) -> &[&str] {
        &["html", "htm", "xhtml"]
    }

    fn name(&self) -> &'static str {
        "html"
    }

    fn can_parse_bytes(&self, header: &[u8]) -> bool {
        let s = String::from_utf8_lossy(header).to_ascii_lowercase();
        let s = s.trim_start_matches('\u{feff}').trim_start();
        s.starts_with("<!doctype html") || s.starts_with("<html")
    }

    fn parse(&self, input: &mut dyn Read, filename: &str) -> Result<Document, ParseError> {
        self.parse_with(input, filename, &ParseOptions::default())
    }

    fn parse_with(&self, input: &mut dyn Read, filename: &str, opts: &ParseOptions) -> Result<Document, ParseError> {
        let data = super::read_all(input, opts.limits.max_input_bytes, FMT)?;
        self.parse_owned(data, filename, opts)
    }

    fn parse_owned(&self, data: Vec<u8>, filename: &str, opts: &ParseOptions) -> Result<Document, ParseError> {
        let mut doc = Document::new(DocumentMetadata::new(SourceFormat::Html, filename));
        let (html, enc, had_errors) = decode(&data);
        if had_errors {
            doc.diagnose("html.decode_replaced", format!("invalid {enc} byte sequences were replaced with U+FFFD"), None);
        }
        let dom = Html::parse_document(&html);

        doc.metadata.title = select_text(&dom, "title");
        doc.metadata.author = select_first(&dom, "meta[name=author]")
            .and_then(|m| m.value().attr("content"))
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        doc.metadata.language = select_first(&dom, "html")
            .and_then(|h| h.value().attr("lang"))
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());

        let (root, content_root) = match select_first(&dom, "article").or_else(|| select_first(&dom, "main")) {
            Some(r) => (r, true),
            None => (select_first(&dom, "body").unwrap_or_else(|| dom.root_element()), false),
        };

        let mut ctx = Ctx {
            blocks: Vec::new(),
            inline_buf: Vec::new(),
            content_root,
            keep_hidden: opts.include_hidden,
            max_depth: opts.limits.max_nesting_depth.max(8),
            hidden: 0,
            zero_width: 0,
            depth_hits: 0,
        };
        ctx.walk_blocks(root, 0);
        ctx.flush_paragraph();

        if ctx.hidden > 0 {
            doc.diagnose(
                "html.hidden_removed",
                format!("{} hidden element(s) (hidden / display:none / visibility:hidden) were excluded", ctx.hidden),
                None,
            );
        }
        if ctx.zero_width > 0 {
            doc.diagnose("html.zero_width_removed", format!("{} zero-width character(s) removed", ctx.zero_width), None);
        }
        if ctx.depth_hits > 0 {
            doc.diagnose(
                "html.depth_limited",
                format!("{} subtree(s) deeper than max_nesting_depth were flattened to plain text", ctx.depth_hits),
                None,
            );
        }
        doc.blocks = ctx.blocks;
        Ok(doc)
    }
}

/// 바이트 → 문자열. (문자열, 쓴 인코딩 이름, 대체 문자가 생겼는지)
fn decode(data: &[u8]) -> (String, &'static str, bool) {
    if let Some((enc, bom_len)) = encoding_rs::Encoding::for_bom(data) {
        let (s, had) = enc.decode_without_bom_handling(&data[bom_len..]);
        return (s.into_owned(), enc.name(), had);
    }
    if let Some(enc) = declared_charset(data) {
        let (s, had) = enc.decode_without_bom_handling(data);
        return (s.into_owned(), enc.name(), had);
    }
    match std::str::from_utf8(data) {
        Ok(s) => (s.to_string(), "UTF-8", false),
        Err(_) => (String::from_utf8_lossy(data).into_owned(), "UTF-8", true),
    }
}

/// 앞부분 2KB 에서 `charset=` 선언을 찾는다.
fn declared_charset(data: &[u8]) -> Option<&'static encoding_rs::Encoding> {
    let head = String::from_utf8_lossy(&data[..data.len().min(2048)]).to_ascii_lowercase();
    let i = head.find("charset")?;
    let rest = head[i + 7..].trim_start().strip_prefix('=')?.trim_start();
    let rest = rest.trim_start_matches(['"', '\'']);
    let label: String = rest.chars().take_while(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | ':' | '.')).collect();
    let enc = encoding_rs::Encoding::for_label(label.as_bytes())?;
    // UTF-16 선언은 ASCII 로 읽힌 문서라면 거짓이다 (WHATWG 규칙: UTF-8 로 본다).
    if enc == encoding_rs::UTF_16LE || enc == encoding_rs::UTF_16BE {
        return Some(encoding_rs::UTF_8);
    }
    Some(enc)
}

/// 인라인 수집 결과: 글 또는 (문단을 끊어야 하는) 이미지.
enum Piece {
    Inline(Inline),
    Image(Block),
}

struct Ctx {
    blocks: Vec<Block>,
    inline_buf: Vec<Piece>,
    content_root: bool,
    keep_hidden: bool,
    max_depth: usize,
    hidden: usize,
    zero_width: usize,
    depth_hits: usize,
}

impl Ctx {
    fn flush_paragraph(&mut self) {
        let pieces = std::mem::take(&mut self.inline_buf);
        self.emit_pieces(pieces, Block::Paragraph);
    }

    /// 글 조각은 `make` 블록으로 묶고 이미지는 그 사이에 따로 둔다.
    fn emit_pieces(&mut self, pieces: Vec<Piece>, make: fn(Vec<Inline>) -> Block) {
        let mut run: Vec<Inline> = Vec::new();
        let flush = |run: &mut Vec<Inline>, blocks: &mut Vec<Block>| {
            let r = trim_inlines(std::mem::take(run));
            if !plain_text(&r).trim().is_empty() {
                blocks.push(make(r));
            }
        };
        for p in pieces {
            match p {
                Piece::Inline(i) => run.push(i),
                Piece::Image(b) => {
                    flush(&mut run, &mut self.blocks);
                    self.blocks.push(b);
                }
            }
        }
        flush(&mut run, &mut self.blocks);
    }

    fn is_skipped(&self, el: &ElementRef) -> bool {
        let name = el.value().name();
        if matches!(
            name,
            "script" | "style" | "noscript" | "template" | "head" | "nav" | "aside" | "svg" | "canvas" | "iframe" | "object"
        ) {
            return true;
        }
        if matches!(name, "header" | "footer") && !self.content_root {
            return true;
        }
        false
    }

    /// 숨김 요소면 true (세고 건너뛴다).
    fn is_hidden(&mut self, el: &ElementRef) -> bool {
        if self.keep_hidden {
            return false;
        }
        let v = el.value();
        let hidden = v.attr("hidden").is_some()
            || v.attr("style").is_some_and(|s| {
                let s: String = s.to_ascii_lowercase().chars().filter(|c| !c.is_whitespace()).collect();
                s.contains("display:none") || s.contains("visibility:hidden")
            })
            || (v.name() == "input" && v.attr("type").is_some_and(|t| t.eq_ignore_ascii_case("hidden")));
        if hidden {
            self.hidden += 1;
        }
        hidden
    }

    fn clean_text(&mut self, t: &str) -> String {
        if self.keep_hidden {
            return t.to_string();
        }
        let mut out = String::with_capacity(t.len());
        for c in t.chars() {
            if matches!(c, '\u{200B}' | '\u{2060}' | '\u{FEFF}') {
                self.zero_width += 1;
            } else {
                out.push(c);
            }
        }
        out
    }

    /// 블록 레벨 순회 — 텍스트/인라인은 inline_buf 에 모으고, 블록 요소를 만나면 flush.
    fn walk_blocks(&mut self, el: ElementRef, depth: usize) {
        if depth > self.max_depth {
            self.depth_hits += 1;
            let t = collapse(&self.plain_of(el));
            if !t.is_empty() {
                self.inline_buf.push(Piece::Inline(Inline::Text(t)));
            }
            return;
        }
        for child in el.children() {
            match child.value() {
                Node::Text(t) => {
                    let t = self.clean_text(t);
                    push_inline_text(&mut self.inline_buf, &t);
                }
                Node::Element(_) => {
                    let Some(ce) = ElementRef::wrap(child) else { continue };
                    if self.is_skipped(&ce) || self.is_hidden(&ce) {
                        continue;
                    }
                    let name = ce.value().name();
                    if is_inline(name) {
                        let mut pieces = std::mem::take(&mut self.inline_buf);
                        self.collect_inlines(ce, &mut pieces, true, depth + 1);
                        self.inline_buf = pieces;
                    } else {
                        self.flush_paragraph();
                        self.handle_block(ce, name, depth + 1);
                    }
                }
                _ => {}
            }
        }
    }

    fn handle_block(&mut self, el: ElementRef, name: &str, depth: usize) {
        match name {
            "h1" | "h2" | "h3" | "h4" | "h5" | "h6" => {
                let level = name[1..].parse::<u8>().unwrap_or(1);
                let text = collapse(&self.plain_of(el));
                if !text.is_empty() {
                    self.blocks.push(Block::Heading { level, text });
                }
            }
            "p" => {
                let mut pieces = Vec::new();
                self.collect_inlines(el, &mut pieces, true, depth);
                self.emit_pieces(pieces, Block::Paragraph);
            }
            "ul" | "ol" => {
                let items = self.parse_list_items(el, depth, 0);
                if !items.is_empty() {
                    self.blocks.push(Block::List { ordered: name == "ol", items });
                }
            }
            "table" => {
                if let Some(table) = self.parse_table(el) {
                    self.blocks.push(Block::Table(table));
                }
            }
            "pre" => {
                let (lang, code) = self.parse_pre(el);
                if !code.trim().is_empty() {
                    self.blocks.push(Block::CodeBlock { lang, code });
                }
            }
            "blockquote" => {
                let mut pieces = Vec::new();
                self.collect_inlines(el, &mut pieces, true, depth);
                self.emit_pieces(pieces, Block::Quote);
            }
            "hr" => self.blocks.push(Block::HorizontalRule),
            "img" => {
                if let Some(img) = parse_img(el) {
                    self.blocks.push(img);
                }
            }
            "br" => {}
            // div/section/그 외 컨테이너 → 내부로 재귀.
            _ => {
                self.walk_blocks(el, depth);
                self.flush_paragraph();
            }
        }
    }

    fn parse_list_items(&mut self, list: ElementRef, depth: usize, list_depth: usize) -> Vec<ListItem> {
        let mut items = Vec::new();
        for child in list.children() {
            let Some(li) = ElementRef::wrap(child) else { continue };
            if li.value().name() != "li" || self.is_hidden(&li) {
                continue;
            }
            let mut pieces = Vec::new();
            let mut sublist: Option<Box<NestedList>> = None;
            for c in li.children() {
                match c.value() {
                    Node::Text(t) => {
                        let t = self.clean_text(t);
                        push_inline_text(&mut pieces, &t);
                    }
                    Node::Element(_) => {
                        let Some(ce) = ElementRef::wrap(c) else { continue };
                        if self.is_skipped(&ce) || self.is_hidden(&ce) {
                            continue;
                        }
                        let cn = ce.value().name();
                        if (cn == "ul" || cn == "ol") && list_depth + 1 < self.max_depth.min(32) {
                            let items = self.parse_list_items(ce, depth + 1, list_depth + 1);
                            match &mut sublist {
                                Some(s) => s.items.extend(items),
                                None => sublist = Some(Box::new(NestedList { ordered: cn == "ol", items })),
                            }
                        } else {
                            self.collect_inlines(ce, &mut pieces, false, depth + 1);
                            if !is_inline(cn) {
                                pieces.push(Piece::Inline(Inline::Text(" ".into())));
                            }
                        }
                    }
                    _ => {}
                }
            }
            let content = trim_inlines(pieces.into_iter().filter_map(piece_inline).collect());
            if !plain_text(&content).trim().is_empty() || sublist.is_some() {
                items.push(ListItem { content, sublist });
            }
        }
        items
    }

    fn parse_table(&mut self, table: ElementRef) -> Option<Table> {
        let mut b = TableBuilder::new();
        let mut caption = None;
        let mut row = 0usize;
        // 이 표의 행만: table > tr, table > (thead|tbody|tfoot) > tr. 중첩 표의 행은 셀 글로 들어간다.
        let mut rows: Vec<ElementRef> = Vec::new();
        for c in table.children().filter_map(ElementRef::wrap) {
            match c.value().name() {
                "tr" => rows.push(c),
                "thead" | "tbody" | "tfoot" => rows.extend(c.children().filter_map(ElementRef::wrap).filter(|e| e.value().name() == "tr")),
                "caption" => caption = Some(collapse(&self.plain_of(c))).filter(|s| !s.is_empty()),
                _ => {}
            }
        }
        for tr in rows {
            if self.is_hidden(&tr) {
                continue;
            }
            let mut col = 0usize;
            let mut any = false;
            for cell in tr.children().filter_map(ElementRef::wrap) {
                let n = cell.value().name();
                if n != "td" && n != "th" {
                    continue;
                }
                any = true;
                let span = |k: &str, max: usize| {
                    cell.value().attr(k).and_then(|v| v.trim().parse::<usize>().ok()).unwrap_or(1).clamp(1, max)
                };
                let cs = span("colspan", 1000);
                let rs = span("rowspan", 1000);
                col = b.next_free(row, col);
                let text = collapse(&self.plain_of(cell));
                b.place(row, col, text, rs, cs);
                col += cs;
            }
            if any {
                row += 1;
            }
        }
        let mut t = b.build()?;
        t.caption = caption;
        Some(t)
    }

    fn parse_pre(&mut self, pre: ElementRef) -> (Option<String>, String) {
        let mut lang = None;
        for d in pre.descendants() {
            if let Some(ce) = ElementRef::wrap(d) {
                if ce.value().name() == "code" {
                    if let Some(class) = ce.value().attr("class") {
                        lang = class
                            .split_whitespace()
                            .find_map(|c| c.strip_prefix("language-").or_else(|| c.strip_prefix("lang-")))
                            .map(|s| s.to_string());
                    }
                    break;
                }
            }
        }
        let code = self.plain_of(pre).trim_end().to_string();
        (lang, code)
    }

    /// 숨김 요소를 빼고 하위 글을 모은다 (반복 순회 — 깊은 DOM 에서도 스택을 쓰지 않는다).
    fn plain_of(&mut self, el: ElementRef) -> String {
        enum Step<N> {
            Node(N),
            Space,
        }
        let mut s = String::new();
        let mut stack: Vec<Step<_>> = el.children().collect::<Vec<_>>().into_iter().rev().map(Step::Node).collect();
        while let Some(step) = stack.pop() {
            let n = match step {
                Step::Space => {
                    s.push(' ');
                    continue;
                }
                Step::Node(n) => n,
            };
            match n.value() {
                Node::Text(t) => {
                    let t = self.clean_text(t);
                    s.push_str(&t);
                }
                Node::Element(e) => {
                    if let Some(er) = ElementRef::wrap(n) {
                        if self.is_skipped(&er) || self.is_hidden(&er) {
                            continue;
                        }
                        if e.name() == "br" {
                            s.push('\n');
                        }
                        if e.name() == "img" {
                            if let Some(a) = e.attr("alt").filter(|a| !a.trim().is_empty()) {
                                s.push(' ');
                                s.push_str(a.trim());
                                s.push(' ');
                            }
                        }
                    }
                    // 블록 요소(셀, 문단, 중첩 표) 앞뒤는 낱말이 붙지 않게 띄운다.
                    let block = !is_inline(e.name());
                    if block {
                        s.push(' ');
                        stack.push(Step::Space);
                    }
                    for c in n.children().collect::<Vec<_>>().into_iter().rev() {
                        stack.push(Step::Node(c));
                    }
                }
                _ => {}
            }
        }
        s
    }

    /// 인라인 수집. `split_images` 면 이미지를 블록 조각으로, 아니면 대체문으로 남긴다.
    fn collect_inlines(&mut self, el: ElementRef, out: &mut Vec<Piece>, split_images: bool, depth: usize) {
        if depth > self.max_depth {
            self.depth_hits += 1;
            let t = collapse(&self.plain_of(el));
            if !t.is_empty() {
                out.push(Piece::Inline(Inline::Text(t)));
            }
            return;
        }
        for child in el.children() {
            match child.value() {
                Node::Text(t) => {
                    let t = self.clean_text(t);
                    push_inline_text(out, &t);
                }
                Node::Element(_) => {
                    let Some(ce) = ElementRef::wrap(child) else { continue };
                    if self.is_skipped(&ce) || self.is_hidden(&ce) {
                        continue;
                    }
                    let name = ce.value().name();
                    match name {
                        "b" | "strong" | "i" | "em" | "del" | "s" | "strike" => {
                            let mut inner = Vec::new();
                            self.collect_inlines(ce, &mut inner, split_images, depth + 1);
                            for p in inner {
                                match p {
                                    Piece::Inline(i) => {
                                        let w = match name {
                                            "b" | "strong" => Inline::Bold(Box::new(i)),
                                            "i" | "em" => Inline::Italic(Box::new(i)),
                                            _ => Inline::Strike(Box::new(i)),
                                        };
                                        out.push(Piece::Inline(w));
                                    }
                                    img => out.push(img),
                                }
                            }
                        }
                        "code" => {
                            let code = self.plain_of(ce);
                            if !code.is_empty() {
                                out.push(Piece::Inline(Inline::Code(code)));
                            }
                        }
                        "a" => {
                            let mut text = collapse(&self.plain_of(ce));
                            let url = ce.value().attr("href").unwrap_or("").trim().to_string();
                            if text.is_empty() {
                                // 그림만 있는 링크 → 대체문.
                                text = ce
                                    .descendants()
                                    .filter_map(ElementRef::wrap)
                                    .find(|e| e.value().name() == "img")
                                    .and_then(|e| e.value().attr("alt"))
                                    .map(collapse)
                                    .unwrap_or_default();
                            }
                            if !text.is_empty() {
                                out.push(Piece::Inline(Inline::Link { text, url }));
                            }
                        }
                        "br" => out.push(Piece::Inline(Inline::LineBreak)),
                        "img" => {
                            if split_images {
                                if let Some(b) = parse_img(ce) {
                                    out.push(Piece::Image(b));
                                }
                            } else if let Some(a) = ce.value().attr("alt").map(collapse).filter(|a| !a.is_empty()) {
                                out.push(Piece::Inline(Inline::Text(format!(" {a} "))));
                            }
                        }
                        _ => {
                            let block = !is_inline(name);
                            if block {
                                out.push(Piece::Inline(Inline::Text(" ".into())));
                            }
                            self.collect_inlines(ce, out, split_images, depth + 1);
                            if block {
                                out.push(Piece::Inline(Inline::Text(" ".into())));
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    }
}

fn piece_inline(p: Piece) -> Option<Inline> {
    match p {
        Piece::Inline(i) => Some(i),
        Piece::Image(Block::Image { alt, .. }) if !alt.trim().is_empty() => Some(Inline::Text(format!(" {alt} "))),
        Piece::Image(_) => None,
    }
}

fn parse_img(el: ElementRef) -> Option<Block> {
    let src = el.value().attr("src")?.trim();
    if src.is_empty() {
        return None;
    }
    let alt = el.value().attr("alt").unwrap_or("").to_string();
    let data = if src.starts_with("http://") || src.starts_with("https://") || src.starts_with("//") {
        ImageData::Url(src.to_string())
    } else if let Some(rest) = src.strip_prefix("data:") {
        match rest.split_once(";base64,") {
            Some((meta, b64)) => ImageData::Base64 { mime: meta.to_string(), data: b64.to_string() },
            None => ImageData::Url(src.to_string()),
        }
    } else {
        ImageData::Path(src.to_string())
    };
    Some(Block::Image { alt, data })
}

/// 앞뒤 공백 조각과 줄바꿈을 걷어낸다.
fn trim_inlines(mut v: Vec<Inline>) -> Vec<Inline> {
    loop {
        match v.first() {
            Some(Inline::LineBreak) => {
                v.remove(0);
            }
            Some(Inline::Text(t)) if t.trim().is_empty() => {
                v.remove(0);
            }
            Some(Inline::Text(t)) if t.starts_with(char::is_whitespace) => {
                let s = t.trim_start().to_string();
                v[0] = Inline::Text(s);
                break;
            }
            _ => break,
        }
    }
    loop {
        match v.last() {
            Some(Inline::LineBreak) => {
                v.pop();
            }
            Some(Inline::Text(t)) if t.trim().is_empty() => {
                v.pop();
            }
            Some(Inline::Text(t)) if t.ends_with(char::is_whitespace) => {
                let s = t.trim_end().to_string();
                let n = v.len() - 1;
                v[n] = Inline::Text(s);
                break;
            }
            _ => break,
        }
    }
    v
}

/// HTML 공백 규칙: 연속 공백/개행을 단일 공백으로 접되 경계 공백은 보존.
fn push_inline_text(out: &mut Vec<Piece>, t: &str) {
    if t.is_empty() {
        return;
    }
    let leading = t.starts_with(char::is_whitespace);
    let trailing = t.ends_with(char::is_whitespace);
    let core = t.split_whitespace().collect::<Vec<_>>().join(" ");
    if core.is_empty() {
        if !out.is_empty() {
            out.push(Piece::Inline(Inline::Text(" ".to_string())));
        }
        return;
    }
    let mut s = String::new();
    if leading && !out.is_empty() {
        s.push(' ');
    }
    s.push_str(&core);
    if trailing {
        s.push(' ');
    }
    out.push(Piece::Inline(Inline::Text(s)));
}

fn collapse(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn select_first<'a>(doc: &'a Html, selector: &str) -> Option<ElementRef<'a>> {
    let sel = scraper::Selector::parse(selector).ok()?;
    doc.select(&sel).next()
}

fn select_text(doc: &Html, selector: &str) -> Option<String> {
    let el = select_first(doc, selector)?;
    let txt = collapse(&el.text().collect::<String>());
    if txt.is_empty() {
        None
    } else {
        Some(txt)
    }
}

fn is_inline(name: &str) -> bool {
    matches!(
        name,
        "b" | "strong"
            | "i"
            | "em"
            | "del"
            | "s"
            | "strike"
            | "code"
            | "a"
            | "br"
            | "img"
            | "span"
            | "u"
            | "mark"
            | "sub"
            | "sup"
            | "small"
            | "font"
            | "abbr"
            | "cite"
            | "q"
            | "time"
            | "label"
            | "kbd"
            | "var"
            | "samp"
            | "ins"
            | "bdi"
            | "bdo"
            | "data"
    )
}
