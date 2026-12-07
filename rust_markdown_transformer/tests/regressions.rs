//! 0.2.0 회귀 시험 — 0.1.x 검토에서 재현한 결함과 새 기능을 고정한다.
//! 픽스처는 모두 테스트 안에서 합성한다 (외부 파일 없음, 결정적).

use std::io::{Cursor, Write};

use rust_markdown_transformer::{
    Block, ChunkError, Document, DocumentMetadata, ImageMode, Inline, Limits, MarkdownRenderer, ParseError,
    ParseOptions, ParserRegistry, SemanticChunker, SourceFormat, Table, TokenCounter,
};

// ── 도우미 ──────────────────────────────────────────────────

fn zip_of(entries: &[(&str, &str)]) -> Vec<u8> {
    let mut buf = Vec::new();
    {
        let mut z = zip::ZipWriter::new(Cursor::new(&mut buf));
        let o = zip::write::SimpleFileOptions::default().compression_method(zip::CompressionMethod::Deflated);
        for (n, c) in entries {
            z.start_file(*n, o).unwrap();
            z.write_all(c.as_bytes()).unwrap();
        }
        z.finish().unwrap();
    }
    buf
}

fn parse(bytes: Vec<u8>, name: &str, ext: Option<&str>) -> Document {
    ParserRegistry::with_defaults().parse_bytes(bytes, name, ext).expect("parse ok")
}

fn body(doc: &Document) -> String {
    MarkdownRenderer::render_blocks(&doc.blocks)
}

fn md_doc(src: &str) -> Document {
    parse(src.as_bytes().to_vec(), "x.md", Some("md"))
}

fn doc_of(blocks: Vec<Block>) -> Document {
    let mut d = Document::new(DocumentMetadata::new(SourceFormat::Markdown, "x.md"));
    d.blocks = blocks;
    d
}

fn para(s: &str) -> Block {
    Block::Paragraph(vec![Inline::text(s)])
}

/// 바이트 수를 토큰으로 세는 계수기 (서브워드처럼 더할 수 없는 값을 흉내 낸다).
struct Bytes;
impl TokenCounter for Bytes {
    fn count(&self, t: &str) -> usize {
        t.len()
    }
}

// ── 청커 ────────────────────────────────────────────────────

#[test]
fn chunk_single_block_over_limit_is_split() {
    let doc = doc_of(vec![para(&"word ".repeat(100))]);
    let c = SemanticChunker { max_tokens: 8, overlap_tokens: 0, ..Default::default() };
    let chunks = c.chunk(&doc).unwrap();
    assert!(chunks.len() > 1);
    assert!(chunks.iter().all(|x| x.token_count <= 8), "{:?}", chunks.iter().map(|x| x.token_count).collect::<Vec<_>>());
    let words: usize = chunks.iter().map(|x| x.content.split_whitespace().count()).sum();
    assert_eq!(words, 100, "no word lost or duplicated without overlap");
}

#[test]
fn chunk_overlap_never_exceeds_limit() {
    let doc = doc_of(vec![para("one two three four five"), para("six seven eight nine ten"), para("a b c d e")]);
    let c = SemanticChunker { max_tokens: 8, overlap_tokens: 4, ..Default::default() };
    let chunks = c.chunk(&doc).unwrap();
    for x in &chunks {
        assert!(x.token_count <= 8, "{} > 8: {:?}", x.token_count, x.content);
    }
}

#[test]
fn chunk_token_count_matches_final_text() {
    let doc = doc_of(vec![para("a"), para("b")]);
    let c = SemanticChunker { max_tokens: 64, overlap_tokens: 0, ..Default::default() };
    let chunks = c.chunk_with(&doc, &Bytes).unwrap();
    for x in &chunks {
        assert_eq!(x.token_count, x.content.len());
    }
}

#[test]
fn chunk_heading_path_is_common_ancestor() {
    let doc = doc_of(vec![
        Block::Heading { level: 1, text: "Parent".into() },
        para("parent body"),
        Block::Heading { level: 3, text: "Child".into() },
        para("child body"),
    ]);
    let chunks = SemanticChunker::default().chunk(&doc).unwrap();
    let c = chunks.iter().find(|c| c.content.contains("parent body")).unwrap();
    assert_eq!(c.heading_path, vec!["Parent".to_string()]);
}

#[test]
fn chunk_config_is_validated() {
    let d = doc_of(vec![para("x")]);
    let bad = |c: SemanticChunker| matches!(c.chunk(&d), Err(ChunkError::InvalidConfig(_)));
    assert!(bad(SemanticChunker { max_tokens: 0, overlap_tokens: 0, ..Default::default() }));
    assert!(bad(SemanticChunker { max_tokens: 8, overlap_tokens: 8, ..Default::default() }));
    assert!(bad(SemanticChunker { heading_levels: vec![0], ..Default::default() }));
    assert!(bad(SemanticChunker { heading_levels: vec![7], ..Default::default() }));
}

#[test]
fn chunk_table_repeats_header_and_code_keeps_fence() {
    let rows: Vec<Vec<String>> = (0..40).map(|i| vec![format!("row{i}"), format!("value {i}")]).collect();
    let doc = doc_of(vec![
        Block::Table(Table::new(vec!["name".into(), "val".into()], rows)),
        Block::CodeBlock { lang: Some("rust".into()), code: (0..60).map(|i| format!("let x{i} = {i};")).collect::<Vec<_>>().join("\n") },
    ]);
    let c = SemanticChunker { max_tokens: 60, overlap_tokens: 0, ..Default::default() };
    let chunks = c.chunk(&doc).unwrap();
    let tables: Vec<_> = chunks.iter().filter(|c| c.content.contains("row")).collect();
    assert!(tables.len() > 1);
    for t in &tables {
        assert!(t.content.starts_with("| name | val |"), "{}", t.content);
    }
    let code: Vec<_> = chunks.iter().filter(|c| c.content.contains("let x")).collect();
    assert!(code.len() > 1);
    for c in &code {
        assert!(c.content.starts_with("```rust\n") && c.content.ends_with("\n```"), "{}", c.content);
    }
    assert!(chunks.iter().all(|c| c.token_count <= 60));
}

#[test]
fn chunk_cjk_without_spaces_and_graphemes() {
    let text = "这是一个没有空格的很长的中文句子。".repeat(20) + &"👨‍👩‍👧e\u{301}".repeat(30);
    let doc = doc_of(vec![para(&text)]);
    let c = SemanticChunker { max_tokens: 10, overlap_tokens: 0, ..Default::default() };
    let chunks = c.chunk(&doc).unwrap();
    assert!(chunks.iter().all(|c| c.token_count <= 10));
    let joined: String = chunks.iter().map(|c| c.content.as_str()).collect();
    assert!(joined.contains("👨‍👩‍👧"), "family emoji (ZWJ sequence) kept intact");
    assert!(joined.contains("e\u{301}"), "combining mark kept with its base");
}

#[test]
fn chunk_heading_context_counts_toward_limit() {
    let doc = doc_of(vec![
        Block::Heading { level: 1, text: "Chapter One".into() },
        Block::Heading { level: 2, text: "Section".into() },
        para(&"alpha beta ".repeat(50)),
    ]);
    let c = SemanticChunker { max_tokens: 40, overlap_tokens: 0, heading_context: true, ..Default::default() };
    let chunks = c.chunk(&doc).unwrap();
    for x in &chunks {
        let e = x.embedding_text.as_ref().expect("context on");
        assert!(e.starts_with("Chapter One"), "{e}");
        assert!(x.content.contains("alpha"), "no heading-only chunk: {}", x.content);
        assert_eq!(x.token_count, rust_markdown_transformer::HeuristicTokenCounter.count(e));
        assert!(x.token_count <= 40);
    }
}

#[test]
fn chunk_too_small_budget_is_an_error_not_truncation() {
    let doc = doc_of(vec![para("가나다")]);
    let c = SemanticChunker { max_tokens: 2, overlap_tokens: 0, ..Default::default() };
    // 바이트 계수기로는 한글 한 글자(3바이트)도 2 를 넘는다.
    assert!(matches!(c.chunk_with(&doc, &Bytes), Err(ChunkError::Indivisible { .. })));
}

/// 결정적 의사난수 (외부 의존 없음).
struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        self.0 >> 33
    }
    fn pick<'a>(&mut self, v: &'a [&'a str]) -> &'a str {
        v[(self.next() as usize) % v.len()]
    }
}

#[test]
fn chunk_invariants_on_random_documents() {
    let words = ["alpha", "베타", "gamma*", "[x]", "_u_", "数据", "e\u{301}", "😀", "1.", "#", "`c`", "a|b", "longwordwithoutanyspacesatall"];
    let mut rng = Lcg(42);
    for case in 0..300 {
        let mut blocks = Vec::new();
        let nb = 1 + rng.next() % 12;
        for _ in 0..nb {
            let n = 1 + rng.next() % 40;
            let text: Vec<&str> = (0..n).map(|_| rng.pick(&words)).collect();
            let text = text.join(" ");
            blocks.push(match rng.next() % 6 {
                0 => Block::Heading { level: (1 + rng.next() % 3) as u8, text: text.chars().take(30).collect() },
                1 => Block::Table(Table::new(vec!["h1".into(), "h2".into()], vec![vec![text.clone(), "v".into()]; 3])),
                2 => Block::CodeBlock { lang: None, code: text.replace(' ', "\n") },
                3 => Block::List { ordered: true, items: text.split(' ').take(8).map(|w| rust_markdown_transformer::ListItem::new(vec![Inline::text(w)])).collect() },
                4 => Block::Paragraph(vec![Inline::Bold(Box::new(Inline::text(&text))), Inline::text(" tail")]),
                _ => para(&text),
            });
        }
        let doc = doc_of(blocks);
        let max = 6 + (rng.next() % 60) as usize;
        let overlap = (rng.next() as usize) % (max / 2 + 1);
        let c = SemanticChunker { max_tokens: max, overlap_tokens: overlap, heading_context: case % 3 == 0, ..Default::default() };
        let chunks = c.chunk(&doc).unwrap_or_else(|e| panic!("case {case}: {e}"));
        for x in &chunks {
            let t = x.embedding_text.as_deref().unwrap_or(&x.content);
            assert_eq!(x.token_count, rust_markdown_transformer::HeuristicTokenCounter.count(t), "case {case}");
            assert!(x.token_count <= max, "case {case}: {} > {max}\n{}", x.token_count, x.content);
        }
        // 겹침 없이 자르면 원래 평문 낱말이 모두 순서대로 남는다(내용 누락 없음).
        if overlap == 0 {
            let src: Vec<String> = doc.blocks.iter().flat_map(block_words).collect();
            // 긴 낱말은 글자 단위로 나뉠 수 있으니 공백과 이스케이프를 지우고 비교한다.
            let got: String = chunks
                .iter()
                .flat_map(|c| c.content.chars())
                .filter(|c| !c.is_whitespace() && *c != '\\')
                .collect();
            for w in src.iter().filter(|w| w.chars().all(|c| c.is_alphanumeric())) {
                assert!(got.contains(w.as_str()), "case {case}: lost word {w}");
            }
        }
    }
}

fn block_words(b: &Block) -> Vec<String> {
    let s = match b {
        Block::Paragraph(i) => rust_markdown_transformer::ir::plain_text(i),
        Block::Heading { text, .. } => text.clone(),
        _ => String::new(),
    };
    s.split_whitespace().map(str::to_string).collect()
}

// ── 렌더러 의미 보존 ────────────────────────────────────────

fn roundtrip_paragraph(text: &str) -> String {
    let md = MarkdownRenderer::render_blocks(&[para(text)]);
    let doc = md_doc(&md);
    match &doc.blocks[..] {
        [Block::Paragraph(inl)] => {
            assert!(inl.iter().all(|i| matches!(i, Inline::Text(_))), "{text:?} → {md:?} → {inl:?}");
            rust_markdown_transformer::ir::plain_text(inl)
        }
        other => panic!("{text:?} → {md:?} → {other:?}"),
    }
}

#[test]
fn plain_text_survives_markdown_roundtrip() {
    for t in [
        "*literal*",
        "__under__ and _x_",
        "# not a heading",
        "1. not a list",
        "2026. 12. 06.",
        "- dash start",
        "+ plus",
        "> not a quote",
        "[link](url) and ![img](x)",
        "back\\slash",
        "`tick`",
        "price $5 and $6",
        "range 1~3 and ~~x~~",
        "a | b",
        "<b>tag</b> &amp; &#123;",
        "R&D",
        "=== setext",
    ] {
        assert_eq!(roundtrip_paragraph(t), t, "input {t:?}");
    }
}

#[test]
fn code_fence_longer_than_content() {
    let b = Block::CodeBlock { lang: None, code: "before\n````\nafter".into() };
    let md = MarkdownRenderer::render_blocks(&[b]);
    let doc = md_doc(&md);
    assert_eq!(doc.blocks, vec![Block::CodeBlock { lang: None, code: "before\n````\nafter".into() }], "{md}");
}

#[test]
fn ordered_list_nesting_survives_roundtrip() {
    let src = "1. one\n2. two\n   - child a\n   - child b\n3. three\n";
    let doc = md_doc(src);
    let again = md_doc(&body(&doc));
    assert_eq!(doc.blocks, again.blocks);
    let Block::List { ordered: true, items } = &doc.blocks[0] else { panic!() };
    assert_eq!(items.len(), 3);
    assert_eq!(items[1].sublist.as_ref().unwrap().items.len(), 2);
}

#[test]
fn frontmatter_quotes_strings() {
    let mut d = Document::new(DocumentMetadata::new(SourceFormat::Markdown, "a: b.md"));
    d.metadata.title = Some("Title: with \"quotes\"\nand newline".into());
    let md = MarkdownRenderer::render(&d);
    assert!(md.contains("title: \"Title: with \\\"quotes\\\"\\nand newline\""), "{md}");
    assert!(md.contains("original_filename: \"a: b.md\""));
}

#[test]
fn merged_table_renders_as_html() {
    let mut b = rust_markdown_transformer::TableBuilder::new();
    b.place(0, 0, "Group".into(), 1, 2);
    b.place(0, 2, "Z".into(), 1, 1);
    b.place(1, 0, "r".into(), 2, 1);
    b.place(1, 1, "1".into(), 1, 1);
    b.place(1, 2, "2".into(), 1, 1);
    b.place(2, 1, "3".into(), 1, 1);
    b.place(2, 2, "4".into(), 1, 1);
    let t = b.build().unwrap();
    let md = MarkdownRenderer::render_blocks(&[Block::Table(t)]);
    assert!(md.contains("<th colspan=\"2\">Group</th><th>Z</th>"), "{md}");
    assert!(md.contains("<td rowspan=\"2\">r</td><td>1</td><td>2</td>"), "{md}");
    assert!(md.contains("<tr><td>3</td><td>4</td></tr>"), "{md}");
}

// ── HTML ────────────────────────────────────────────────────

fn html(s: &str) -> Document {
    parse(s.as_bytes().to_vec(), "x.html", Some("html"))
}

#[test]
fn html_inline_image_keeps_order() {
    let d = html("<html><body><p>before<img src='figure.png' alt='figure'>after</p></body></html>");
    assert_eq!(d.blocks.len(), 3, "{:?}", d.blocks);
    assert!(matches!(&d.blocks[1], Block::Image { alt, .. } if alt == "figure"));
    assert_eq!(body(&d).trim_end(), "before\n\n![figure](figure.png)\n\nafter");
}

#[test]
fn html_hidden_and_zero_width_removed_with_diagnostics() {
    let src = "<p>visible<span hidden>HIDDEN_TEXT</span><span style='display: none'>CSS_HIDDEN</span>\u{200B}!</p>";
    let d = html(src);
    let md = body(&d);
    assert_eq!(md.trim(), "visible!");
    assert!(d.diagnostics.iter().any(|x| x.code == "html.hidden_removed"));
    assert!(d.diagnostics.iter().any(|x| x.code == "html.zero_width_removed"));
    let keep = ParserRegistry::with_options(ParseOptions { include_hidden: true, ..Default::default() })
        .parse_bytes(src.as_bytes().to_vec(), "x.html", None)
        .unwrap();
    assert!(body(&keep).contains("HIDDEN_TEXT"));
}

#[test]
fn html_table_spans_and_nested_tables() {
    let d = html(
        "<table><tr><th colspan='2'>Group</th><th>Z</th></tr><tr><td rowspan='2'>r</td><td>1</td><td>2</td></tr>\
         <tr><td>3</td><td>4<table><tr><td>inner</td></tr></table></td></tr></table>",
    );
    let Block::Table(t) = &d.blocks[0] else { panic!("{:?}", d.blocks) };
    assert_eq!(t.headers, vec!["Group", "", "Z"]);
    assert_eq!(t.rows.len(), 2, "nested table rows are not merged into the outer table");
    assert_eq!(t.rows[1], vec!["", "3", "4 inner"]);
    assert_eq!(t.spans.len(), 2);
}

#[test]
fn html_declared_euc_kr_is_decoded() {
    let mut bytes = b"<html><head><meta charset=\"euc-kr\"></head><body><p>".to_vec();
    bytes.extend_from_slice(&[0xC7, 0xD1, 0xB1, 0xDB]); // "한글" in EUC-KR
    bytes.extend_from_slice(b"</p></body></html>");
    let d = parse(bytes, "k.html", None);
    assert_eq!(body(&d).trim(), "한글");
}

#[test]
fn html_deep_nesting_does_not_overflow_the_stack() {
    let n = 5_000;
    let src = format!("<html><body>{}deep text{}</body></html>", "<div>".repeat(n), "</div>".repeat(n));
    let d = html(&src);
    assert!(body(&d).contains("deep text"));
}

#[test]
fn html_header_inside_article_is_kept() {
    let d = html("<body><header>SITE MENU</header><article><header><h1>Title</h1></header><p>text</p></article></body>");
    let md = body(&d);
    assert!(md.contains("# Title") && !md.contains("SITE MENU"), "{md}");
}

// ── 레지스트리: 형식 판별과 상한 ────────────────────────────

const SLIDE: &str = "<p:sld xmlns:p='p' xmlns:a='a'><p:cSld><p:spTree><p:sp><p:txBody><a:p><a:r><a:t>hello slide</a:t></a:r></a:p></p:txBody></p:sp></p:spTree></p:cSld></p:sld>";

#[test]
fn zip_container_is_sniffed_not_assumed_docx() {
    let bytes = zip_of(&[("ppt/slides/slide1.xml", SLIDE)]);
    let d = parse(bytes.clone(), "renamed.bin", None);
    assert_eq!(d.metadata.source_format, SourceFormat::Pptx);
    assert!(body(&d).contains("hello slide"));
    // 확장자가 docx 라도 내용이 pptx 면 pptx 로 읽고 진단을 남긴다.
    let d2 = parse(bytes, "wrong.docx", None);
    assert_eq!(d2.metadata.source_format, SourceFormat::Pptx);
    assert!(d2.diagnostics.iter().any(|x| x.code == "input.extension_mismatch"));
}

#[test]
fn generic_zip_is_not_a_document() {
    let bytes = zip_of(&[("readme.txt", "just a zip")]);
    let r = ParserRegistry::with_defaults().parse_bytes(bytes, "archive.zip", None);
    assert!(r.is_err());
}

#[test]
fn limits_reject_large_input_and_zip_bombs() {
    let small = |l: Limits| ParserRegistry::with_options(ParseOptions { limits: l, ..Default::default() });
    let big = vec![b'a'; 2048];
    let r = small(Limits { max_input_bytes: 1024, ..Default::default() }).parse_bytes(big, "a.md", None);
    assert!(matches!(r, Err(rust_markdown_transformer::ConvertError::Parse(ParseError::Limit { .. }))), "{r:?}");

    // 1 MiB 로 풀리는 document.xml (압축하면 수 KB) — 엔트리 상한 64 KiB 에서 거부.
    let huge = format!("<w:document xmlns:w='w'><w:body><w:p><w:r><w:t>{}</w:t></w:r></w:p></w:body></w:document>", "x".repeat(1 << 20));
    let bomb = zip_of(&[("word/document.xml", &huge)]);
    assert!(bomb.len() < 64 * 1024);
    let r = small(Limits { max_entry_bytes: 64 * 1024, ..Default::default() }).parse_bytes(bomb, "b.docx", None);
    assert!(matches!(r, Err(rust_markdown_transformer::ConvertError::Parse(ParseError::Limit { .. }))), "{r:?}");
}

// ── DOCX ────────────────────────────────────────────────────

fn docx(body_xml: &str, extra: &[(&str, &str)]) -> Document {
    let doc = format!(
        "<?xml version='1.0'?><w:document xmlns:w='w' xmlns:r='r' xmlns:m='m' xmlns:mc='mc' xmlns:wp='wp' xmlns:a='a'><w:body>{body_xml}</w:body></w:document>"
    );
    let mut entries = vec![("word/document.xml", doc.as_str())];
    entries.extend_from_slice(extra);
    parse(zip_of(&entries), "t.docx", None)
}

fn t(s: &str) -> String {
    format!("<w:r><w:t xml:space='preserve'>{s}</w:t></w:r>")
}

#[test]
fn docx_merged_cells() {
    let d = docx(
        &format!(
            "<w:tbl><w:tr><w:tc><w:p>{}</w:p></w:tc><w:tc><w:p>{}</w:p></w:tc><w:tc><w:p>{}</w:p></w:tc></w:tr>\
             <w:tr><w:tc><w:tcPr><w:gridSpan w:val='2'/><w:vMerge w:val='restart'/></w:tcPr><w:p>{}</w:p></w:tc><w:tc><w:p>{}</w:p></w:tc></w:tr>\
             <w:tr><w:tc><w:tcPr><w:gridSpan w:val='2'/><w:vMerge/></w:tcPr><w:p/></w:tc><w:tc><w:p>{}</w:p></w:tc></w:tr></w:tbl>",
            t("A"), t("B"), t("C"), t("AB"), t("c2"), t("c3")
        ),
        &[],
    );
    let Block::Table(tb) = &d.blocks[0] else { panic!("{:?}", d.blocks) };
    assert_eq!(tb.rows[0], vec!["AB", "", "c2"]);
    assert_eq!(tb.rows[1], vec!["", "", "c3"]);
    assert_eq!(tb.spans, vec![rust_markdown_transformer::CellSpan { row: 1, col: 0, rows: 2, cols: 2 }]);
}

#[test]
fn docx_textbox_once_and_outer_text_kept() {
    let d = docx(
        &format!(
            "<w:p>{}<w:r><mc:AlternateContent><mc:Choice><w:drawing><w:txbxContent><w:p>{}</w:p></w:txbxContent></w:drawing></mc:Choice>\
             <mc:Fallback><w:pict><w:txbxContent><w:p>{}</w:p></w:txbxContent></w:pict></mc:Fallback></mc:AlternateContent></w:r>{}</w:p>",
            t("outer-start "), t("BOXTEXT"), t("BOXTEXT"), t("outer-end")
        ),
        &[],
    );
    let md = body(&d);
    assert_eq!(md.matches("BOXTEXT").count(), 1, "{md}");
    assert!(md.contains("outer-start") && md.contains("outer-end"), "{md}");
    assert!(md.find("outer-start").unwrap() < md.find("BOXTEXT").unwrap());
}

#[test]
fn docx_links_lists_headings_notes_math_and_deletions() {
    let rels = "<Relationships><Relationship Id='rId9' Type='x/hyperlink' Target='https://example.com/a' TargetMode='External'/></Relationships>";
    let numbering = "<w:numbering xmlns:w='w'><w:abstractNum w:abstractNumId='0'><w:lvl w:ilvl='0'><w:numFmt w:val='decimal'/></w:lvl><w:lvl w:ilvl='1'><w:numFmt w:val='bullet'/></w:lvl></w:abstractNum><w:num w:numId='1'><w:abstractNumId w:val='0'/></w:num></w:numbering>";
    let notes = "<w:footnotes xmlns:w='w'><w:footnote w:type='separator' w:id='-1'><w:p><w:r><w:t>sep</w:t></w:r></w:p></w:footnote><w:footnote w:id='1'><w:p><w:r><w:t>note text</w:t></w:r></w:p></w:footnote></w:footnotes>";
    let d = docx(
        &format!(
            "<w:p><w:pPr><w:outlineLvl w:val='0'/></w:pPr>{}</w:p>\
             <w:p>{}<w:hyperlink r:id='rId9'>{}</w:hyperlink>{}</w:p>\
             <w:p>{}<w:r><w:fldChar w:fldCharType='begin'/></w:r><w:r><w:instrText> HYPERLINK \"https://f.example\" </w:instrText></w:r><w:r><w:fldChar w:fldCharType='separate'/></w:r>{}<w:r><w:fldChar w:fldCharType='end'/></w:r></w:p>\
             <w:p><w:pPr><w:numPr><w:ilvl w:val='0'/><w:numId w:val='1'/></w:numPr></w:pPr>{}</w:p>\
             <w:p><w:pPr><w:numPr><w:ilvl w:val='1'/><w:numId w:val='1'/></w:numPr></w:pPr>{}</w:p>\
             <w:p>{}<w:r><w:footnoteReference w:id='1'/></w:r></w:p>\
             <w:p>{}<m:oMath><m:f><m:num><m:r><m:t>a</m:t></m:r></m:num><m:den><m:r><m:t>b</m:t></m:r></m:den></m:f></m:oMath></w:p>\
             <w:p>{}<w:del><w:r><w:delText>GONE</w:delText></w:r></w:del>{}</w:p>",
            t("Outline heading"),
            t("see "), t("site"), t(" now"),
            t("field "), t("flink"),
            t("first numbered"), t("nested bullet"),
            t("cited"),
            t("eq: "),
            t("kept "), t("text"),
        ),
        &[("word/_rels/document.xml.rels", rels), ("word/numbering.xml", numbering), ("word/footnotes.xml", notes)],
    );
    let md = body(&d);
    assert!(md.contains("# Outline heading"), "{md}");
    assert!(md.contains("[site](https://example.com/a)"), "{md}");
    assert!(md.contains("[flink](https://f.example)"), "{md}");
    assert!(md.contains("1. first numbered\n   - nested bullet"), "{md}");
    assert!(md.contains("cited[^1]") && md.contains("[^1]: note text"), "{md}");
    assert!(!md.contains("sep"), "separator footnote is not content");
    assert!(md.contains("$\\frac{a}{b}$"), "{md}");
    assert!(md.contains("kept text") && !md.contains("GONE"), "{md}");
}

// ── HWPX ────────────────────────────────────────────────────

fn hwpx(section: &str, header: &str) -> Document {
    let sec = format!("<hs:sec xmlns:hs='s' xmlns:hp='p' xmlns:hc='c'>{section}</hs:sec>");
    let head = format!("<hh:head xmlns:hh='h'>{header}</hh:head>");
    parse(
        zip_of(&[("mimetype", "application/hwp+zip"), ("Contents/header.xml", &head), ("Contents/section0.xml", &sec)]),
        "t.hwpx",
        None,
    )
}

fn ht(s: &str) -> String {
    format!("<hp:run><hp:t>{s}</hp:t></hp:run>")
}

#[test]
fn hwpx_text_around_table_and_footnote_is_kept() {
    let d = hwpx(
        &format!(
            "<hp:p styleIDRef='1'>{}</hp:p>\
             <hp:p styleIDRef='0'>{}<hp:run><hp:tbl><hp:tr><hp:tc><hp:subList><hp:p>{}</hp:p></hp:subList><hp:cellAddr colAddr='0' rowAddr='0'/><hp:cellSpan colSpan='2' rowSpan='1'/></hp:tc></hp:tr>\
             <hp:tr><hp:tc><hp:subList><hp:p>{}</hp:p></hp:subList><hp:cellAddr colAddr='0' rowAddr='1'/></hp:tc><hp:tc><hp:subList><hp:p>{}</hp:p></hp:subList><hp:cellAddr colAddr='1' rowAddr='1'/></hp:tc></hp:tr></hp:tbl></hp:run>{}</hp:p>\
             <hp:p styleIDRef='0'>{}<hp:run><hp:ctrl><hp:footNote><hp:subList><hp:p styleIDRef='1'>{}</hp:p></hp:subList></hp:footNote></hp:ctrl></hp:run>{}</hp:p>\
             <hp:p styleIDRef='0'><hp:run><hp:t/></hp:run><hp:run><hp:equation><hp:script>x over y</hp:script></hp:equation></hp:run>{}</hp:p>\
             <hp:p><hp:run><hp:ctrl><hp:header><hp:subList><hp:p>{}</hp:p></hp:subList></hp:header></hp:ctrl></hp:run></hp:p>",
            ht("제1장 총칙"),
            ht("표 앞 문장."), ht("병합머리"), ht("가"), ht("나"), ht("표 뒤 문장."),
            ht("각주 앞 본문"), ht("각주 내용"), ht(" 각주 뒤 본문"),
            ht("수식 뒤"),
            ht("쪽 머리말"),
        ),
        "<hh:style id='1' engName='Outline 1' name='개요 1'/>",
    );
    let md = body(&d);
    let pos = |s: &str| md.find(s).unwrap_or_else(|| panic!("missing {s:?} in\n{md}"));
    assert!(pos("# 제1장 총칙") < pos("표 앞 문장.") && pos("표 앞 문장.") < pos("병합머리") && pos("병합머리") < pos("표 뒤 문장."));
    assert!(md.contains("각주 앞 본문[^1] 각주 뒤 본문"), "{md}");
    assert!(md.contains("[^1]: 각주 내용"), "{md}");
    assert_eq!(md.matches("각주 내용").count(), 1);
    assert!(md.contains("$\\frac{x}{y}$수식 뒤"), "{md}");
    assert!(!md.contains("쪽 머리말"));
    let Block::Table(t) = d.blocks.iter().find(|b| matches!(b, Block::Table(_))).unwrap() else { panic!() };
    assert_eq!(t.spans.len(), 1);
}

#[test]
fn hwpx_char_and_para_properties() {
    let header = "<hh:charPr id='5'><hh:bold/></hh:charPr><hh:paraPr id='7'><hh:heading type='NUMBER' idRef='1' level='0'/></hh:paraPr><hh:paraPr id='8'><hh:heading type='NUMBER' idRef='1' level='1'/></hh:paraPr>";
    let d = hwpx(
        "<hp:p><hp:run charPrIDRef='5'><hp:t>굵게</hp:t></hp:run><hp:run><hp:t> 보통</hp:t></hp:run></hp:p>\
         <hp:p paraPrIDRef='7'><hp:run><hp:t>첫째</hp:t></hp:run></hp:p><hp:p paraPrIDRef='8'><hp:run><hp:t>하위</hp:t></hp:run></hp:p>",
        header,
    );
    let md = body(&d);
    assert!(md.contains("**굵게** 보통"), "{md}");
    assert!(md.contains("1. 첫째\n   1. 하위"), "{md}");
}

// ── PPTX ────────────────────────────────────────────────────

#[test]
fn pptx_follows_presentation_order_merges_and_links() {
    let s = |txt: &str| format!("<p:sld xmlns:p='p' xmlns:a='a' xmlns:r='r'><p:cSld><p:spTree><p:sp><p:txBody><a:p><a:r><a:t>{txt}</a:t></a:r></a:p></p:txBody></p:sp></p:spTree></p:cSld></p:sld>");
    let pres = "<p:presentation xmlns:p='p' xmlns:r='r'><p:sldIdLst><p:sldId id='256' r:id='rA'/><p:sldId id='257' r:id='rB'/></p:sldIdLst></p:presentation>";
    let prels = "<Relationships><Relationship Id='rA' Target='slides/slide2.xml'/><Relationship Id='rB' Target='slides/slide1.xml'/></Relationships>";
    let table_slide = "<p:sld xmlns:p='p' xmlns:a='a' xmlns:r='r'><p:cSld><p:spTree><p:graphicFrame><a:graphic><a:graphicData><a:tbl>\
        <a:tr><a:tc gridSpan='2'><a:txBody><a:p><a:r><a:t>Wide</a:t></a:r></a:p></a:txBody></a:tc><a:tc hMerge='1'/></a:tr>\
        <a:tr><a:tc><a:txBody><a:p><a:r><a:t>x</a:t></a:r></a:p></a:txBody></a:tc><a:tc><a:txBody><a:p><a:r><a:rPr><a:hlinkClick r:id='rL'/></a:rPr><a:t>y</a:t></a:r></a:p></a:txBody></a:tc></a:tr>\
        </a:tbl></a:graphicData></a:graphic></p:graphicFrame><p:sp><p:txBody><a:p><a:r><a:rPr><a:hlinkClick r:id='rL'/></a:rPr><a:t>linked</a:t></a:r></a:p></p:txBody></p:sp></p:spTree></p:cSld></p:sld>";
    let srels = "<Relationships><Relationship Id='rL' Target='https://ex.org' TargetMode='External'/></Relationships>";
    let s1 = s("FIRST_FILE");
    let d = parse(
        zip_of(&[
            ("ppt/presentation.xml", pres),
            ("ppt/_rels/presentation.xml.rels", prels),
            ("ppt/slides/slide1.xml", &s1),
            ("ppt/slides/slide2.xml", table_slide),
            ("ppt/slides/_rels/slide2.xml.rels", srels),
        ]),
        "deck.pptx",
        None,
    );
    let md = body(&d);
    assert!(md.find("Wide").unwrap() < md.find("FIRST_FILE").unwrap(), "presentation order: {md}");
    assert!(md.contains("<th colspan=\"2\">Wide</th>"), "{md}");
    assert!(md.contains("[linked](https://ex.org)"), "{md}");
}

// ── 스프레드시트 ────────────────────────────────────────────

#[test]
fn xlsx_dates_numbers_merges_hidden() {
    let wb = "<workbook xmlns='http://schemas.openxmlformats.org/spreadsheetml/2006/main' xmlns:r='http://schemas.openxmlformats.org/officeDocument/2006/relationships'><sheets>\
        <sheet name='S' sheetId='1' r:id='rId1'/><sheet name='Secret' sheetId='2' state='hidden' r:id='rId2'/></sheets></workbook>";
    let rels = "<Relationships xmlns='http://schemas.openxmlformats.org/package/2006/relationships'>\
        <Relationship Id='rId1' Type='http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet' Target='worksheets/sheet1.xml'/>\
        <Relationship Id='rId2' Type='http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet' Target='worksheets/sheet2.xml'/>\
        <Relationship Id='rId3' Type='http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles' Target='styles.xml'/></Relationships>";
    let styles = "<styleSheet xmlns='http://schemas.openxmlformats.org/spreadsheetml/2006/main'><cellXfs count='2'><xf numFmtId='0'/><xf numFmtId='14' applyNumberFormat='1'/></cellXfs></styleSheet>";
    let sheet1 = "<worksheet xmlns='http://schemas.openxmlformats.org/spreadsheetml/2006/main'><sheetData>\
        <row r='1'><c r='A1' t='inlineStr'><is><t>date</t></is></c><c r='B1' t='inlineStr'><is><t>num</t></is></c><c r='C1' t='inlineStr'><is><t>merged</t></is></c></row>\
        <row r='2'><c r='A2' s='1'><v>46362</v></c><c r='B2'><v>0.30000000000000004</v></c><c r='C2' t='inlineStr'><is><t>m</t></is></c></row>\
        <row r='3'><c r='A3' s='1'><v>46363</v></c><c r='B3'><v>2</v></c></row></sheetData>\
        <mergeCells count='1'><mergeCell ref='C2:C3'/></mergeCells></worksheet>";
    let sheet2 = "<worksheet xmlns='http://schemas.openxmlformats.org/spreadsheetml/2006/main'><sheetData><row r='1'><c r='A1' t='inlineStr'><is><t>SECRET</t></is></c></row></sheetData></worksheet>";
    let ct = "<Types xmlns='http://schemas.openxmlformats.org/package/2006/content-types'><Default Extension='xml' ContentType='application/xml'/>\
        <Override PartName='/xl/workbook.xml' ContentType='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml'/></Types>";
    let d = parse(
        zip_of(&[
            ("[Content_Types].xml", ct),
            ("_rels/.rels", "<Relationships xmlns='http://schemas.openxmlformats.org/package/2006/relationships'><Relationship Id='r1' Type='http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument' Target='xl/workbook.xml'/></Relationships>"),
            ("xl/workbook.xml", wb),
            ("xl/_rels/workbook.xml.rels", rels),
            ("xl/styles.xml", styles),
            ("xl/worksheets/sheet1.xml", sheet1),
            ("xl/worksheets/sheet2.xml", sheet2),
        ]),
        "b.xlsx",
        None,
    );
    let md = body(&d);
    assert!(md.contains("2026-12-06"), "{md}");
    assert!(md.contains("<td>0.3</td>") || md.contains("| 0.3 |"), "{md}");
    assert!(md.contains("rowspan=\"2\""), "{md}");
    assert!(!md.contains("SECRET"));
    assert!(d.diagnostics.iter().any(|x| x.code == "xlsx.hidden_sheets_skipped"));
}

// ── Markdown 입력 ───────────────────────────────────────────

#[test]
fn markdown_footnotes_math_and_html() {
    let d = md_doc("---\ntitle: From Meta\n---\n\nText[^n] with $x^2$ and <span>inline html</span>.\n\n$$\ny=1\n$$\n\n[^n]: The note.\n");
    assert_eq!(d.metadata.title.as_deref(), Some("From Meta"));
    let md = body(&d);
    assert!(md.contains("Text[^n] with $x^2$ and inline html."), "{md}");
    assert!(md.contains("$$\ny=1\n$$"), "{md}");
    assert!(md.contains("[^n]: The note."), "{md}");
}

// ── PDF ─────────────────────────────────────────────────────

/// 쪽마다 (x, y, 크기, 글) 목록으로 PDF 를 만든다. `rot` 이면 90도 회전 글자.
type PdfText<'a> = (f64, f64, f64, &'a str, bool);

fn pdf(pages: &[Vec<PdfText>]) -> Vec<u8> {
    use lopdf::content::{Content, Operation};
    use lopdf::{dictionary, Object, Stream};
    let mut doc = lopdf::Document::with_version("1.5");
    let pages_id = doc.new_object_id();
    let font_id = doc.add_object(dictionary! { "Type" => "Font", "Subtype" => "Type1", "BaseFont" => "Helvetica" });
    let resources_id = doc.add_object(dictionary! { "Font" => dictionary! { "F1" => font_id } });
    let mut kids = Vec::new();
    for items in pages {
        let mut ops = Vec::new();
        for (x, y, size, text, rot) in items {
            ops.push(Operation::new("BT", vec![]));
            ops.push(Operation::new("Tf", vec!["F1".into(), (*size).into()]));
            let m: Vec<Object> = if *rot {
                vec![0.into(), 1.into(), (-1).into(), 0.into(), (*x).into(), (*y).into()]
            } else {
                vec![1.into(), 0.into(), 0.into(), 1.into(), (*x).into(), (*y).into()]
            };
            ops.push(Operation::new("Tm", m));
            ops.push(Operation::new("Tj", vec![Object::string_literal(*text)]));
            ops.push(Operation::new("ET", vec![]));
        }
        let content_id = doc.add_object(Stream::new(dictionary! {}, Content { operations: ops }.encode().unwrap()));
        let page_id = doc.add_object(dictionary! {
            "Type" => "Page", "Parent" => pages_id, "Contents" => content_id,
            "MediaBox" => vec![0.into(), 0.into(), 612.into(), 792.into()], "Resources" => resources_id,
        });
        kids.push(page_id.into());
    }
    let n = kids.len() as i64;
    doc.objects.insert(pages_id, Object::Dictionary(dictionary! { "Type" => "Pages", "Kids" => kids, "Count" => n }));
    let catalog_id = doc.add_object(dictionary! { "Type" => "Catalog", "Pages" => pages_id });
    doc.trailer.set("Root", catalog_id);
    let mut buf = Vec::new();
    doc.save_to(&mut buf).unwrap();
    buf
}

#[test]
fn pdf_two_column_prose_is_not_a_table_and_reads_left_then_right() {
    let left = ["Deep networks are hard to train", "We present a residual framework", "that eases training of networks", "which are much deeper than those", "used previously in the literature", "and we evaluate them on ImageNet"];
    let right = ["Recent evidence reveals that depth", "is of crucial importance and the", "leading results all exploit very", "deep models with many layers so", "an obvious question arises here", "is learning better as easy as that"];
    let mut items = Vec::new();
    for i in 0..6 {
        items.push((50.0, 720.0 - 12.0 * i as f64, 10.0, left[i], false));
        items.push((320.0, 720.0 - 12.0 * i as f64, 10.0, right[i], false));
    }
    let d = parse(pdf(&[items]), "two.pdf", None);
    assert!(!d.blocks.iter().any(|b| matches!(b, Block::Table(_))), "{:?}", d.blocks);
    let md = body(&d);
    assert!(md.find("and we evaluate them on ImageNet").unwrap() < md.find("Recent evidence").unwrap(), "{md}");
}

#[test]
fn pdf_big_glyph_between_lines_does_not_merge_them() {
    let items = vec![
        (72.0, 720.0, 10.0, "Deeper neural networks are more difficult to train", false),
        (72.0, 708.0, 10.0, "present a residual learning framework to ease", false),
        (500.0, 714.0, 20.0, "X", false),
    ];
    let md = body(&parse(pdf(&[items]), "g.pdf", None));
    assert!(md.contains("Deeper neural networks are more difficult to train"), "{md}");
    assert!(md.contains("present a residual learning framework"), "{md}");
}

#[test]
fn pdf_rotated_margin_text_is_kept_separately() {
    let items = vec![
        (72.0, 720.0, 10.0, "Body line one of the page", false),
        (30.0, 400.0, 20.0, "arXiv:1512.03385", true),
    ];
    let md = body(&parse(pdf(&[items]), "r.pdf", None));
    assert!(md.contains("Body line one of the page"));
    assert!(md.contains("arXiv:1512.03385"), "{md}");
}

#[test]
fn pdf_pages_furniture_and_chunk_page_numbers() {
    let page = |n: &'static str, text: &'static str| {
        vec![(72.0, 760.0, 9.0, "ACME Corp Internal Report", false), (72.0, 600.0, 10.0, text, false), (300.0, 30.0, 9.0, n, false)]
    };
    let pages = vec![page("1", "alpha first page body"), vec![], page("3", "gamma third page body")];
    let d = parse(pdf(&pages), "p.pdf", None);
    assert_eq!(d.metadata.page_count, Some(3));
    assert_eq!(d.blocks.iter().filter(|b| matches!(b, Block::PageBreak)).count(), 2, "PageBreak per page, empty page included");
    let md = body(&d);
    assert!(!md.contains("ACME Corp Internal Report"), "running header removed: {md}");
    assert!(d.diagnostics.iter().any(|x| x.code == "pdf.furniture_removed"));
    assert!(d.diagnostics.iter().any(|x| x.code == "pdf.no_text"), "empty page reported");
    let chunks = SemanticChunker { max_tokens: 8, overlap_tokens: 0, ..Default::default() }.chunk(&d).unwrap();
    let g = chunks.iter().find(|c| c.content.contains("gamma")).unwrap();
    assert_eq!((g.page_start, g.page_end), (Some(3), Some(3)));
}

#[test]
fn pdf_headings_use_numbering_for_depth() {
    let items = vec![
        (72.0, 740.0, 20.0, "A Paper Title", false),
        (72.0, 700.0, 12.0, "1 Introduction", false),
        (72.0, 686.0, 10.0, "Body text of the introduction section goes here.", false),
        (72.0, 660.0, 12.0, "1.1 Background", false),
        (72.0, 646.0, 10.0, "More body text that explains the background.", false),
    ];
    let md = body(&parse(pdf(&[items]), "h.pdf", None));
    assert!(md.contains("# A Paper Title"), "{md}");
    assert!(md.contains("## 1 Introduction"), "{md}");
    assert!(md.contains("### 1.1 Background"), "{md}");
}

#[test]
fn image_placeholder_mode() {
    let d = doc_of(vec![Block::Image {
        alt: "chart".into(),
        data: rust_markdown_transformer::ImageData::Base64 { mime: "image/png".into(), data: "AAAA".into() },
    }]);
    let o = rust_markdown_transformer::RenderOptions { images: ImageMode::Placeholder, frontmatter: false };
    assert_eq!(MarkdownRenderer::render_with(&d, &o).trim(), "![chart]()");
}
