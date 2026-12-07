# rust_markdown_transformer

> **A universal document-to-Markdown conversion library, written in Rust.**
>
> Converts DOCX, PPTX, XLSX (also XLS, XLSB, ODS), HWPX, PDF, HTML and Markdown into
> **vector-DB / RAG-friendly Markdown**, deterministically and fast, with structure-aware chunking.

This document is the **complete developer manual** for the library: design, public API, per-format behavior and limitations, chunking, CLI and Python usage, limits and security, how to add a format, the build and test workflow, and the changelog.

Key references:

1. CommonMark Spec 0.31.2 (escaping and fence rules used by the renderer) - <https://spec.commonmark.org/0.31.2/>
2. XY-Cut++: Advanced Layout Ordering via Hierarchical Mask Mechanism on a Novel Benchmark - <https://arxiv.org/abs/2504.10258>
3. Docling chunking concepts (hierarchical + token-aware hybrid chunking, table header repetition) - <https://docling-project.github.io/docling/concepts/chunking/>
4. LayoutReader: Pre-training of Text and Layout for Reading Order Detection - <https://arxiv.org/abs/2108.11591>

---

## Table of Contents

1. [Key Features](#1-key-features)
2. [Quick Start](#2-quick-start)
3. [Installation and Cargo Features](#3-installation-and-cargo-features)
4. [Architecture](#4-architecture)
5. [Common IR Reference](#5-common-ir-reference)
6. [Public API Reference](#6-public-api-reference)
7. [Per-Format Behavior](#7-per-format-behavior)
8. [Semantic Chunking](#8-semantic-chunking)
9. [CLI Tool (`rmt`)](#9-cli-tool-rmt)
10. [Python Bindings (PyO3)](#10-python-bindings-pyo3)
11. [Embedding into a Service Pipeline](#11-embedding-into-a-service-pipeline)
12. [Limits and Security](#12-limits-and-security)
13. [Adding a New Format Parser](#13-adding-a-new-format-parser)
14. [Build, Feature Combinations, and Testing](#14-build-feature-combinations-and-testing)
15. [Directory Layout](#15-directory-layout)
16. [Changelog](#16-changelog)
17. [License](#17-license)

---

## 1. Key Features

The most underrated part of a RAG / vector-DB pipeline is **document ingestion**. No matter how good the model is, poor input processing breaks retrieval and answers. This library is not a plain text extractor; it is a **structure-preserving conversion engine that maximizes indexing quality**.

| Principle | What it means |
|---|---|
| **Deterministic** | Same input always produces the same output. Easy to cache, test, and debug. No ML models are involved. |
| **Structure-preserving** | Heading hierarchy, tables (including merged cells), nested lists, code, links, emphasis, footnotes and math are reproduced as Markdown. |
| **Meaning-preserving output** | The renderer escapes text for its context, so re-parsing the Markdown gives back the same content (plain `*text*` stays plain). |
| **No silent loss** | Anything skipped or removed (hidden HTML, running headers, unsupported images, hidden sheets) is recorded in `Document.diagnostics`. |
| **Bounded** | Input size, decompressed size, XML depth, PDF pages and characters are capped; inputs over the limits are rejected explicitly. |
| **Plugin-extensible** | A new format needs only one trait, [`FormatParser`](#61-the-formatparser-trait). The core stays untouched. |
| **Zero-FFI, self-contained** | The default build is **pure Rust, zero FFI, zero subprocess**. No npm, JVM, or Python runtime required. |

### Why Markdown-first

- **Headings (`#`, `##`) are a universal marker for semantic boundaries.** LangChain's `MarkdownHeaderTextSplitter` and LlamaIndex's `MarkdownNodeParser` treat headings as first-class citizens.
- **It is a text format LLMs read well**, and it is token-efficient.
- **Easy to debug.** Open the `.md` file and see exactly what the embedding model saw.

Markdown is lossy (PDF coordinates and the visual meaning of images are lost), so the same [IR](#5-common-ir-reference) drives two tracks: **Markdown (primary output) plus IR JSON (safety net)**. Tables with merged cells are written as HTML `<table>` inside the Markdown, because pipe tables cannot express spans.

```text
source (any format) -> [Rust parser] -> IR -> two tracks
    track 1 -> Markdown (.md)      -> vector DB / RAG
    track 2 -> IR JSON (.ir.json)  -> multimodal RAG / precise citation / lossless reprocessing
```

---

## 2. Quick Start

### Rust library

```rust
use rust_markdown_transformer::{ParserRegistry, SemanticChunker};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let registry = ParserRegistry::with_defaults();

    // 1) Simple conversion: the parser is chosen by container content, extension and magic bytes
    let md = registry.convert_to_markdown("report.docx".as_ref())?;
    std::fs::write("report.md", md)?;

    // 2) Chunking for vector-DB ingestion (every chunk is guaranteed to fit max_tokens)
    let doc = registry.parse_to_ir("report.hwpx".as_ref())?;
    for d in &doc.diagnostics {
        eprintln!("[{}] {}", d.code, d.message);
    }
    let chunker = SemanticChunker { max_tokens: 512, overlap_tokens: 64, ..Default::default() };
    for c in chunker.chunk(&doc)? {
        println!("{}", serde_json::to_string(&c)?);
    }
    Ok(())
}
```

### CLI

```bash
cargo build --release --features cli
./target/release/rmt convert report.pdf -o report.md
```

### Python

```python
import rust_markdown_transformer as rmt
md = rmt.convert_to_markdown("report.hwpx", images="placeholder")
```

---

## 3. Installation and Cargo Features

`Cargo.toml`:

```toml
[dependencies]
rust_markdown_transformer = "0.2"
```

Minimum supported Rust version: **1.89** (driven by `zip` 9 and `calamine` 0.39).

### Feature list

| Feature | Enables | Notes |
|---|---|---|
| `docx` | DOCX parser | `zip`, `quick-xml` |
| `pptx` | PPTX parser | `zip`, `quick-xml` |
| `xlsx` | Spreadsheet parser: XLSX, XLSM, XLSB, XLS, ODS | `calamine` |
| `hwpx` | Hancom HWPX (OWPML) parser | `zip`, `quick-xml` |
| `pdf` | PDF parser | `pdf-extract` (glyphs), `lopdf` (structure, metadata, images) |
| `html` | HTML parser | `scraper`, `encoding_rs` |
| `markdown` | Markdown re-normalization | `pulldown-cmark` |
| **`cli`** | the `rmt` binary | `clap`, `rayon`. Opt-in, does not leak to library consumers. |
| **`python`** | PyO3 cdylib bindings | `pyo3` (abi3) |

```toml
# default = ["docx", "pptx", "xlsx", "hwpx", "pdf", "html", "markdown"]  # all formats, zero FFI

# Minimal example: DOCX + HTML + Markdown only
rust_markdown_transformer = { version = "0.2", default-features = false, features = ["docx", "html", "markdown"] }
```

Every single-format build compiles without warnings; CI checks each one.

---

## 4. Architecture

```text
concrete parser (feature) -> FormatParser (trait) -> IR (Document) -> two paths
    path 1 -> MarkdownRenderer -> Markdown string
    path 2 -> SemanticChunker  -> Vec<Chunk> -> vector-DB loader
```

The **common IR layer** decouples parsers from the renderer and the chunker, so adding a format does not touch the core.

**Dispatch** (`ParserRegistry`):

1. The input is read once, within `Limits::max_input_bytes`.
2. If it is a ZIP container, the registry looks at the entry names (central directory only) to decide what it really is: `word/document.xml` (DOCX), `ppt/presentation.xml` or `ppt/slides/` (PPTX), `xl/workbook.xml` (XLSX), `xl/workbook.bin` (XLSB), HWPX `mimetype` or `Contents/section*.xml`, ODS `mimetype`. **Content wins over the extension**; a mismatch is recorded as the `input.extension_mismatch` diagnostic. A generic ZIP is not treated as a document.
3. Otherwise: extension first, then magic bytes (`%PDF-`, `<!doctype html`).
4. Parser panics (for example inside a dependency) are caught and returned as `ParseError::Internal`.

---

## 5. Common IR Reference

The `ir` module. Every type implements `serde::{Serialize, Deserialize}`. Fields added in 0.2 use `serde(default)`, so 0.1 IR JSON still deserializes.

```rust
pub struct Document {
    pub metadata: DocumentMetadata,
    pub blocks: Vec<Block>,
    pub diagnostics: Vec<Diagnostic>,       // omitted from JSON when empty
}

pub struct Diagnostic {
    pub code: String,                      // machine-readable, e.g. "html.hidden_removed"
    pub message: String,                   // human-readable
    pub page: Option<usize>,               // 1-based page, for paginated formats
}

pub struct DocumentMetadata {
    pub title: Option<String>,
    pub author: Option<String>,
    pub created_at: Option<chrono::DateTime<chrono::Utc>>,
    pub source_format: SourceFormat,
    pub original_filename: String,
    pub page_count: Option<usize>,
    pub language: Option<String>,
}

/// Serialized in lowercase by serde (e.g. "docx").
pub enum SourceFormat { Docx, Pptx, Xlsx, Hwp, Hwpx, Pdf, Html, Markdown, Epub, Rtf, Odt, Unknown }
```

### Block level: `Block`

```rust
pub enum Block {
    Heading       { level: u8, text: String },        // h1 to h6
    Paragraph     (Vec<Inline>),
    Table         (Table),
    List          { ordered: bool, items: Vec<ListItem> },
    CodeBlock     { lang: Option<String>, code: String },
    Quote         (Vec<Inline>),
    HorizontalRule,
    Image         { alt: String, data: ImageData },
    Math          { latex: String, display: bool },   // display math (LaTeX)
    PageBreak,                                         // one per PDF page / PPTX slide boundary
    Footnote      { id: String, content: Vec<Inline> },
}
```

For PDF and PPTX there is exactly one `PageBreak` between consecutive pages, **including empty pages**, so "number of preceding `PageBreak`s + 1" is the page number.

### Inline level: `Inline`

```rust
pub enum Inline {
    Text   (String),
    Bold   (Box<Inline>),
    Italic (Box<Inline>),
    Strike (Box<Inline>),
    Code   (String),
    Link   { text: String, url: String },
    LineBreak,
    FootnoteRef(String),   // [^id]
    Math   (String),       // inline LaTeX
}
```

### Tables

```rust
pub struct Table {
    pub headers: Vec<String>,
    pub rows:    Vec<Vec<String>>,
    pub caption: Option<String>,
    pub spans:   Vec<CellSpan>,     // merged cells; omitted from JSON when empty
}

pub struct CellSpan { pub row: usize, pub col: usize, pub rows: usize, pub cols: usize }
```

The grid is rectangular. Row 0 of a span refers to `headers`, row 1 to `rows[0]`. Cells covered by a merge hold `""`. `Table::new(headers, rows)` builds a table without spans, `Table::expanded()` copies each merged value into the cells it covers (used by the chunker so that every split row is self-contained), and `TableBuilder` places cells at absolute positions for parsers.

### Supporting types

```rust
pub struct ListItem   { pub content: Vec<Inline>, pub sublist: Option<Box<NestedList>> }
pub struct NestedList { pub ordered: bool, pub items: Vec<ListItem> }

pub enum ImageData {
    Base64 { mime: String, data: String },  // data: URI
    Path   (String),                         // local / relative / package-internal path
    Url    (String),                         // external URL
}
```

Helpers: `Document::new`, `Document::push`, `Document::diagnose`, `DocumentMetadata::new`, `Inline::text`, `Inline::plain`, `ir::plain_text`, `ListItem::new`, `Table::new`, `Table::width`.

---

## 6. Public API Reference

### 6.1 The `FormatParser` Trait

```rust
pub trait FormatParser: Send + Sync {
    fn supported_extensions(&self) -> &[&str];
    fn can_parse_bytes(&self, header: &[u8]) -> bool;
    fn name(&self) -> &'static str;
    fn parse(&self, input: &mut dyn Read, filename: &str) -> Result<Document, ParseError>;

    // Provided methods (override to honor limits and avoid copies):
    fn parse_with(&self, input: &mut dyn Read, filename: &str, opts: &ParseOptions)
        -> Result<Document, ParseError> { self.parse(input, filename) }
    fn parse_owned(&self, data: Vec<u8>, filename: &str, opts: &ParseOptions)
        -> Result<Document, ParseError> { self.parse_with(&mut Cursor::new(data), filename, opts) }
}
```

The registry always calls `parse_owned`. Built-in parsers implement it directly, so the input buffer is moved, not copied. ZIP-based parsers return `false` from `can_parse_bytes`; the registry identifies ZIP containers itself.

### 6.2 `ParserRegistry`

```rust
ParserRegistry::with_defaults() -> Self                      // default parsers, default ParseOptions
ParserRegistry::with_options(opts: ParseOptions) -> Self     // custom limits and behavior
ParserRegistry::empty() -> Self
fn register(&mut self, parser: Box<dyn FormatParser>)
fn parser_names(&self) -> Vec<&'static str>
fn options(&self) -> &ParseOptions
fn set_options(&mut self, opts: ParseOptions)
fn is_supported(&self, path: &Path) -> bool                 // reads only the header / zip directory

fn parse_to_ir(&self, path: &Path)                                   -> Result<Document, ConvertError>
fn convert_to_markdown(&self, path: &Path)                           -> Result<String, ConvertError>
fn convert_to_markdown_with(&self, path: &Path, o: &RenderOptions)   -> Result<String, ConvertError>
fn parse_reader(&self, r: &mut dyn Read, filename: &str, ext_hint: Option<&str>)
                                                                     -> Result<Document, ConvertError>
fn parse_bytes(&self, data: Vec<u8>, filename: &str, ext_hint: Option<&str>)
                                                                     -> Result<Document, ConvertError>
```

`parse_bytes` is the entry point for uploads: no temporary file is needed. The extension hint falls back to the extension of `filename`.

### 6.3 `ParseOptions` and `Limits`

```rust
pub struct ParseOptions {
    pub limits: Limits,
    pub extract_images: bool,        // default true; false keeps package paths only
    pub include_hidden: bool,        // default false; HTML hidden elements, hidden sheets
    pub strip_page_furniture: bool,  // default true; PDF running headers/footers and page numbers
}
```

See [Limits and Security](#12-limits-and-security) for `Limits`.

### 6.4 `MarkdownRenderer`

```rust
MarkdownRenderer::render(doc: &Document) -> String                          // frontmatter + body, images embedded
MarkdownRenderer::render_with(doc: &Document, o: &RenderOptions) -> String
MarkdownRenderer::render_blocks(blocks: &[Block]) -> String                 // body only
MarkdownRenderer::render_blocks_with(blocks: &[Block], o: &RenderOptions) -> String
MarkdownRenderer::render_block(block: &Block, o: &RenderOptions) -> String

pub struct RenderOptions { pub images: ImageMode, pub frontmatter: bool }
pub enum ImageMode { Embed, Placeholder, Omit }   // FromStr: "embed" | "placeholder" | "omit"
```

`Placeholder` writes base64 images as `![alt]()` and keeps URL and path references; `Omit` drops image blocks.

Frontmatter values are written as JSON strings (valid YAML 1.2), so titles containing `:`, quotes, newlines, `true` or `null` stay strings:

```yaml
---
title: "Quarterly Report"
author: ""
source_format: hwpx
original_filename: "report.hwpx"
page_count: 12
language: "ko"
created_at: "2026-01-02T03:04:05+00:00"
---
```

**Escaping.** Plain text is escaped by context so that the Markdown parses back to the same text:

- always: `\`, `` ` ``, `*`, `[`, `]`, `<`, `$`, `|`, `~`; `_` at word boundaries; `&` when it looks like an entity
- at the start of a line only: `#`, `>`, `-`, `+`, `=`, and the dot or parenthesis of `1.` / `1)`

Code fences are one backtick longer than the longest backtick run in the code (tildes when the info string contains a backtick). Inline code uses the same rule. Nested list children are indented to the parent's content column, so ordered lists nest correctly.

### 6.5 Error Types

```rust
pub enum ParseError {
    Io(std::io::Error),
    Container   { format, detail },   // zip/OLE2 corruption or missing entry
    Markup      { format, detail },   // XML / markup parse failure
    Encoding    { format, detail },
    Unsupported { format, detail },   // e.g. password-protected PDF
    Limit       { format, detail },   // input rejected by Limits
    Internal    { format, detail },   // a parser panicked; the panic was contained
}

pub enum ConvertError { Io(std::io::Error), UnsupportedFormat(String), Parse(ParseError) }

pub enum ChunkError {
    InvalidConfig(String),                                       // max_tokens == 0, overlap >= max, bad level
    Indivisible { unit: String, tokens: usize, max_tokens: usize }, // one grapheme exceeds the budget
}
```

The error types do not depend on optional dependencies, so the crate compiles under any feature combination.

---

## 7. Per-Format Behavior

| Format | Extensions | Extracted |
|---|---|---|
| **DOCX** | `docx` `docm` `dotx` | Headings (style names `Heading N` / `Title`, `w:outlineLvl` in styles and paragraphs), paragraphs, bold/italic/strike, **hyperlinks** (`w:hyperlink` and `HYPERLINK` field codes), **numbered and bulleted lists with nesting** (`numbering.xml`, style numbering), **tables with merged cells** (`gridSpan`, `vMerge`), nested tables (flattened into the cell), text boxes, images (`a:blip`, `v:imagedata`, alt from `wp:docPr`), **footnotes and endnotes**, **OMML math as LaTeX**, title/author/language/created |
| **PPTX** | `pptx` `pptm` `ppsx` | Slides in **presentation order** (`p:sldIdLst`), slide title placeholder to `##`, text, bold/italic/strike, **run hyperlinks**, **tables with merged cells** (`gridSpan`, `rowSpan`, `hMerge`, `vMerge`), images with alt text, one `PageBreak` per slide boundary |
| **Spreadsheets** | `xlsx` `xlsm` `xlsb` `xls` `ods` | One `##` heading plus table per sheet, edge-trimmed used range, **dates as ISO 8601**, numbers with 15 significant digits like Excel, **merged regions** (not for ODS), hidden sheets skipped with a diagnostic, title/author |
| **HWPX** | `hwpx` | Headings (style `Outline N` / `개요 N`, paragraph outline numbering), **bold/italic/strike from `charPr`**, numbered and bulleted lists from `paraPr`, **text before and after tables kept in order**, **tables with merged cells** (`cellAddr` + `cellSpan`), **footnotes and endnotes**, **EqEdit equations as LaTeX** (best effort), images, headers/footers excluded, title/author/language |
| **PDF** | `pdf` | Text (CID / ToUnicode fonts, Korean included), **layout-based reading order** (gutter detection, column bands, XY-Cut), **font-size headings with depth from the outline and section numbering**, **stream tables with prose-column rejection**, running header/footer and page number removal, rotated margin text kept separately, JPEG/JPEG2000 images per page, metadata, per-page diagnostics for failed or text-less pages |
| **HTML** | `html` `htm` `xhtml` | Charset from BOM or `<meta charset>` (EUC-KR and others), main content from `<article>` / `<main>` / `<body>`, headings, paragraphs, **inline images in order**, nested lists, **tables with `rowspan`/`colspan` and captions**, code, quotes, links, emphasis, hidden content and zero-width characters removed (with diagnostics), language from `<html lang>` |
| **Markdown** | `md` `markdown` `mdown` `mkd` | Re-normalization of all CommonMark/GFM constructs, **footnotes**, **`$` math**, YAML front matter `title:`, raw HTML reduced to its text |

### PDF layout pipeline (model-free)

1. **Lines.** Glyphs are grouped by baseline with a tolerance of `0.5 x min(line median size, glyph size)`. A single large glyph can no longer pull two neighbouring lines into one. Glyphs whose baseline is rotated by more than about 5 degrees are collected separately and appended at the end of the page.
2. **Segments.** A line is split where the horizontal gap exceeds `1.2 x font size` (column gutters, table cells). Glyphs printed twice at the same position (fake bold) count once.
3. **Furniture.** Lines in the top or bottom 7% of the page that repeat on at least 40% of pages (digits normalized), and page-number-only lines, are removed and reported.
4. **Tables.** Consecutive rows with two or more aligned cells form a candidate. Columns whose cells read like prose (median of four or more words, few numeric cells) are given back to the body text; the remaining cells are judged again. This is what keeps two-column body text from being read as a table.
5. **Reading order.** Column gutters are found from an x-coverage histogram that tolerates a few crossing segments. Lines and tables that cross a gutter (titles, full-width tables) become separators; the bands between them are read column by column. This follows the masking idea of XY-Cut++ using glyph geometry only; it does not use the paper's block labels and makes no claim to reproduce its scores.
6. **Headings.** Groups of one to three lines set larger than the body font become headings, except multi-segment lines of the same size (author lists) and long sentences ending with a period. The level comes from the PDF outline when the text matches an outline entry, then from section numbering (`1`, `1.2`, `IV.`, `제1장`, `제2절`), then from font-size rank. A body-size line whose text matches an outline entry is also a heading.
7. **Paragraphs.** Lines are joined unless the vertical gap or the font size changes; a sentence that continues from the bottom of one column to the top of the next is kept together. A line-final hyphen between lowercase Latin letters is removed; ideographic lines are joined without a space.

Scanned pages have no text layer and produce the `pdf.no_text` diagnostic; OCR is outside this crate.

### Diagnostics codes

| Code | Meaning |
|---|---|
| `input.extension_mismatch` | The ZIP content does not match the file extension; parsed by content |
| `image.limit_skipped` | Images over `max_images` or `max_image_bytes` were kept as path references or skipped |
| `html.hidden_removed`, `html.zero_width_removed` | Hidden elements or zero-width characters were removed |
| `html.decode_replaced`, `html.depth_limited` | Invalid bytes replaced; subtrees deeper than the limit flattened to text |
| `markdown.html_stripped` | Raw HTML fragments were reduced to their text |
| `xlsx.hidden_sheets_skipped`, `xlsx.sheet_skipped` | Hidden sheets not converted; a sheet without cells (chart sheet) skipped |
| `hwpx.header_footer_removed` | Header/footer/hidden-comment blocks excluded |
| `pptx.slide_missing` | A slide listed in the presentation is missing from the package |
| `pdf.furniture_removed`, `pdf.no_text`, `pdf.page_failed` | Running headers removed; pages without text; a page whose extraction failed |
| `pdf.images_unsupported_filter`, `pdf.images_failed` | Images with filters other than DCT/JPX; image extraction failure |

---

## 8. Semantic Chunking

Chunks follow the document structure first and the token budget second.

```rust
pub struct SemanticChunker {
    pub max_tokens:      usize,     // e.g. 512, applies to the text that will be embedded
    pub overlap_tokens:  usize,     // e.g. 64, must be smaller than max_tokens
    pub heading_levels:  Vec<u8>,   // split points, e.g. [1, 2]
    pub heading_context: bool,      // add `embedding_text` = "A > B\n\n" + content
    pub images:          ImageMode, // default Placeholder
}
// Default: 512 / 64 / [1, 2] / false / Placeholder

pub struct Chunk {
    pub index:          usize,
    pub heading_path:   Vec<String>,     // common section path of every block in the chunk
    pub content:        String,          // Markdown
    pub embedding_text: Option<String>,  // only when heading_context is on
    pub token_count:    usize,           // counter.count(embedding_text or content)
    pub page_start:     Option<usize>,   // PDF / PPTX, 1-based
    pub page_end:       Option<usize>,
    pub metadata:       DocumentMetadata,
}

chunker.validate()                              -> Result<(), ChunkError>
chunker.chunk(&doc)                             -> Result<Vec<Chunk>, ChunkError>   // HeuristicTokenCounter
chunker.chunk_with(&doc, &my_token_counter)     -> Result<Vec<Chunk>, ChunkError>
```

### How chunks are built

1. Every block is rendered to a unit. A block that does not fit on its own is split by kind: **paragraphs** by words with a preference for sentence ends, then by grapheme clusters (emoji ZWJ sequences and combining marks stay intact); **tables** by rows with the **header repeated** in every piece (merged cells are expanded first; a row that does not fit even alone becomes `header: value` text); **code and display math** by lines with the fence kept; **lists** by items with correct numbering.
2. Units are packed in order. A heading at a level in `heading_levels` starts a new chunk; a chunk is never emitted with headings alone when they can travel with the next block.
3. **The budget is checked on the final string.** Token counts are not additive for subword tokenizers, so the chunker re-counts the exact text it returns (including the heading context) instead of summing per-block estimates.
4. **Overlap fits inside the budget.** Trailing units are carried over only if they fit `overlap_tokens` and leave room for the next unit; when the last unit is too large, only the last words of its plain text are carried. Tables and code are never partially repeated. Overlap does not cross top-level sections.
5. Content is never truncated. If a single grapheme cannot fit (a counter that counts more than `max_tokens` for one character), `ChunkError::Indivisible` is returned.

`heading_path` is the **deepest common section** of all blocks in the chunk. A chunk that holds the end of section 1 and the beginning of section 1.1 reports `["1"]`, not `["1", "1.1"]`.

### Token counting

```rust
pub trait TokenCounter { fn count(&self, text: &str) -> usize; }
```

The default `HeuristicTokenCounter` is a dependency-free multilingual approximation (about 4 Latin characters per token, 1 token per CJK character). Wrap `tiktoken-rs` or HuggingFace `tokenizers` in a `TokenCounter` and pass it to `chunk_with` for exact counts.

---

## 9. CLI Tool (`rmt`)

```bash
cargo build --release --features cli
```

```bash
# Convert a single file (stdout if output is omitted); diagnostics go to stderr
rmt convert ./report.docx -o ./report.md --images placeholder

# Batch-convert a directory (recursive, parallel)
rmt batch ./docs/ -o ./out/ --parallel 8

# Parse -> semantic chunking -> JSONL
rmt chunk ./report.pdf --max-tokens 512 --overlap 64 --heading-levels 1,2 --heading-context -o ./report.jsonl

# stdin/stdout pipe (format hint for non-ZIP input)
cat input.pdf | rmt convert --from pdf > output.md
```

| Subcommand | Options | Behavior |
|---|---|---|
| `convert` | `[input]` `-o` `--from <ext>` `--images` `--include-hidden` | One file or stdin to Markdown. Refuses an output path equal to the input. |
| `batch` | `<input_dir>` `-o <dir>` `--parallel <N>` `--overwrite` `--keep-ext` `--images` `--include-hidden` | Plans every output path first and **writes nothing** if two inputs map to the same output (`a.docx` and `a.pdf` both to `a.md`; use `--keep-ext` for `a.docx.md`) or an output exists without `--overwrite`. An input file is never overwritten, even with `--overwrite`. Symlinked directories are not followed; an output directory inside the input is skipped. Files are written to a temporary name and renamed. |
| `chunk` | `<input>` `--max-tokens` `--overlap` `--heading-levels` `--heading-context` `--images` `-o` | Chunks as JSONL, one object per line. Invalid settings are rejected before parsing. |

---

## 10. Python Bindings (PyO3)

Built with **abi3**, so one wheel serves Python 3.9 and later. **Conversion releases the GIL**, so several Python threads can convert at the same time.

```bash
pip install rust_markdown_transformer
```

```python
import json
import rust_markdown_transformer as rmt

rmt.__version__                               # "0.2.0"
rmt.supported_parsers()                       # ['docx', 'pptx', 'xlsx', 'hwpx', 'pdf', 'html', 'markdown']
rmt.is_supported("a.docx")                    # True

md = rmt.convert_to_markdown("report.hwpx", images="placeholder", include_hidden=False)
ir = json.loads(rmt.convert_to_ir_json("report.pdf"))          # includes "diagnostics"
chunks = json.loads(rmt.convert_to_chunks(
    "report.pdf", max_tokens=512, overlap=64, heading_levels=[1, 2],
    heading_context=True, images="placeholder"))

# Uploads: bytes in, no temporary file
md2 = rmt.convert_bytes_to_markdown(data, "upload.docx")
ir2 = rmt.convert_bytes_to_ir_json(data, "upload.bin", ext="pdf")
ch2 = rmt.convert_bytes_to_chunks(data, "upload.hwpx", max_tokens=256, overlap=0)
```

Errors: conversion failures (corrupt input, unsupported format, limits) raise `RuntimeError`; invalid arguments (`images="x"`, `overlap >= max_tokens`, a heading level outside 1 to 6) raise `ValueError`.

### Building from source

```bash
pip install maturin
maturin develop --release        # install into the current venv
maturin build --release          # target/wheels/rust_markdown_transformer-*.whl
```

---

## 11. Embedding into a Service Pipeline

| Host | Surface | Install |
|---|---|---|
| Python RAG (LangChain / LlamaIndex / custom) | Python module | `pip install rust_markdown_transformer` |
| Rust service | crate | `Cargo.toml` dependency |
| Other languages / batch / orchestration | CLI (`rmt`) | `cargo install --git https://github.com/arabangoo/rust_markdown_transformer rust_markdown_transformer --features cli` |

### Python ingestion worker

```python
import hashlib, json
from pathlib import Path
import rust_markdown_transformer as rmt

def ingest(corpus: str, collection):
    for path in Path(corpus).rglob("*"):
        if not path.is_file() or not rmt.is_supported(str(path)):
            continue
        try:
            chunks = json.loads(rmt.convert_to_chunks(str(path), max_tokens=512, overlap=64, heading_context=True))
        except RuntimeError as e:            # corrupt, unsupported or over the limits
            print(f"skip {path}: {e}")
            continue
        points = [{
            "id": hashlib.sha1(f"{path}:{c['index']}".encode()).hexdigest(),   # idempotent re-ingestion
            "vector": embed(c.get("embedding_text") or c["content"]),
            "payload": {
                "text": c["content"],
                "heading_path": c["heading_path"],
                "pages": [c.get("page_start"), c.get("page_end")],
                "source": str(path),
                "source_format": c["metadata"]["source_format"],
            },
        } for c in chunks]
        collection.upsert(points=points)
```

LangChain's `MarkdownHeaderTextSplitter` and LlamaIndex's `MarkdownNodeParser` also accept the output of `convert_to_markdown` directly.

### Rust service

```toml
[dependencies]
rust_markdown_transformer = { git = "https://github.com/arabangoo/rust_markdown_transformer", tag = "v0.2.0" }
```

Parsing is synchronous and CPU-bound; wrap it in `spawn_blocking` inside an async server and use `parse_bytes` for uploads:

```rust
use rust_markdown_transformer::{MarkdownRenderer, ParseOptions, Limits, ParserRegistry};

async fn convert_handler(filename: String, bytes: Vec<u8>) -> Result<String, String> {
    tokio::task::spawn_blocking(move || {
        let registry = ParserRegistry::with_options(ParseOptions {
            limits: Limits { max_input_bytes: 50 * 1024 * 1024, ..Limits::default() },
            ..ParseOptions::default()
        });
        let doc = registry.parse_bytes(bytes, &filename, None).map_err(|e| e.to_string())?;
        Ok(MarkdownRenderer::render(&doc))
    })
    .await
    .map_err(|e| e.to_string())?
}
```

---

## 12. Limits and Security

Untrusted documents are the normal case for an ingestion service, so every input is bounded:

| `Limits` field | Default | Applies to |
|---|---|---|
| `max_input_bytes` | 512 MiB | Every input, counted while reading |
| `max_archive_entries` | 10,000 | ZIP containers (DOCX, PPTX, HWPX) |
| `max_entry_bytes` | 256 MiB | One ZIP entry, **counted on the bytes actually decompressed** (declared sizes are not trusted) |
| `max_total_uncompressed_bytes` | 1 GiB | All entries read from one document |
| `max_nesting_depth` | 256 | XML element depth, HTML DOM recursion, nested lists |
| `max_pdf_pages` | 10,000 | PDF page count |
| `max_pdf_chars` | 50,000,000 | Glyphs collected from one PDF |
| `max_sheet_cells` | 10,000,000 | Rows x columns of one sheet |
| `max_images` | 5,000 | Images extracted per document (the rest are kept as references, with a diagnostic) |
| `max_image_bytes` | 64 MiB | One image |

The defaults are ceilings chosen so that ordinary office documents are not rejected; they were **not derived from a measured corpus**. A service should set them from its own input sizes and concurrency. Inputs over a limit are rejected with `ParseError::Limit`; nothing is half-converted.

Other properties:

- **XML entities.** Only the five predefined entities and character references are resolved; DTD-defined and external entities are never expanded.
- **ZIP.** Entries are read into memory on demand and never extracted to disk, so symlink entries cannot escape a directory. Only the parts a parser needs are read.
- **Panics** in parsers or dependencies are contained and reported as `ParseError::Internal`. A panic guard does not protect against the process running out of memory; the limits above are what bound memory.
- **HTML** recursion is bounded, so deeply nested markup cannot overflow the stack.
- **Dependencies** are on versions at or above the patched ranges of the RustSec advisories listed in the [changelog](#16-changelog).

---

## 13. Adding a New Format Parser

```rust
use rust_markdown_transformer::{Block, Document, DocumentMetadata, FormatParser, Inline, ParserRegistry, SourceFormat};
use rust_markdown_transformer::error::ParseError;
use std::io::Read;

struct PlainTextParser;

impl FormatParser for PlainTextParser {
    fn supported_extensions(&self) -> &[&str] { &["txt", "log"] }
    fn name(&self) -> &'static str { "plaintext" }
    fn can_parse_bytes(&self, _h: &[u8]) -> bool { false }

    fn parse(&self, input: &mut dyn Read, filename: &str) -> Result<Document, ParseError> {
        let mut s = String::new();
        input.read_to_string(&mut s)?;
        let mut doc = Document::new(DocumentMetadata::new(SourceFormat::Unknown, filename));
        for para in s.split("\n\n").filter(|p| !p.trim().is_empty()) {
            doc.push(Block::Paragraph(vec![Inline::text(para.trim())]));
        }
        Ok(doc)
    }
}

let mut registry = ParserRegistry::with_defaults();
registry.register(Box::new(PlainTextParser));
```

To honor `Limits` and avoid copying the input, implement `parse_owned` as well. Use `Document::diagnose` for anything you skip.

---

## 14. Build, Feature Combinations, and Testing

```bash
cargo build --release                                   # library, all formats
cargo build --release --features cli                    # rmt binary
maturin develop --release                               # Python module

cargo test --locked --features cli                      # unit + integration + regression + CLI tests
cargo clippy --locked --all-targets --features cli -- -D warnings
for f in docx pptx xlsx hwpx pdf html markdown; do cargo build --no-default-features --features "$f"; done
```

Test suites (all fixtures are synthesized inside the tests, so no external files are needed):

| Suite | What it covers |
|---|---|
| unit tests in `src/` | Escaping, fences, table builder, list nesting, OMML and EqEdit conversion, XML entity merging and depth limit, PDF numbering/page-number/joining rules, spreadsheet number formatting |
| `tests/integration.rs` | Every parser end to end, renderer, chunker, registry dispatch |
| `tests/regressions.rs` | Every defect fixed in 0.2.0 (chunk limits and overlap, token counts, heading paths, escaping round trips, inline images, hidden HTML, ZIP sniffing, zip bombs, merged cells in every format, HWPX text around tables and footnotes, PPTX order, spreadsheet dates, two-column PDFs, rotated text, page furniture) plus a randomized property test of the chunker invariants over 300 generated documents |
| `tests/cli.rs` | Output collisions, overwrite protection, input protection, chunk config validation (needs `--features cli`) |

The release workflow runs the tests, clippy with `-D warnings`, and the single-format builds before any wheel is published.

---

## 15. Directory Layout

```text
rust_markdown_transformer/
  Cargo.toml  Cargo.lock  pyproject.toml  README.md  LICENSE
  src/
    lib.rs          crate root, re-exports
    ir.rs           common IR, TableBuilder
    options.rs      ParseOptions, Limits, ImageMode
    error.rs        ParseError, ConvertError, ChunkError
    registry.rs     FormatParser trait, ParserRegistry, ZIP sniffing
    renderer.rs     IR -> Markdown (escaping, fences, HTML tables)
    chunker.rs      SemanticChunker, TokenCounter
    python.rs       PyO3 bindings (feature = "python")
    bin/rmt.rs      CLI (feature = "cli")
    parsers/
      xml.rs        quick-xml adapter (entities, local names, depth limit, subtree DOM)
      ooxml.rs      ZIP package access with limits, relationships, image loading
      lists.rs      levelled items -> nested lists
      omml.rs       Word math -> LaTeX
      eqedit.rs     Hancom EqEdit -> LaTeX
      media.rs      base64, MIME
      pdf_layout.rs PDF layout reconstruction
      docx.rs  pptx.rs  xlsx.rs  hwpx.rs  pdf.rs  html.rs  markdown.rs
  examples/  convert.rs  usage.py
  tests/     integration.rs  regressions.rs  cli.rs
```

---

## 16. Changelog

### 0.2.0

This release fixes defects found in two independent reviews of 0.1.x and adds the structure that RAG ingestion needs. It changes the public API; see "Upgrading from 0.1".

#### New

- **Chunking**: per-kind splitting of oversized blocks, table header repetition, overlap bounded by the budget, exact token counts on the final text, `heading_context` / `embedding_text`, `index`, `page_start` / `page_end`, config validation.
- **IR**: `Document.diagnostics`, `Table.spans` (merged cells), `Inline::FootnoteRef`, `Inline::Math`, `TableBuilder`, `Table::expanded`.
- **Merged cells** in DOCX, PPTX, HWPX, HTML and spreadsheets, rendered as HTML tables.
- **DOCX**: hyperlinks (relationship and field code), numbered/bulleted list nesting, `outlineLvl` headings, footnotes and endnotes, OMML math, creation date and language.
- **HWPX**: bold/italic/strike, paragraph numbering lists and outline headings, footnotes and endnotes, EqEdit math, `개요 N` style names, author and language.
- **PPTX**: presentation order, run hyperlinks, image alt text.
- **Spreadsheets**: XLS, XLSB and ODS via calamine; ISO dates; Excel-like numbers; merged regions; hidden sheets.
- **PDF**: column-aware reading order, outline and numbering-based heading levels, running header/footer removal, rotated text, per-page images and diagnostics, `PageBreak` for empty pages, encrypted files with an empty password, `/Lang` and creation date.
- **HTML**: declared charsets (EUC-KR and others), hidden content and zero-width removal, `header`/`footer` kept inside articles, table captions, language.
- **Markdown input**: footnotes, `$` math, YAML front matter title, raw HTML text.
- **Registry**: content-based ZIP sniffing, `parse_bytes`, `ParseOptions` / `Limits`, panic containment.
- **Renderer**: `RenderOptions` and `ImageMode` (`embed`, `placeholder`, `omit`).
- **Python**: `convert_bytes_to_markdown`, `convert_bytes_to_ir_json`, `convert_bytes_to_chunks`, new keyword arguments, GIL released during conversion.
- **CLI**: collision and overwrite checks, `--overwrite`, `--keep-ext`, `--images`, `--include-hidden`, `--heading-context`, atomic writes, diagnostics on stderr.

#### Fixed

- A block larger than `max_tokens` produced an oversized chunk; overlap could push a chunk over the limit (e.g. 13 tokens with `max_tokens = 8`).
- `token_count` was a sum of per-block estimates and differed from the returned text.
- `heading_path` could name a sub-heading for text that came before it.
- Plain text such as `*literal*`, `# x` or `1. x` turned into Markdown syntax; code containing four backticks broke out of its fence.
- HTML: images inside paragraphs were dropped; hidden elements were included; rows of nested tables were merged into the outer table; deep nesting could overflow the stack.
- A PPTX (or any ZIP document) without a known extension was always parsed as DOCX.
- PDF: a large glyph merged two lines into one; two-column body text was read as a table; pages with a table skipped reading-order reconstruction; empty pages shifted page numbers.
- HWPX: text before a table or footnote in the same paragraph was lost and footnote text was duplicated as a heading; an empty `<hp:t/>` made the parser collect the wrong text.
- DOCX: text box content was emitted twice and the text before it was lost; numbered lists were always unordered.
- XLSX: dates were written as serial numbers.
- Merged cells shifted the remaining cells to the left in every format.
- The CLI wrote `report.docx` and `report.pdf` to the same `report.md` and overwrote existing files.
- ZIP entries were fully decompressed into memory without size limits.
- `Cargo.lock` and `Cargo.toml` disagreed on the package version; the lock file is now tracked.

#### Dependencies and advisories

`zip` 2 to 9.9, `quick-xml` 0.37 to 0.42 (one version in the tree, shared with calamine), `calamine` 0.26 to 0.39, `scraper` 0.21 to 0.29, `pulldown-cmark` 0.12 to 0.13.6, `lopdf` 0.36 to 0.42 (the version `pdf-extract` 0.12 requires), `pdf-extract` 0.9 to 0.12.1, `pyo3` 0.24 to 0.30.1; new `unicode-segmentation` and `encoding_rs`.

The new versions are at or above the patched ranges of RUSTSEC-2026-0194 and RUSTSEC-2026-0195 (quick-xml), RUSTSEC-2026-0436 and RUSTSEC-2026-0628 (calamine), RUSTSEC-2026-0187 (lopdf), RUSTSEC-2026-0414 and RUSTSEC-2026-0433 (pulldown-cmark), RUSTSEC-2026-0176 and RUSTSEC-2026-0177 (pyo3), and the zip advisories RUSTSEC-2026-0367, 0368, 0369, 0429, 0545, 0546, 0547 and 0548. Of these, 0.1.x had a call path to RUSTSEC-2026-0194 (attribute checks in every XML parser). The ZIP `extract()` path (0429) and the CFB reader (0436) were not used by 0.1.x; the CFB reader is used now for XLS/XLSB and is on a patched version. The other advisories were not analysed for reachability.

#### Upgrading from 0.1

- `SemanticChunker::chunk` and `chunk_with` return `Result<Vec<Chunk>, ChunkError>`. The struct has new fields; use `..Default::default()`.
- `Chunk` has new fields; page breaks are no longer written into chunk content as `---`. Chunks use `ImageMode::Placeholder` by default, so base64 data no longer appears in chunks.
- `heading_path` is now the common section path of the chunk.
- `Document` has `diagnostics`, `Table` has `spans`, `Inline` has two new variants. Code that builds these with struct literals or matches `Inline` exhaustively needs updating; use `Document::new` and `Table::new`.
- Rendered Markdown changes: frontmatter strings are quoted, plain text is escaped (backslashes appear before `*`, `[`, `~`, line-initial `1.` and so on), merged tables are HTML, code fences may be longer than three backticks, nested ordered lists are indented to the content column, PDF image alt text is `page N image K`.
- ZIP inputs are dispatched by content. Built-in ZIP parsers return `false` from `can_parse_bytes`.
- Inputs over `Limits` are rejected. Raise the limits with `ParserRegistry::with_options` if your documents are larger.
- Spreadsheet dates are ISO strings and floats use 15 significant digits.
- HTML hidden elements are removed by default (`include_hidden` restores them).
- `rmt batch` refuses colliding or existing outputs unless `--keep-ext` / `--overwrite` is given.
- Python: invalid chunk arguments raise `ValueError` instead of producing bad chunks.
- MSRV is 1.89.

#### Known limits

- **PDF** (model-free heuristics): superscript exponents inside tables can split a row; multi-line table cells are not merged; tick labels of charts can form small tables; ruled (lattice) tables are detected only by text alignment; the Tagged PDF structure tree is not used; headings set in bold at body size are found only through the outline; a hyphen at the end of a line between lowercase letters is removed, which also joins compounds such as "high-level" broken at their hyphen; right-to-left scripts are untested; no OCR.
- **DOCX**: list start numbers and numbering text are not reproduced (ordered lists restart at 1); headers, footers, comments, charts and SmartArt are not extracted; a text box is placed before the rest of the paragraph that anchors it.
- **PPTX**: speaker notes, charts and SmartArt are not extracted; bullet levels are not mapped to nested lists.
- **Spreadsheets**: display formats (percent, currency, decimals) are not applied; formulas give their cached value; ODS merged regions are not read.
- **HWPX**: hyperlinks are not extracted; EqEdit conversion covers common commands only and may not compile as LaTeX; binary HWP 5.0 is not supported.
- **HTML**: only the `hidden` attribute and inline `display:none` / `visibility:hidden` are evaluated; stylesheets are not.
- **Chunking**: with small budgets and `heading_context`, a chunk of headings only can still be produced as a fallback; the heuristic token counter is an approximation.
- **Operations**: the whole input is held in memory; there is no cancellation hook; peak memory has not been measured.
- **Measurements** in this release were taken on one Windows machine with two arXiv PDFs and six office documents; no public benchmark (OmniDocBench, READoc) has been run.

### 0.1.1

README rewritten in English and republished to PyPI.

### 0.1.0

First release: DOCX, PPTX, XLSX, HWPX, PDF, HTML and Markdown to Markdown, IR JSON, heading-based chunking, CLI and Python bindings.

---

## 17. License

Apache-2.0
