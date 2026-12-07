//! 벡터 DB 최적화 Semantic Chunking 엔진 — README §8.
//!
//! 1. IR 블록을 렌더해 "단위(unit)" 로 만든다. 한 블록이 상한을 넘으면 블록 종류별로 다시 나눈다
//!    (문단: 문장 → 단어 → 글자(grapheme), 표: 머리행을 반복하며 행 단위, 코드: 줄 단위, 목록: 항목 단위).
//! 2. 단위를 앞에서부터 채운다. 분할 대상 헤딩에서 청크를 끊고, 넘치면 끊은 뒤 겹침을 붙인다.
//! 3. 상한 검사는 **반환할 최종 문자열**을 [`TokenCounter`] 로 다시 세어 한다. 토큰 수는 더할 수 있는
//!    값이 아니므로(서브워드 토크나이저) 블록별 합으로 추정하지 않는다.
//!
//! 보장 (계수기가 글자 하나를 `max_tokens` 이하로 세는 한):
//! - 모든 청크의 `token_count` = `counter.count(검색용 문자열)` ≤ `max_tokens`
//! - `heading_path` = 청크 안 모든 블록이 공통으로 속한 섹션 경로 (가장 깊은 공통 조상)
//! - 내용은 잘라 버리지 않는다. 나눌 수 없으면 [`ChunkError::Indivisible`] 를 돌려준다.

use serde::Serialize;
use unicode_segmentation::UnicodeSegmentation;

use crate::error::ChunkError;
use crate::ir::{plain_text, Block, Document, DocumentMetadata, Inline, Table};
use crate::options::ImageMode;
use crate::renderer::{escape_text, render_inlines, render_list, MarkdownRenderer, RenderOptions};

/// 텍스트의 토큰 수를 추정/계산하는 추상화.
pub trait TokenCounter {
    fn count(&self, text: &str) -> usize;
}

/// 의존성 0 다국어 근사 토큰 카운터.
///
/// - 라틴/ASCII 어절: 대략 4 글자 ≈ 1 토큰
/// - CJK(한중일) 글자: 글자당 ≈ 1 토큰 (서브워드 토크나이저의 실제 분포에 가깝게)
///
/// 정확한 값이 필요하면 실제 토크나이저를 구현한 [`TokenCounter`] 를 대신 주입한다.
#[derive(Debug, Clone, Copy, Default)]
pub struct HeuristicTokenCounter;

impl TokenCounter for HeuristicTokenCounter {
    fn count(&self, text: &str) -> usize {
        let mut tokens = 0usize;
        let mut latin_run = 0usize;
        for ch in text.chars() {
            if is_cjk(ch) {
                tokens += flush_latin(&mut latin_run);
                tokens += 1;
            } else if ch.is_whitespace() {
                tokens += flush_latin(&mut latin_run);
            } else {
                latin_run += 1;
            }
        }
        tokens += flush_latin(&mut latin_run);
        tokens
    }
}

fn flush_latin(run: &mut usize) -> usize {
    if *run == 0 {
        0
    } else {
        let t = (*run).div_ceil(4);
        *run = 0;
        t.max(1)
    }
}

fn is_cjk(ch: char) -> bool {
    matches!(ch as u32,
        0x1100..=0x11FF |   // Hangul Jamo
        0x3040..=0x30FF |   // Hiragana/Katakana
        0x3130..=0x318F |   // Hangul Compatibility Jamo
        0x3400..=0x4DBF |   // CJK Ext A
        0x4E00..=0x9FFF |   // CJK Unified
        0xAC00..=0xD7AF |   // Hangul Syllables
        0xF900..=0xFAFF     // CJK Compatibility
    )
}

/// 청킹 설정.
#[derive(Debug, Clone)]
pub struct SemanticChunker {
    /// 청크당 최대 토큰 (예: 512). 검색용 문자열 전체(헤딩 문맥 포함)에 적용된다.
    pub max_tokens: usize,
    /// 인접 청크 간 겹침 토큰 상한 (예: 64). `max_tokens` 보다 작아야 한다.
    pub overlap_tokens: usize,
    /// 어떤 헤딩 레벨에서 자를지 (예: `[1, 2]`).
    pub heading_levels: Vec<u8>,
    /// `true` 면 각 청크에 헤딩 경로(`A > B`)를 앞에 붙인 `embedding_text` 를 만든다.
    pub heading_context: bool,
    /// 청크 안 이미지 출력 방식 (기본: base64 는 대체문만).
    pub images: ImageMode,
}

impl Default for SemanticChunker {
    fn default() -> Self {
        SemanticChunker {
            max_tokens: 512,
            overlap_tokens: 64,
            heading_levels: vec![1, 2],
            heading_context: false,
            images: ImageMode::Placeholder,
        }
    }
}

/// 벡터 DB 적재 단위.
#[derive(Debug, Clone, Serialize)]
pub struct Chunk {
    /// 문서 안 순번 (0부터).
    pub index: usize,
    /// 청크 안 모든 블록의 공통 섹션 경로 — 예: `["1장", "1.2 절"]`.
    pub heading_path: Vec<String>,
    /// 청크 본문 (Markdown).
    pub content: String,
    /// `heading_context` 가 켜졌을 때 임베딩에 넣을 문자열 (헤딩 경로 + 본문).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub embedding_text: Option<String>,
    /// 검색용 문자열(`embedding_text`, 없으면 `content`)의 토큰 수 (사용한 [`TokenCounter`] 기준).
    pub token_count: usize,
    /// 첫 페이지(슬라이드) 번호, 1-기반. 페이지가 있는 포맷(PDF, PPTX)에서만.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub page_start: Option<usize>,
    /// 마지막 페이지(슬라이드) 번호.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub page_end: Option<usize>,
    /// 원본 문서 메타데이터 (모든 청크에 복제).
    pub metadata: DocumentMetadata,
}

impl Chunk {
    /// 임베딩에 넣을 문자열.
    pub fn text_for_embedding(&self) -> &str {
        self.embedding_text.as_deref().unwrap_or(&self.content)
    }
}

/// 렌더된 단위 하나.
#[derive(Debug, Clone)]
struct Unit {
    md: String,
    path: Vec<String>,
    page: Option<usize>,
    is_heading: bool,
    /// 분할 대상 헤딩 — 이 단위 앞에서 청크를 끊는다.
    splits: bool,
    /// 단어 단위 겹침에 쓸 평문 (문단류만).
    plain: Option<String>,
}

struct Piece {
    md: String,
    plain: Option<String>,
}

impl SemanticChunker {
    /// 설정 검사.
    pub fn validate(&self) -> Result<(), ChunkError> {
        if self.max_tokens == 0 {
            return Err(ChunkError::InvalidConfig("max_tokens must be at least 1".into()));
        }
        if self.overlap_tokens >= self.max_tokens {
            return Err(ChunkError::InvalidConfig(format!(
                "overlap_tokens ({}) must be smaller than max_tokens ({})",
                self.overlap_tokens, self.max_tokens
            )));
        }
        if let Some(l) = self.heading_levels.iter().find(|l| !(1..=6).contains(*l)) {
            return Err(ChunkError::InvalidConfig(format!("heading level {l} is outside 1..=6")));
        }
        Ok(())
    }

    /// 기본 [`HeuristicTokenCounter`] 로 청킹.
    pub fn chunk(&self, doc: &Document) -> Result<Vec<Chunk>, ChunkError> {
        self.chunk_with(doc, &HeuristicTokenCounter)
    }

    /// 임의의 [`TokenCounter`] 를 주입해 청킹.
    pub fn chunk_with(&self, doc: &Document, counter: &dyn TokenCounter) -> Result<Vec<Chunk>, ChunkError> {
        self.validate()?;
        let ctx = Ctx { cfg: self, counter };
        let units = ctx.units(doc)?;
        ctx.pack(units, &doc.metadata)
    }
}

struct Ctx<'a> {
    cfg: &'a SemanticChunker,
    counter: &'a dyn TokenCounter,
}

impl Ctx<'_> {
    fn count(&self, s: &str) -> usize {
        self.counter.count(s)
    }

    fn render_opts(&self) -> RenderOptions {
        RenderOptions { images: self.cfg.images, frontmatter: false }
    }

    /// 헤딩 경로 문맥 문자열. 너무 길면 마지막 헤딩만, 그래도 길면 없음.
    fn context_for(&self, path: &[String]) -> Option<String> {
        if !self.cfg.heading_context || path.is_empty() {
            return None;
        }
        let half = self.cfg.max_tokens / 2;
        let full = path.join(" > ");
        if self.count(&full) <= half {
            return Some(full);
        }
        let last = path.last().cloned().unwrap_or_default();
        if !last.is_empty() && self.count(&last) <= half {
            return Some(last);
        }
        None
    }

    fn final_text(&self, context: Option<&str>, body: &str) -> String {
        match context {
            Some(c) => format!("{c}\n\n{body}"),
            None => body.to_string(),
        }
    }

    fn fits_with(&self, context: Option<&str>, body: &str) -> bool {
        self.count(&self.final_text(context, body)) <= self.cfg.max_tokens
    }

    // ── 1. 블록 → 단위 ──────────────────────────────────────

    fn units(&self, doc: &Document) -> Result<Vec<Unit>, ChunkError> {
        let paginated = doc.metadata.source_format.is_paginated();
        let mut page = 1usize;
        let mut stack: Vec<(u8, String)> = Vec::new();
        let mut units: Vec<Unit> = Vec::new();
        for block in &doc.blocks {
            let mut is_heading = false;
            let mut splits = false;
            match block {
                Block::PageBreak => {
                    page += 1;
                    continue;
                }
                Block::Heading { level, text } => {
                    while stack.last().is_some_and(|(l, _)| l >= level) {
                        stack.pop();
                    }
                    stack.push((*level, crate::renderer::collapse_ws(text)));
                    is_heading = true;
                    splits = self.cfg.heading_levels.contains(level);
                }
                _ => {}
            }
            let path: Vec<String> = stack.iter().map(|(_, t)| t.clone()).collect();
            let pg = paginated.then_some(page);
            // 바로 앞의 헤딩들은 이 블록의 첫 조각과 한 청크에 들어가야 하므로 그 자리를 예산에서 뺀다.
            let lead: String = if is_heading {
                String::new()
            } else {
                let k = units.iter().rev().take_while(|u| u.is_heading).count();
                units[units.len() - k..].iter().map(|u| u.md.as_str()).collect::<Vec<_>>().join("\n\n")
            };
            for (i, p) in self.pieces(block, &path, &lead)?.into_iter().enumerate() {
                units.push(Unit {
                    md: p.md,
                    path: path.clone(),
                    page: pg,
                    is_heading: is_heading && i == 0,
                    splits: splits && i == 0,
                    plain: p.plain,
                });
            }
        }
        Ok(units)
    }

    fn pieces(&self, block: &Block, path: &[String], lead: &str) -> Result<Vec<Piece>, ChunkError> {
        let opts = self.render_opts();
        let context = self.context_for(path);
        // 앞 헤딩이 너무 커서 함께 들어갈 수 없으면 예약하지 않는다 (헤딩만 따로 청크가 된다).
        let with_lead = match &context {
            Some(c) => format!("{c}\n\n{lead}"),
            None => lead.to_string(),
        };
        // 예약 뒤 본문 자리가 절반 미만이면 예약하지 않는다 (작은 상한에서 조각을 만들 수 없게 되므로).
        let reserved = if lead.is_empty() || self.count(&with_lead) * 2 > self.cfg.max_tokens {
            context.clone()
        } else {
            Some(with_lead)
        };
        let ctx = reserved.as_deref();
        let fits = |s: &str| self.fits_with(ctx, s);

        let mut md = MarkdownRenderer::render_block(block, &opts).trim_end().to_string();
        // 큰 base64 이미지는 청크 상한 안에 들어갈 수 없으므로 대체문으로 낮춘다.
        if let Block::Image { .. } = block {
            if !md.is_empty() && !fits(&md) && opts.images == ImageMode::Embed {
                let o = RenderOptions { images: ImageMode::Placeholder, frontmatter: false };
                md = MarkdownRenderer::render_block(block, &o).trim_end().to_string();
            }
        }
        if md.is_empty() {
            return Ok(Vec::new());
        }
        let plain = block_plain(block);
        if fits(&md) {
            return Ok(vec![Piece { md, plain }]);
        }

        // 넘친다 — 블록 종류별 재분할.
        match block {
            Block::Paragraph(inl) => self.pack_inlines(inl, "", "", false, ctx),
            Block::Quote(inl) => self.pack_inlines(inl, "> ", "> ", true, ctx),
            Block::Footnote { id, content } => {
                let first = MarkdownRenderer::render_block(
                    &Block::Footnote { id: id.clone(), content: vec![] },
                    &opts,
                );
                let prefix = format!("{} ", first.trim_end());
                self.pack_inlines(content, &prefix, "", false, ctx)
            }
            Block::Heading { level, text } => {
                let prefix = format!("{} ", "#".repeat((*level).clamp(1, 6) as usize));
                self.pack_inlines(&[Inline::Text(text.clone())], &prefix, "", false, ctx)
            }
            Block::List { ordered, items } => self.pack_list(*ordered, items, 1, ctx),
            Block::Table(t) => self.pack_table(t, ctx),
            Block::CodeBlock { lang, code } => self.pack_lines(code, ctx, &|body: &str| {
                MarkdownRenderer::render_block(
                    &Block::CodeBlock { lang: lang.clone(), code: body.to_string() },
                    &opts,
                )
                .trim_end()
                .to_string()
            }),
            Block::Math { latex, display } => self.pack_lines(latex, ctx, &|body: &str| {
                MarkdownRenderer::render_block(
                    &Block::Math { latex: body.to_string(), display: *display },
                    &opts,
                )
                .trim_end()
                .to_string()
            }),
            Block::Image { alt, .. } => {
                self.pack_inlines(&[Inline::Text(format!("[image: {alt}]"))], "", "", false, ctx)
            }
            Block::HorizontalRule | Block::PageBreak => Err(self.indivisible(&md)),
        }
    }

    fn indivisible(&self, unit: &str) -> ChunkError {
        let shown: String = unit.chars().take(40).collect();
        ChunkError::Indivisible { unit: shown, tokens: self.count(unit), max_tokens: self.cfg.max_tokens }
    }

    /// 인라인을 단어 원자로 쪼개 채운다. 첫 조각에 `first_prefix`, 나머지에 `rest_prefix` 를 붙인다.
    fn pack_inlines(
        &self,
        inlines: &[Inline],
        first_prefix: &str,
        rest_prefix: &str,
        quote: bool,
        ctx: Option<&str>,
    ) -> Result<Vec<Piece>, ChunkError> {
        let cont = if quote { "> " } else { "" };
        let render = |atoms: &[Inline], first: bool| -> String {
            let p = if first { first_prefix } else { rest_prefix };
            format!("{p}{}", render_inlines(atoms, true, cont)).trim_end().to_string()
        };
        let fits = |s: &str| self.fits_with(ctx, s);

        let mut atoms: Vec<Inline> = Vec::new();
        for i in inlines {
            atomize(i, &mut atoms);
        }
        let mut out: Vec<Piece> = Vec::new();
        let mut cur: Vec<Inline> = Vec::new();
        let mut queue: std::collections::VecDeque<Inline> = atoms.into();

        while let Some(atom) = queue.pop_front() {
            let first = out.is_empty();
            let mut cand = cur.clone();
            cand.push(atom.clone());
            if fits(&render(&cand, first)) {
                cur = cand;
                continue;
            }
            if cur.is_empty() {
                // 원자 하나가 넘친다 → 글자 단위로 쪼개 앞에 되돌려 넣는다.
                let parts = split_atom_graphemes(&atom);
                if parts.len() <= 1 {
                    return Err(self.indivisible(&render(&[atom], first)));
                }
                // 글자 묶음으로 다시 채우기 위해 두 덩어리씩 합쳐 넣지 않고 그대로 넣는다.
                for p in parts.into_iter().rev() {
                    queue.push_front(p);
                }
                continue;
            }
            // 문장 경계 선호: 현재 조각의 뒤쪽 절반 안에 문장 끝이 있으면 거기서 자른다.
            let cut = cur
                .iter()
                .enumerate()
                .rev()
                .find(|(k, a)| *k + 1 >= cur.len().div_ceil(2) && ends_sentence(a))
                .map(|(k, _)| k + 1)
                .unwrap_or(cur.len());
            let rest: Vec<Inline> = cur.split_off(cut);
            out.push(Piece { md: render(&cur, first), plain: Some(plain_text(&cur)) });
            cur = rest;
            queue.push_front(atom);
        }
        if !cur.is_empty() {
            let first = out.is_empty();
            out.push(Piece { md: render(&cur, first), plain: Some(plain_text(&cur)) });
        }
        Ok(out)
    }

    fn pack_list(
        &self,
        ordered: bool,
        items: &[crate::ir::ListItem],
        start: usize,
        ctx: Option<&str>,
    ) -> Result<Vec<Piece>, ChunkError> {
        let render = |a: usize, b: usize| -> String {
            render_list(ordered, &items[a..b], start + a, "").trim_end().to_string()
        };
        let fits = |s: &str| self.fits_with(ctx, s);
        let mut out = Vec::new();
        let mut a = 0;
        while a < items.len() {
            if !fits(&render(a, a + 1)) {
                // 항목 하나가 넘친다: 내용은 문단 조각으로, 하위 목록은 따로.
                let item = &items[a];
                let marker = if ordered { format!("{}. ", start + a) } else { "- ".to_string() };
                out.extend(self.pack_inlines(&item.content, &marker, "", false, ctx)?);
                if let Some(sub) = &item.sublist {
                    out.extend(self.pack_list(sub.ordered, &sub.items, 1, ctx)?);
                }
                a += 1;
                continue;
            }
            let mut b = a + 1;
            while b < items.len() && fits(&render(a, b + 1)) {
                b += 1;
            }
            out.push(Piece { md: render(a, b), plain: None });
            a = b;
        }
        Ok(out)
    }

    fn pack_table(&self, t: &Table, ctx: Option<&str>) -> Result<Vec<Piece>, ChunkError> {
        let opts = self.render_opts();
        let fits = |s: &str| self.fits_with(ctx, s);
        // 병합을 풀어 각 행이 자기완결적이게 한다.
        let t = if t.spans.is_empty() { t.clone() } else { t.expanded() };
        let render = |a: usize, b: usize, with_caption: bool| -> String {
            let mut piece = Table::new(t.headers.clone(), t.rows[a..b].to_vec());
            if with_caption {
                piece.caption = t.caption.clone();
            }
            MarkdownRenderer::render_block(&Block::Table(piece), &opts).trim_end().to_string()
        };
        let mut out: Vec<Piece> = Vec::new();
        if t.rows.is_empty() {
            // 머리행만 있는 거대 표 → 키 목록 문단으로.
            let text = t.headers.join(" | ");
            return self.pack_inlines(&[Inline::Text(text)], "", "", false, ctx);
        }
        let mut a = 0;
        while a < t.rows.len() {
            let cap = out.is_empty() && t.caption.is_some();
            if !fits(&render(a, a + 1, cap)) {
                // 머리행 + 한 행도 넘친다 → "머리: 값" 문단으로 풀어 나눈다 (내용 보존).
                let kv: Vec<String> = t.rows[a]
                    .iter()
                    .enumerate()
                    .filter(|(_, v)| !v.trim().is_empty())
                    .map(|(i, v)| {
                        let h = t.headers.get(i).map(|h| h.trim()).unwrap_or("");
                        if h.is_empty() {
                            v.trim().to_string()
                        } else {
                            format!("{h}: {}", v.trim())
                        }
                    })
                    .collect();
                if cap {
                    out.extend(self.pack_inlines(
                        &[Inline::Text(t.caption.clone().unwrap_or_default())],
                        "",
                        "",
                        false,
                        ctx,
                    )?);
                }
                out.extend(self.pack_inlines(&[Inline::Text(kv.join("; "))], "", "", false, ctx)?);
                a += 1;
                continue;
            }
            let mut b = a + 1;
            while b < t.rows.len() && fits(&render(a, b + 1, cap)) {
                b += 1;
            }
            out.push(Piece { md: render(a, b, cap), plain: None });
            a = b;
        }
        Ok(out)
    }

    /// 줄 단위 채우기 (코드, 디스플레이 수식). 줄 하나가 넘치면 글자 단위.
    fn pack_lines(
        &self,
        body: &str,
        ctx: Option<&str>,
        wrap: &dyn Fn(&str) -> String,
    ) -> Result<Vec<Piece>, ChunkError> {
        let fits = |s: &str| self.fits_with(ctx, &wrap(s));
        let mut lines: std::collections::VecDeque<String> =
            body.trim_end_matches('\n').split('\n').map(str::to_string).collect();
        let mut out: Vec<Piece> = Vec::new();
        let mut cur: Vec<String> = Vec::new();
        while let Some(line) = lines.pop_front() {
            let mut cand = cur.clone();
            cand.push(line.clone());
            if fits(&cand.join("\n")) {
                cur = cand;
                continue;
            }
            if cur.is_empty() {
                let g: Vec<&str> = line.graphemes(true).collect();
                if g.len() <= 1 {
                    return Err(self.indivisible(&wrap(&line)));
                }
                // 줄을 반으로 나눠 되돌려 넣는다 (이진 분할 → 글자까지 내려간다).
                let mid = g.len() / 2;
                lines.push_front(g[mid..].concat());
                lines.push_front(g[..mid].concat());
                continue;
            }
            out.push(Piece { md: wrap(&cur.join("\n")), plain: None });
            cur.clear();
            lines.push_front(line);
        }
        if !cur.is_empty() {
            out.push(Piece { md: wrap(&cur.join("\n")), plain: None });
        }
        Ok(out)
    }

    // ── 2. 단위 → 청크 ──────────────────────────────────────

    fn assemble(&self, units: &[Unit]) -> (Vec<String>, Option<String>, String) {
        let path = common_path(units);
        let context = self.context_for(&path);
        let body = units.iter().map(|u| u.md.as_str()).collect::<Vec<_>>().join("\n\n");
        (path, context, body)
    }

    fn fits_units(&self, units: &[Unit]) -> bool {
        let (_, context, body) = self.assemble(units);
        self.fits_with(context.as_deref(), &body)
    }

    fn pack(&self, units: Vec<Unit>, meta: &DocumentMetadata) -> Result<Vec<Chunk>, ChunkError> {
        let mut chunks: Vec<Chunk> = Vec::new();
        let mut cur: Vec<Unit> = Vec::new();
        for unit in units {
            if unit.splits && !cur.is_empty() && !cur.iter().all(|u| u.is_heading) {
                self.emit(&mut chunks, &cur, meta);
                cur.clear();
            }
            cur.push(unit);
            if self.fits_units(&cur) {
                continue;
            }
            let unit = cur.pop().expect("just pushed");
            if cur.is_empty() {
                // 단위는 혼자 들어가도록 만들어졌다 — 여기 오면 계수기가 결합에서 달라진 경우.
                return Err(self.indivisible(&unit.md));
            }
            // 헤딩만 남은 청크는 만들지 않는다: 헤딩을 다음 단위와 함께 둘 수 있으면 그렇게 한다.
            if cur.iter().all(|u| u.is_heading) {
                let mut with = cur.clone();
                with.push(unit.clone());
                while with.len() > 1 && !self.fits_units(&with) {
                    // 가장 바깥(앞) 헤딩부터 따로 내보낸다.
                    let first = with.remove(0);
                    self.emit(&mut chunks, std::slice::from_ref(&first), meta);
                }
                cur = with;
                continue;
            }
            self.emit(&mut chunks, &cur, meta);
            let mut next = self.overlap(&cur, &unit);
            next.push(unit);
            while next.len() > 1 && !self.fits_units(&next) {
                next.remove(0);
            }
            if !self.fits_units(&next) {
                return Err(self.indivisible(&next[0].md));
            }
            cur = next;
        }
        if !cur.is_empty() {
            self.emit(&mut chunks, &cur, meta);
        }
        Ok(chunks)
    }

    /// 앞 청크의 꼬리를 겹침으로 가져온다. 단위 전체를 가져오되 앞 청크 전체는 가져오지 않고,
    /// 꼬리 단위가 겹침 예산보다 크면 그 평문의 끝 단어들만 가져온다.
    fn overlap(&self, prev: &[Unit], next: &Unit) -> Vec<Unit> {
        let budget = self.cfg.overlap_tokens;
        if budget == 0 {
            return Vec::new();
        }
        let mut carry: Vec<Unit> = Vec::new();
        let mut used = 0usize;
        for u in prev.iter().rev() {
            let t = self.count(&u.md);
            if used + t <= budget && carry.len() + 1 < prev.len() {
                carry.insert(0, u.clone());
                used += t;
                continue;
            }
            if carry.is_empty() {
                if let Some(p) = &u.plain {
                    let words: Vec<&str> = p.split_inclusive(char::is_whitespace).collect();
                    let mut k = words.len();
                    while k > 0 {
                        let cand = words[k - 1..].concat();
                        if self.count(&escape_text(cand.trim(), true)) > budget {
                            break;
                        }
                        k -= 1;
                    }
                    let suffix = words[k..].concat();
                    let suffix = suffix.trim();
                    if !suffix.is_empty() && k > 0 {
                        carry.push(Unit {
                            md: escape_text(suffix, true),
                            path: u.path.clone(),
                            page: u.page,
                            is_heading: false,
                            splits: false,
                            plain: Some(suffix.to_string()),
                        });
                    }
                }
            }
            break;
        }
        if carry.iter().all(|u| u.is_heading) {
            return Vec::new();
        }
        // 다음 단위와 경로가 전혀 겹치지 않으면(다른 최상위 섹션) 겹침이 문맥을 흐리므로 버린다.
        if !next.path.is_empty() && carry.iter().any(|u| u.path.first() != next.path.first()) {
            return Vec::new();
        }
        carry
    }

    fn emit(&self, chunks: &mut Vec<Chunk>, units: &[Unit], meta: &DocumentMetadata) {
        let (heading_path, context, content) = self.assemble(units);
        if content.trim().is_empty() {
            return;
        }
        let embedding_text = context.as_deref().map(|c| self.final_text(Some(c), &content));
        let token_count = self.count(embedding_text.as_deref().unwrap_or(&content));
        let pages: Vec<usize> = units.iter().filter_map(|u| u.page).collect();
        chunks.push(Chunk {
            index: chunks.len(),
            heading_path,
            content,
            embedding_text,
            token_count,
            page_start: pages.iter().min().copied(),
            page_end: pages.iter().max().copied(),
            metadata: meta.clone(),
        });
    }
}

fn common_path(units: &[Unit]) -> Vec<String> {
    let mut iter = units.iter();
    let Some(first) = iter.next() else { return Vec::new() };
    let mut path = first.path.clone();
    for u in iter {
        let n = path.iter().zip(u.path.iter()).take_while(|(a, b)| a == b).count();
        path.truncate(n);
    }
    path
}

fn block_plain(block: &Block) -> Option<String> {
    match block {
        Block::Paragraph(i) | Block::Quote(i) => Some(plain_text(i)),
        _ => None,
    }
}

// ── 인라인 원자화 ─────────────────────────────────────────────

/// 인라인 하나를 단어 원자로 쪼갠다. 서식(굵게 등)은 원자마다 다시 씌운다
/// (렌더러가 연속된 같은 서식을 다시 하나로 합친다).
fn atomize(inline: &Inline, out: &mut Vec<Inline>) {
    match inline {
        Inline::Text(s) => {
            for w in split_words(s) {
                out.push(Inline::Text(w));
            }
        }
        Inline::Bold(x) | Inline::Italic(x) | Inline::Strike(x) => {
            let mut inner = Vec::new();
            atomize(x, &mut inner);
            for a in inner {
                out.push(rewrap(inline, a));
            }
        }
        other => out.push(other.clone()),
    }
}

fn rewrap(like: &Inline, inner: Inline) -> Inline {
    match like {
        Inline::Bold(_) => Inline::Bold(Box::new(inner)),
        Inline::Italic(_) => Inline::Italic(Box::new(inner)),
        Inline::Strike(_) => Inline::Strike(Box::new(inner)),
        _ => inner,
    }
}

/// 공백 뒤, 그리고 동아시아 문장 부호(。！？) 뒤에서 자른다. 공백은 앞 단어에 붙인다.
fn split_words(s: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut prev_ws = false;
    for c in s.chars() {
        let ws = c.is_whitespace();
        if prev_ws && !ws && !cur.is_empty() {
            out.push(std::mem::take(&mut cur));
        }
        cur.push(c);
        if matches!(c, '。' | '！' | '？') {
            out.push(std::mem::take(&mut cur));
            prev_ws = false;
            continue;
        }
        prev_ws = ws;
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

fn ends_sentence(atom: &Inline) -> bool {
    let p = atom.plain();
    let t = p.trim_end().trim_end_matches(['"', '\'', ')', ']', '”', '’', '」', '』']);
    t.ends_with(['.', '!', '?', '。', '！', '？']) && p.ends_with(char::is_whitespace)
        || t.ends_with(['。', '！', '？'])
}

/// 넘치는 원자 하나를 글자(grapheme) 묶음으로 반씩 나눈다 (이진 분할로 결국 글자 하나까지 내려간다).
fn split_atom_graphemes(atom: &Inline) -> Vec<Inline> {
    let (text, wrapper): (String, Option<&Inline>) = match atom {
        Inline::Text(s) => (s.clone(), None),
        Inline::Bold(x) | Inline::Italic(x) | Inline::Strike(x) => {
            let inner = split_atom_graphemes(x);
            if inner.len() <= 1 {
                return vec![atom.clone()];
            }
            return inner.into_iter().map(|i| rewrap(atom, i)).collect();
        }
        Inline::Link { text, url } => (format!("{text} ({url})"), None),
        Inline::Code(s) | Inline::Math(s) => (s.clone(), None),
        Inline::FootnoteRef(_) | Inline::LineBreak => return vec![atom.clone()],
    };
    let _ = wrapper;
    let g: Vec<&str> = text.graphemes(true).collect();
    if g.len() <= 1 {
        return vec![Inline::Text(text)];
    }
    let mid = g.len() / 2;
    vec![Inline::Text(g[..mid].concat()), Inline::Text(g[mid..].concat())]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_words_keeps_whitespace_and_cjk_stops() {
        assert_eq!(split_words("a b  c"), vec!["a ", "b  ", "c"]);
        assert_eq!(split_words("你好。世界"), vec!["你好。", "世界"]);
    }
}
