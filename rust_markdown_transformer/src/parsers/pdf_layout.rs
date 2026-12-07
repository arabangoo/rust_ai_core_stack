//! PDF 레이아웃 복원 (모델 없음, 결정적).
//!
//! `pdf-extract` 의 [`OutputDev`] 콜백으로 글자별 (좌표, 크기, 유니코드)를 모은 뒤:
//!
//! 1. **줄 묶기** — 기준선 y 로 묶되 허용 오차는 `0.5 × min(줄 크기 중앙값, 글자 크기)`.
//!    0.1 은 줄의 *최대* 크기를 써서 큰 글자 하나(arXiv 여백 표식 등)가 위아래 두 줄을 한 줄로 섞었다.
//!    회전된 글자(기준선이 5° 넘게 기운 것)는 따로 모아 쪽 끝에 붙인다.
//! 2. **조각** — 한 줄 안에서 `1.2 × 글자 크기` 보다 넓은 가로 간격에서 자른다 (2단 본문, 표 칸).
//!    같은 자리에 두 번 찍힌 글자(가짜 굵게)는 하나로 친다.
//! 3. **머리글·바닥글** — 위·아래 7% 띠에서 여러 쪽에 반복되는 줄(숫자는 `#` 로 정규화)과 쪽 번호만 있는
//!    줄을 본문에서 뺀다 (`strip_page_furniture`). 뺀 내용은 진단에 남는다.
//! 4. **표** — 칸이 2개 이상인 줄이 이어지고 칸의 x 시작점이 열로 정렬되면 표 후보. 단, 모든 열이 문장형
//!    (칸 중앙값 4단어 이상)이면 2단 본문으로 보고 표가 아니다 (0.1 은 2단 본문을 표로 오인했다).
//! 5. **읽기 순서** — 쪽의 단 사이 여백(거터)을 찾고, 거터를 가로지르는 줄·표를 구분선으로 삼아 띠를 나눈다.
//!    띠마다 고전 XY-Cut 으로 단을 가른다. XY-Cut++(arXiv 2504.10258) 의 "가로지르는 블록을 먼저 가리고
//!    자른 뒤 되돌려 넣기"를 글자 좌표만으로 옮긴 것이며, 논문의 범주 라벨과 성능을 재현한다는 뜻은 아니다.
//! 6. **헤딩** — 본문보다 큰 글꼴의 1-3줄 묶음. 수준은 목차(/Outlines) → 절 번호(`1.2`, `제1장`) →
//!    같은 크기의 번호 헤딩 → 글꼴 크기 순위 순으로 정한다. 목차 제목과 똑같은 본문 크기 줄도 헤딩이 된다.
//! 7. **문단** — 세로 간격·크기 변화로 나누고, 단을 넘어가는 문장은 이어 붙인다. 줄끝 하이픈(영문 소문자
//!    사이)은 지우고, 한자·가나 사이에는 공백을 넣지 않는다.

use std::cmp::Ordering;
use std::collections::{HashMap, HashSet};
use std::panic::{catch_unwind, AssertUnwindSafe};

use pdf_extract::{output_doc_page, MediaBox, OutputDev, OutputError, Transform};

use crate::error::ParseError;
use crate::ir::{Block, Diagnostic, Inline, TableBuilder};
use crate::options::ParseOptions;

pub(crate) struct Layout {
    pub pages: Vec<Vec<Block>>,
    pub diagnostics: Vec<Diagnostic>,
}

// ── 1. 글자 수집 ─────────────────────────────────────────────

#[derive(Clone)]
struct Glyph {
    x: f64,
    y: f64,
    size: f64,
    adv: f64,
    ch: String,
}

struct RotGlyph {
    along: f64,
    perp: f64,
    size: f64,
    ch: String,
}

struct Collector {
    cur: Vec<Glyph>,
    rot: Vec<RotGlyph>,
    page_top: f64,
    page_h: f64,
    chars: usize,
    max_chars: usize,
    overflow: bool,
}

impl OutputDev for Collector {
    fn begin_page(&mut self, _n: u32, mb: &MediaBox, _art: Option<(f64, f64, f64, f64)>) -> Result<(), OutputError> {
        self.cur.clear();
        self.rot.clear();
        self.page_top = mb.ury;
        let h = (mb.ury - mb.lly).abs();
        self.page_h = if h.is_finite() && h > 1.0 { h } else { 792.0 };
        Ok(())
    }
    fn end_page(&mut self) -> Result<(), OutputError> {
        Ok(())
    }
    fn output_character(&mut self, trm: &Transform, width: f64, _sp: f64, fs: f64, ch: &str) -> Result<(), OutputError> {
        if ch.is_empty() || self.overflow {
            return Ok(());
        }
        self.chars += 1;
        if self.chars > self.max_chars {
            self.overflow = true;
            return Ok(());
        }
        let ch = if ch.trim().is_empty() { " " } else { ch };
        let sx = fs * (trm.m11 + trm.m21);
        let sy = fs * (trm.m12 + trm.m22);
        let mut size = (sx * sy).abs().sqrt();
        if !size.is_finite() || size <= 0.0 {
            size = fs.abs().max(1.0);
        }
        let mut adv = (width * size).abs();
        if !adv.is_finite() || adv <= 0.0 {
            adv = size * 0.5;
        }
        let angle = trm.m12.atan2(trm.m11);
        if angle.abs() > 0.09 {
            // 회전된 글자: 진행 방향(along)과 그 수직(perp) 좌표로 따로 모은다.
            let n = (trm.m11 * trm.m11 + trm.m12 * trm.m12).sqrt().max(1e-9);
            let (dx, dy) = (trm.m11 / n, trm.m12 / n);
            let along = trm.m31 * dx + trm.m32 * dy;
            let perp = -trm.m31 * dy + trm.m32 * dx;
            self.rot.push(RotGlyph { along, perp, size, ch: ch.to_string() });
            return Ok(());
        }
        self.cur.push(Glyph { x: trm.m31, y: self.page_top - trm.m32, size, adv, ch: ch.to_string() });
        Ok(())
    }
    fn begin_word(&mut self) -> Result<(), OutputError> {
        Ok(())
    }
    fn end_word(&mut self) -> Result<(), OutputError> {
        Ok(())
    }
    fn end_line(&mut self) -> Result<(), OutputError> {
        Ok(())
    }
}

// ── 2. 줄과 조각 ─────────────────────────────────────────────

#[derive(Clone, Debug)]
struct Seg {
    line: usize,
    x0: f64,
    y0: f64,
    x1: f64,
    y1: f64,
    size: f64,
    text: String,
}

impl Seg {
    fn cy(&self) -> f64 {
        (self.y0 + self.y1) / 2.0
    }
    fn words(&self) -> usize {
        self.text.split_whitespace().count()
    }
}

#[derive(Clone, Copy, Debug)]
struct Rect {
    x0: f64,
    y0: f64,
    x1: f64,
    y1: f64,
}

fn total(a: f64, b: f64) -> Ordering {
    a.partial_cmp(&b).unwrap_or(Ordering::Equal)
}

fn median(v: &[f64]) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    let mut s = v.to_vec();
    s.sort_by(|a, b| total(*a, *b));
    s[s.len() / 2]
}

fn round_half(x: f64) -> f64 {
    (x * 2.0).round() / 2.0
}

/// 글자 → 조각.
fn segments(mut glyphs: Vec<Glyph>) -> Vec<Seg> {
    if glyphs.is_empty() {
        return Vec::new();
    }
    glyphs.sort_by(|a, b| total(a.y, b.y).then(total(a.x, b.x)));
    let mut buckets: Vec<Vec<Glyph>> = Vec::new();
    let mut cur: Vec<Glyph> = Vec::new();
    let mut y_ref = 0.0;
    let mut sizes: Vec<f64> = Vec::new();
    for g in glyphs {
        if cur.is_empty() {
            y_ref = g.y;
            sizes = vec![g.size];
            cur.push(g);
            continue;
        }
        let ref_size = median(&sizes);
        let tol = 0.5 * ref_size.min(g.size);
        if (g.y - y_ref).abs() <= tol {
            y_ref = (y_ref * cur.len() as f64 + g.y) / (cur.len() as f64 + 1.0);
            sizes.push(g.size);
            cur.push(g);
        } else {
            buckets.push(std::mem::take(&mut cur));
            y_ref = g.y;
            sizes = vec![g.size];
            cur.push(g);
        }
    }
    if !cur.is_empty() {
        buckets.push(cur);
    }

    let mut out = Vec::new();
    for (line, mut b) in buckets.into_iter().enumerate() {
        b.sort_by(|a, c| total(a.x, c.x));
        let size = median(&b.iter().filter(|g| g.ch != " ").map(|g| g.size).collect::<Vec<_>>());
        if size <= 0.0 {
            continue;
        }
        let mut seg: Vec<&Glyph> = Vec::new();
        let mut text = String::new();
        let mut prev: Option<&Glyph> = None;
        let mut pending_space = false;
        let flush = |seg: &mut Vec<&Glyph>, text: &mut String, out: &mut Vec<Seg>| {
            let t = text.split_whitespace().collect::<Vec<_>>().join(" ");
            if !t.is_empty() && !seg.is_empty() {
                let x0 = seg.iter().map(|g| g.x).fold(f64::MAX, f64::min);
                let x1 = seg.iter().map(|g| g.x + g.adv).fold(f64::MIN, f64::max);
                let s = median(&seg.iter().map(|g| g.size).collect::<Vec<_>>());
                let y0 = seg.iter().map(|g| g.y - 0.8 * g.size).fold(f64::MAX, f64::min);
                let y1 = seg.iter().map(|g| g.y + 0.2 * g.size).fold(f64::MIN, f64::max);
                out.push(Seg { line, x0, y0, x1, y1, size: s, text: t });
            }
            seg.clear();
            text.clear();
        };
        for g in &b {
            if g.ch == " " {
                pending_space = true;
                continue;
            }
            if let Some(p) = prev {
                // 같은 자리에 두 번 찍힌 글자(가짜 굵게).
                if p.ch == g.ch && (g.x - p.x).abs() < 0.1 * size {
                    continue;
                }
                let gap = g.x - (p.x + p.adv);
                if gap > 1.2 * size {
                    flush(&mut seg, &mut text, &mut out);
                } else if (pending_space || gap > 0.15 * size) && !text.ends_with(' ') {
                    text.push(' ');
                }
            }
            pending_space = false;
            text.push_str(&g.ch);
            seg.push(g);
            prev = Some(g);
        }
        flush(&mut seg, &mut text, &mut out);
    }
    out
}

/// 회전 글자 → 줄 문자열들.
fn rotated_lines(mut rot: Vec<RotGlyph>) -> Vec<String> {
    if rot.is_empty() {
        return Vec::new();
    }
    rot.sort_by(|a, b| total(a.perp, b.perp).then(total(a.along, b.along)));
    let mut lines: Vec<Vec<RotGlyph>> = Vec::new();
    for g in rot {
        match lines.last_mut() {
            Some(l) if (l[0].perp - g.perp).abs() <= 0.5 * l[0].size.min(g.size) => l.push(g),
            _ => lines.push(vec![g]),
        }
    }
    lines
        .into_iter()
        .map(|mut l| {
            l.sort_by(|a, b| total(a.along, b.along));
            let s: String = l.iter().map(|g| g.ch.as_str()).collect();
            s.split_whitespace().collect::<Vec<_>>().join(" ")
        })
        .filter(|s| s.chars().filter(|c| c.is_alphanumeric()).count() >= 2)
        .collect()
}

// ── 3. 머리글·바닥글 ─────────────────────────────────────────

fn furniture_key(t: &str) -> String {
    t.to_lowercase()
        .chars()
        .map(|c| if c.is_ascii_digit() { '#' } else { c })
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

fn is_page_number(t: &str) -> bool {
    let s: String = t.to_lowercase().chars().filter(|c| !c.is_whitespace()).collect();
    let s = s.trim_matches(|c: char| matches!(c, '-' | '–' | '—' | '|' | '(' | ')' | '[' | ']' | '.'));
    if s.is_empty() {
        return false;
    }
    if s.chars().all(|c| c.is_ascii_digit()) && s.len() <= 5 {
        return true;
    }
    let s2 = s.strip_prefix("page").or_else(|| s.strip_prefix("p.")).unwrap_or(s);
    let parts: Vec<&str> = s2.split(['/', '|']).flat_map(|p| p.split("of")).collect();
    if !parts.is_empty() && parts.len() <= 2 && parts.iter().all(|p| !p.is_empty() && p.len() <= 5 && p.chars().all(|c| c.is_ascii_digit())) {
        return true;
    }
    if s.len() <= 6 && s.chars().all(|c| matches!(c, 'i' | 'v' | 'x' | 'l')) {
        return true;
    }
    // "- 3 -" 류, "3 쪽"
    let digits: String = s.chars().filter(|c| c.is_ascii_digit()).collect();
    !digits.is_empty() && digits.len() <= 4 && s.chars().all(|c| c.is_ascii_digit() || c == '쪽' || c == '면')
}

// ── 4. 표 ────────────────────────────────────────────────────

#[derive(Clone)]
struct Row {
    segs: Vec<usize>, // 페이지 조각 배열의 인덱스
    y0: f64,
    y1: f64,
    size: f64,
}

struct TableRegion {
    cells: Vec<Vec<usize>>, // 행별 조각 인덱스
    rect: Rect,
    cols: Vec<f64>,
}

fn make_row(v: Vec<usize>, segs: &[Seg]) -> Row {
    let y0 = v.iter().map(|&i| segs[i].y0).fold(f64::MAX, f64::min);
    let y1 = v.iter().map(|&i| segs[i].y1).fold(f64::MIN, f64::max);
    let size = median(&v.iter().map(|&i| segs[i].size).collect::<Vec<_>>());
    Row { segs: v, y0, y1, size }
}

fn build_rows(segs: &[Seg]) -> Vec<Row> {
    let mut by_line: Vec<(usize, Vec<usize>)> = Vec::new();
    for (i, s) in segs.iter().enumerate() {
        match by_line.iter_mut().find(|(l, _)| *l == s.line) {
            Some((_, v)) => v.push(i),
            None => by_line.push((s.line, vec![i])),
        }
    }
    let mut rows: Vec<Row> = by_line
        .into_iter()
        .map(|(_, mut v)| {
            v.sort_by(|a, b| total(segs[*a].x0, segs[*b].x0));
            make_row(v, segs)
        })
        .collect();
    rows.sort_by(|a, b| total(a.y0, b.y0));
    rows
}

/// 표 영역 찾기. 후보 영역에 문장형 열(본문 단)이 섞여 있으면 그 열을 떼어 본문으로 돌려보내고
/// 남은 칸으로 한 번 더 판정한다 (표 옆에 본문 단이 붙은 2단 문서).
fn find_tables(rows: &[Row], segs: &[Seg]) -> Vec<TableRegion> {
    detect_tables(rows, segs, true)
}

fn detect_tables(rows: &[Row], segs: &[Seg], allow_strip: bool) -> Vec<TableRegion> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < rows.len() {
        if rows[i].segs.len() < 2 {
            i += 1;
            continue;
        }
        let start = i;
        let mut j = i + 1;
        while j < rows.len() && rows[j].segs.len() >= 2 && (rows[j].y0 - rows[j - 1].y1) < 1.5 * rows[j].size {
            j += 1;
        }
        if j - start < 2 {
            i += 1;
            continue;
        }
        let run = &rows[start..j];
        let Some(cols) = infer_columns(run, segs) else {
            i += 1;
            continue;
        };
        let prose = prose_columns(run, segs, &cols);
        if !prose.iter().any(|p| *p) {
            let cells: Vec<Vec<usize>> = run.iter().map(|r| r.segs.clone()).collect();
            if cells.iter().map(Vec::len).sum::<usize>() >= 4 {
                out.push(region(cells, cols, segs));
            }
        } else if allow_strip && prose.iter().any(|p| !*p) {
            let filtered: Vec<Row> = run
                .iter()
                .map(|r| {
                    let keep: Vec<usize> =
                        r.segs.iter().copied().filter(|&k| !prose[nearest(&cols, segs[k].x0)]).collect();
                    if keep.is_empty() {
                        Row { segs: Vec::new(), y0: r.y0, y1: r.y1, size: r.size }
                    } else {
                        make_row(keep, segs)
                    }
                })
                .collect();
            out.extend(detect_tables(&filtered, segs, false));
        }
        i = j;
    }
    out
}

fn region(cells: Vec<Vec<usize>>, cols: Vec<f64>, segs: &[Seg]) -> TableRegion {
    let all: Vec<usize> = cells.iter().flatten().copied().collect();
    let rect = Rect {
        x0: all.iter().map(|&k| segs[k].x0).fold(f64::MAX, f64::min),
        y0: all.iter().map(|&k| segs[k].y0).fold(f64::MAX, f64::min),
        x1: all.iter().map(|&k| segs[k].x1).fold(f64::MIN, f64::max),
        y1: all.iter().map(|&k| segs[k].y1).fold(f64::MIN, f64::max),
    };
    TableRegion { cells, rect, cols }
}

/// 모든 칸이 한 열에 깔끔히 매핑되면 열 중심들.
fn infer_columns(rows: &[Row], segs: &[Seg]) -> Option<Vec<f64>> {
    let tol = 1.5 * median(&rows.iter().map(|r| r.size).collect::<Vec<_>>());
    let mut xs: Vec<f64> = rows.iter().flat_map(|r| r.segs.iter().map(|&i| segs[i].x0)).collect();
    if xs.is_empty() {
        return None;
    }
    xs.sort_by(|a, b| total(*a, *b));
    let mut cols: Vec<f64> = Vec::new();
    let mut group = vec![xs[0]];
    for &x in &xs[1..] {
        if x - group[group.len() - 1] <= tol {
            group.push(x);
        } else {
            cols.push(group.iter().sum::<f64>() / group.len() as f64);
            group = vec![x];
        }
    }
    cols.push(group.iter().sum::<f64>() / group.len() as f64);
    if cols.len() < 2 {
        return None;
    }
    for r in rows {
        let mut used = vec![false; cols.len()];
        for &i in &r.segs {
            let k = nearest(&cols, segs[i].x0);
            if (cols[k] - segs[i].x0).abs() > tol || used[k] {
                return None;
            }
            used[k] = true;
        }
    }
    Some(cols)
}

/// 열마다 문장형인지: 칸 단어 수 중앙값 4 이상이고 숫자 위주 칸이 30% 미만이면 본문 단이다.
fn prose_columns(rows: &[Row], segs: &[Seg], cols: &[f64]) -> Vec<bool> {
    let mut words: Vec<Vec<f64>> = vec![Vec::new(); cols.len()];
    let mut numeric = vec![0usize; cols.len()];
    for r in rows {
        for &i in &r.segs {
            let k = nearest(cols, segs[i].x0);
            words[k].push(segs[i].words() as f64);
            let t = &segs[i].text;
            let digits = t.chars().filter(|c| c.is_ascii_digit()).count();
            if digits * 2 >= t.chars().filter(|c| !c.is_whitespace()).count().max(1) {
                numeric[k] += 1;
            }
        }
    }
    words
        .iter()
        .zip(numeric.iter())
        .map(|(w, &n)| !w.is_empty() && median(w) >= 4.0 && (n as f64) < 0.3 * w.len() as f64)
        .collect()
}

fn nearest(cols: &[f64], x: f64) -> usize {
    let mut best = 0;
    let mut bd = f64::MAX;
    for (k, &c) in cols.iter().enumerate() {
        let d = (c - x).abs();
        if d < bd {
            bd = d;
            best = k;
        }
    }
    best
}

fn build_table(region: &TableRegion, segs: &[Seg]) -> Option<crate::ir::Table> {
    let mut b = TableBuilder::new();
    for (ri, row) in region.cells.iter().enumerate() {
        let mut cells = vec![String::new(); region.cols.len()];
        for &i in row {
            let k = nearest(&region.cols, segs[i].x0);
            if !cells[k].is_empty() {
                cells[k].push(' ');
            }
            cells[k].push_str(&segs[i].text);
        }
        for (c, t) in cells.into_iter().enumerate() {
            b.place(ri, c, t, 1, 1);
        }
    }
    let mut t = b.build()?;
    // 전부 빈 열은 지운다 (가려진 정렬 자리).
    let w = t.width();
    let keep: Vec<usize> = (0..w)
        .filter(|&c| {
            std::iter::once(&t.headers)
                .chain(t.rows.iter())
                .any(|r| r.get(c).is_some_and(|v| !v.trim().is_empty()))
        })
        .collect();
    if keep.len() < 2 {
        return None;
    }
    fn pick(r: &[String], keep: &[usize]) -> Vec<String> {
        keep.iter().map(|&c| r.get(c).cloned().unwrap_or_default()).collect()
    }
    t.headers = pick(&t.headers, &keep);
    t.rows = t.rows.iter().map(|r| pick(r, &keep)).collect();
    Some(t)
}

// ── 5. 읽기 순서 ─────────────────────────────────────────────

#[derive(Clone)]
enum Item {
    Seg(usize),
    Table(usize),
}

/// 쪽 안의 단 사이 여백들 (x 구간). x 축 덮임 히스토그램에서 덮는 조각이 적은(좁은 조각의 10% 이하)
/// 세로 띠를 찾는다. 제목·그림 눈금·전폭 표 칸 몇 개가 걸쳐도 단은 단이다. 1단 문서는 대부분의 줄이
/// 가운데를 가로지르므로 "가로지르는 조각 30% 미만" 조건에서 걸러진다.
fn find_gutters(segs: &[Seg], idx: &[usize], body: f64) -> Vec<(f64, f64)> {
    if idx.len() < 6 {
        return Vec::new();
    }
    let x0 = idx.iter().map(|&i| segs[i].x0).fold(f64::MAX, f64::min).floor();
    let x1 = idx.iter().map(|&i| segs[i].x1).fold(f64::MIN, f64::max).ceil();
    let w = x1 - x0;
    if w.partial_cmp(&0.0) != Some(Ordering::Greater) || w > 20_000.0 {
        return Vec::new();
    }
    let narrow: Vec<usize> = idx.iter().copied().filter(|&i| segs[i].x1 - segs[i].x0 <= 0.55 * w).collect();
    let n = w as usize + 2;
    let mut diff = vec![0i64; n + 1];
    for &i in &narrow {
        let a = ((segs[i].x0 - x0).max(0.0) as usize).min(n);
        let b = ((segs[i].x1 - x0).max(0.0).ceil() as usize).min(n);
        diff[a] += 1;
        diff[b] -= 1;
    }
    let tol = ((narrow.len() as f64) * 0.10).ceil().max(2.0) as i64;
    let lo = (0.15 * w) as usize;
    let hi = (0.85 * w) as usize;
    let mut runs: Vec<(usize, usize)> = Vec::new();
    let mut cover = 0i64;
    let mut start: Option<usize> = None;
    for (k, d) in diff.iter().enumerate().take(n) {
        cover += d;
        let free = cover <= tol && k >= lo && k <= hi;
        match (free, start) {
            (true, None) => start = Some(k),
            (false, Some(s)) => {
                runs.push((s, k));
                start = None;
            }
            _ => {}
        }
    }
    if let Some(s) = start {
        runs.push((s, hi));
    }
    let mut gutters: Vec<(f64, f64)> = Vec::new();
    for (s, e) in runs {
        let (a, b) = (x0 + s as f64, x0 + e as f64);
        if b - a < 1.0 * body {
            continue;
        }
        let left = narrow.iter().filter(|&&i| segs[i].x1 <= a + 1.0).count();
        let right = narrow.iter().filter(|&&i| segs[i].x0 >= b - 1.0).count();
        let crossing = idx.iter().filter(|&&i| segs[i].x0 < a && segs[i].x1 > b).count();
        if left >= 3 && right >= 3 && (crossing as f64) < 0.3 * idx.len() as f64 {
            gutters.push((a, b));
        }
    }
    gutters
}

fn crosses(r: &Rect, gutters: &[(f64, f64)]) -> bool {
    gutters.iter().any(|&(a, b)| r.x0 < a && r.x1 > b)
}

/// 띠 안 순서: 거터가 있으면 거터로 단을 나눠 왼쪽 단부터, 단 안은 위→아래.
/// 거터가 없으면 고전 XY-Cut.
fn order_band(items: &[(Rect, Item)], gutters: &[(f64, f64)], body: f64, out: &mut Vec<Item>) {
    if gutters.is_empty() {
        xy_cut(items, body, out);
        return;
    }
    let mut cols: Vec<Vec<(Rect, Item)>> = vec![Vec::new(); gutters.len() + 1];
    for it in items {
        let cx = (it.0.x0 + it.0.x1) / 2.0;
        let k = gutters.iter().filter(|g| (g.0 + g.1) / 2.0 < cx).count();
        cols[k].push(it.clone());
    }
    for c in cols {
        let mut v = c;
        v.sort_by(|a, b| total(a.0.y0, b.0.y0).then(total(a.0.x0, b.0.x0)));
        out.extend(v.into_iter().map(|(_, it)| it));
    }
}

/// 고전 XY-Cut: 세로 여백이 있으면 좌우로 나눠 재귀, 없으면 위→아래(같은 높이면 왼→오).
fn xy_cut(items: &[(Rect, Item)], min_gap: f64, out: &mut Vec<Item>) {
    if items.len() <= 1 {
        out.extend(items.iter().map(|(_, it)| it.clone()));
        return;
    }
    let mut iv: Vec<(f64, f64)> = items.iter().map(|(r, _)| (r.x0, r.x1)).collect();
    iv.sort_by(|a, b| total(a.0, b.0));
    let mut end = iv[0].1;
    let mut best = (0.0, f64::NAN);
    for &(s, e) in &iv[1..] {
        let gap = s - end;
        if gap > best.0 {
            best = (gap, end + gap / 2.0);
        }
        end = end.max(e);
    }
    if best.0 >= min_gap && best.1.is_finite() {
        let split = best.1;
        let (l, r): (Vec<_>, Vec<_>) = items.iter().cloned().partition(|(rc, _)| (rc.x0 + rc.x1) / 2.0 < split);
        if !l.is_empty() && !r.is_empty() {
            xy_cut(&l, min_gap, out);
            xy_cut(&r, min_gap, out);
            return;
        }
    }
    let mut v = items.to_vec();
    v.sort_by(|a, b| total(a.0.y0, b.0.y0).then(total(a.0.x0, b.0.x0)));
    out.extend(v.into_iter().map(|(_, it)| it));
}

// ── 6. 헤딩 ──────────────────────────────────────────────────

fn norm_title(t: &str) -> String {
    let t = strip_numbering(t);
    t.to_lowercase().chars().filter(|c| c.is_alphanumeric()).collect()
}

fn strip_numbering(t: &str) -> &str {
    let t = t.trim();
    let mut end = 0;
    let b = t.as_bytes();
    while end < b.len() && (b[end].is_ascii_digit() || b[end] == b'.') {
        end += 1;
    }
    if end > 0 && end < b.len() && b[end] == b' ' {
        return t[end..].trim();
    }
    t
}

/// 절 번호의 깊이: `1` → 1, `1.2` → 2, `1.2.3.` → 3, `IV.` → 1, `제1장` → 1, `제2절` → 2.
fn numbering_depth(t: &str) -> Option<usize> {
    let t = t.trim();
    let first: &str = t.split_whitespace().next()?;
    if t.split_whitespace().count() < 2 {
        return None;
    }
    let f = first.trim_end_matches('.');
    if !f.is_empty() && f.split('.').all(|p| !p.is_empty() && p.len() <= 3 && p.chars().all(|c| c.is_ascii_digit())) {
        let d = f.split('.').count();
        if d <= 6 && !f.starts_with('0') {
            return Some(d);
        }
    }
    if first.ends_with('.') && first.len() <= 6 && f.chars().all(|c| matches!(c, 'I' | 'V' | 'X')) && !f.is_empty() {
        return Some(1);
    }
    if let Some(rest) = t.strip_prefix('제') {
        let rest = rest.trim_start();
        let n: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
        if !n.is_empty() {
            let after = rest[n.len()..].trim_start();
            if after.starts_with('장') || after.starts_with('편') {
                return Some(1);
            }
            if after.starts_with('절') {
                return Some(2);
            }
        }
    }
    None
}

// ── 7. 문단 ──────────────────────────────────────────────────

fn is_ideograph(c: char) -> bool {
    matches!(c as u32, 0x3040..=0x30FF | 0x3400..=0x4DBF | 0x4E00..=0x9FFF | 0xF900..=0xFAFF | 0x3000..=0x303F | 0xFF00..=0xFFEF)
}

fn join_line(acc: &mut String, next: &str) {
    if acc.is_empty() {
        acc.push_str(next);
        return;
    }
    let mut it = acc.chars().rev();
    let last = it.next();
    let before = it.next();
    let first = next.chars().next();
    if last == Some('-')
        && before.is_some_and(|c| c.is_ascii_lowercase())
        && first.is_some_and(|c| c.is_ascii_lowercase())
    {
        acc.pop();
        acc.push_str(next);
        return;
    }
    if last.is_some_and(is_ideograph) && first.is_some_and(is_ideograph) {
        acc.push_str(next);
        return;
    }
    acc.push(' ');
    acc.push_str(next);
}

fn ends_sentence(t: &str) -> bool {
    t.trim_end().ends_with(['.', '!', '?', ':', '。', '다', ')'])
}

// ── 전체 ─────────────────────────────────────────────────────

struct PageData {
    segs: Vec<Seg>,
    rot: Vec<String>,
    h: f64,
    ok: bool,
}

pub(crate) fn extract(doc: &lopdf::Document, opts: &ParseOptions, toc: &[(String, usize)]) -> Result<Layout, ParseError> {
    let mut diags: Vec<Diagnostic> = Vec::new();
    let mut col = Collector {
        cur: Vec::new(),
        rot: Vec::new(),
        page_top: 0.0,
        page_h: 792.0,
        chars: 0,
        max_chars: opts.limits.max_pdf_chars,
        overflow: false,
    };
    let mut pages: Vec<PageData> = Vec::new();
    let page_nums: Vec<u32> = doc.get_pages().keys().copied().collect();
    for (pi, num) in page_nums.iter().enumerate() {
        col.cur.clear();
        col.rot.clear();
        let r = catch_unwind(AssertUnwindSafe(|| output_doc_page(doc, &mut col, *num)));
        if col.overflow {
            return Err(ParseError::limit("pdf", format!("more than max_pdf_chars {} characters", opts.limits.max_pdf_chars)));
        }
        let ok = matches!(r, Ok(Ok(())));
        if !ok {
            diags.push(Diagnostic { code: "pdf.page_failed".into(), message: "text extraction failed on this page".into(), page: Some(pi + 1) });
            pages.push(PageData { segs: Vec::new(), rot: Vec::new(), h: col.page_h, ok: false });
            continue;
        }
        let glyphs = std::mem::take(&mut col.cur);
        let rot = rotated_lines(std::mem::take(&mut col.rot));
        let segs = segments(glyphs);
        pages.push(PageData { segs, rot, h: col.page_h, ok: true });
    }

    // 텍스트 없는 쪽.
    let empty: Vec<usize> = pages.iter().enumerate().filter(|(_, p)| p.ok && p.segs.is_empty()).map(|(i, _)| i + 1).collect();
    if !empty.is_empty() {
        let msg = if empty.len() == pages.len() {
            "no text layer on any page (scanned PDF?) — run OCR to get text".to_string()
        } else {
            format!("no text layer on page(s) {:?} — those pages may need OCR", empty)
        };
        diags.push(Diagnostic { code: "pdf.no_text".into(), message: msg, page: None });
    }

    // 3. 머리글·바닥글.
    if opts.strip_page_furniture {
        strip_furniture(&mut pages, &mut diags);
    }

    // 본문 크기: 글자 수로 가중한 최빈 크기.
    let mut hist: HashMap<i64, usize> = HashMap::new();
    for p in &pages {
        for s in &p.segs {
            *hist.entry((round_half(s.size) * 2.0) as i64).or_default() += s.text.chars().count();
        }
    }
    let body = hist
        .iter()
        .max_by(|a, b| a.1.cmp(b.1).then(b.0.cmp(a.0)))
        .map(|(k, _)| *k as f64 / 2.0)
        .unwrap_or(10.0)
        .max(1.0);

    // 5. 쪽별 읽기 순서.
    struct PageOrder {
        order: Vec<Item>,
        tables: Vec<crate::ir::Table>,
    }
    let mut orders: Vec<PageOrder> = Vec::new();
    for p in &pages {
        let segs = &p.segs;
        let rows = build_rows(segs);
        let regions = find_tables(&rows, segs);
        let mut in_table: HashSet<usize> = HashSet::new();
        let mut tables = Vec::new();
        let mut table_rects = Vec::new();
        for reg in &regions {
            if let Some(t) = build_table(reg, segs) {
                in_table.extend(reg.cells.iter().flatten().copied());
                table_rects.push(reg.rect);
                tables.push(t);
            }
        }
        let free: Vec<usize> = (0..segs.len()).filter(|i| !in_table.contains(i)).collect();
        let gutters = find_gutters(segs, &free, body);

        let mut separators: Vec<(Rect, Item)> = Vec::new();
        let mut items: Vec<(Rect, Item)> = Vec::new();
        for &i in &free {
            let s = &segs[i];
            let r = Rect { x0: s.x0, y0: s.y0, x1: s.x1, y1: s.y1 };
            if crosses(&r, &gutters) {
                separators.push((r, Item::Seg(i)));
            } else {
                items.push((r, Item::Seg(i)));
            }
        }
        for (k, r) in table_rects.iter().enumerate() {
            if gutters.is_empty() || crosses(r, &gutters) {
                separators.push((*r, Item::Table(k)));
            } else {
                items.push((*r, Item::Table(k)));
            }
        }
        separators.sort_by(|a, b| total(a.0.y0, b.0.y0));
        let mut bands: Vec<Vec<(Rect, Item)>> = vec![Vec::new(); separators.len() + 1];
        for it in items {
            let cy = (it.0.y0 + it.0.y1) / 2.0;
            let b = separators.iter().filter(|s| (s.0.y0 + s.0.y1) / 2.0 < cy).count();
            bands[b].push(it);
        }
        let mut order = Vec::new();
        for (b, band) in bands.iter().enumerate() {
            order_band(band, &gutters, body, &mut order);
            if let Some(s) = separators.get(b) {
                order.push(s.1.clone());
            }
        }
        orders.push(PageOrder { order, tables });
    }

    // 6. 헤딩 묶음 (읽기 순서상 이웃한 큰 글꼴 줄).
    #[derive(Clone)]
    struct Group {
        page: usize,
        segs: Vec<usize>,
        size: f64,
        text: String,
    }
    let toc_map: HashMap<String, usize> = toc.iter().map(|(t, l)| (norm_title(t), *l)).filter(|(k, _)| !k.is_empty()).collect();
    let is_candidate = |s: &Seg| {
        round_half(s.size) > body * 1.12 && s.text.chars().filter(|c| c.is_alphabetic()).count() >= 2 && s.text.len() <= 300
    };
    let mut groups: Vec<Group> = Vec::new();
    for (pi, po) in orders.iter().enumerate() {
        let segs = &pages[pi].segs;
        let mut cur: Option<Group> = None;
        for it in &po.order {
            let Item::Seg(i) = it else {
                if let Some(g) = cur.take() {
                    groups.push(g);
                }
                continue;
            };
            let s = &segs[*i];
            let toc_hit = toc_map.contains_key(&norm_title(&s.text)) && s.words() <= 15;
            // 같은 줄에 같은 크기 조각이 또 있으면(저자 목록, 큰 글씨 표 머리) 헤딩이 아니다.
            let crowded = segs.iter().enumerate().any(|(k, o)| k != *i && o.line == s.line && (o.size - s.size).abs() <= 0.6);
            if (is_candidate(s) && !crowded) || toc_hit {
                if let Some(g) = cur.as_mut() {
                    let last = &segs[*g.segs.last().expect("non-empty")];
                    let close = (s.y0 - last.y1) <= 1.2 * s.size && (s.y0 - last.y1) > -0.5 * s.size;
                    if close && (s.size - g.size).abs() <= 0.6 && !toc_hit {
                        g.segs.push(*i);
                        join_line(&mut g.text, &s.text);
                        continue;
                    }
                    groups.push(cur.take().expect("some"));
                }
                cur = Some(Group { page: pi, segs: vec![*i], size: s.size, text: s.text.clone() });
            } else if let Some(g) = cur.take() {
                groups.push(g);
            }
        }
        if let Some(g) = cur.take() {
            groups.push(g);
        }
    }
    // 큰 글씨 문단(3줄 넘음, 30단어 넘음, 마침표로 끝나는 긴 문장)은 헤딩이 아니다.
    groups.retain(|g| {
        let toc_hit = toc_map.contains_key(&norm_title(&g.text));
        let words = g.text.split_whitespace().count();
        // 마침표로 끝나는 긴 묶음은 큰 글씨 문장(안내문, 요약)이다.
        let sentence = g.text.trim_end().ends_with('.') && words > 10;
        toc_hit || (g.segs.len() <= 3 && words <= 30 && !sentence)
    });

    // 수준 정하기.
    let max_size = groups.iter().map(|g| g.size).fold(0.0, f64::max);
    let numbered_sizes: Vec<(f64, usize)> =
        groups.iter().filter_map(|g| numbering_depth(&g.text).map(|d| (g.size, d))).collect();
    let max_numbered = numbered_sizes.iter().map(|(s, _)| *s).fold(0.0, f64::max);
    let title_idx = groups
        .iter()
        .position(|g| g.page == 0 && (g.size - max_size).abs() < 0.25 && !toc_map.contains_key(&norm_title(&g.text)))
        .filter(|_| numbered_sizes.is_empty() || max_size > max_numbered + 0.25 || !toc_map.is_empty());
    let offset = usize::from(title_idx.is_some());
    let mut size_level: Vec<(f64, usize)> = Vec::new();
    for (s, d) in &numbered_sizes {
        match size_level.iter_mut().find(|(x, _)| (x - s).abs() <= 0.5) {
            Some(e) => e.1 = e.1.min(*d),
            None => size_level.push((*s, *d)),
        }
    }
    let mut tiers: Vec<f64> = Vec::new();
    for (gi, g) in groups.iter().enumerate() {
        if Some(gi) == title_idx || numbering_depth(&g.text).is_some() || toc_map.contains_key(&norm_title(&g.text)) {
            continue;
        }
        if size_level.iter().any(|(x, _)| (x - g.size).abs() <= 0.5) {
            continue;
        }
        let r = round_half(g.size);
        if !tiers.iter().any(|t| (t - r).abs() < 0.01) {
            tiers.push(r);
        }
    }
    tiers.sort_by(|a, b| total(*b, *a));
    let base_after_numbered = size_level.iter().map(|(_, d)| *d).max().unwrap_or(0);
    let mut seg_heading: HashMap<(usize, usize), (usize, u8, String)> = HashMap::new(); // (page, first seg) → (len, level, text)
    let mut grouped: HashSet<(usize, usize)> = HashSet::new();
    for (gi, g) in groups.iter().enumerate() {
        let level = if Some(gi) == title_idx {
            1
        } else if let Some(l) = toc_map.get(&norm_title(&g.text)) {
            l + offset
        } else if let Some(d) = numbering_depth(&g.text) {
            d + offset
        } else if let Some((_, d)) = size_level.iter().find(|(x, _)| (x - g.size).abs() <= 0.5) {
            d + offset
        } else if numbered_sizes.is_empty() {
            // 번호 헤딩이 없으면 글꼴 크기 순위.
            let rank = tiers.iter().position(|t| (t - round_half(g.size)).abs() < 0.01).unwrap_or(0);
            offset + rank + 1
        } else if g.size > max_numbered {
            // 번호 절보다 큰 글씨(요약, 참고문헌 제목 등) → 최상위 절과 같은 수준.
            offset + 1
        } else {
            // 번호 절보다 작은 글씨 → 가장 깊은 번호 수준 바로 아래.
            offset + base_after_numbered + 1
        };
        let level = level.clamp(1, 6) as u8;
        seg_heading.insert((g.page, g.segs[0]), (g.segs.len(), level, g.text.clone()));
        for &s in &g.segs {
            grouped.insert((g.page, s));
        }
    }

    // 7. 블록 조립.
    let mut out_pages: Vec<Vec<Block>> = Vec::new();
    for (pi, po) in orders.iter().enumerate() {
        let segs = &pages[pi].segs;
        let mut blocks: Vec<Block> = Vec::new();
        let mut para = String::new();
        let mut prev: Option<&Seg> = None;
        let flush = |para: &mut String, blocks: &mut Vec<Block>| {
            let t = para.split_whitespace().collect::<Vec<_>>().join(" ");
            if !t.is_empty() {
                blocks.push(Block::Paragraph(vec![Inline::Text(t)]));
            }
            para.clear();
        };
        for it in &po.order {
            match it {
                Item::Table(k) => {
                    flush(&mut para, &mut blocks);
                    prev = None;
                    if let Some(t) = po.tables.get(*k) {
                        blocks.push(Block::Table(t.clone()));
                    }
                }
                Item::Seg(i) => {
                    let s = &segs[*i];
                    if let Some((_, level, text)) = seg_heading.get(&(pi, *i)) {
                        flush(&mut para, &mut blocks);
                        blocks.push(Block::Heading { level: *level, text: text.clone() });
                        prev = None;
                        continue;
                    }
                    if grouped.contains(&(pi, *i)) {
                        continue; // 헤딩 묶음의 뒷줄.
                    }
                    if let Some(p) = prev {
                        let same_line = s.y0 < p.y1 - 0.3 * p.size && s.y1 > p.y0 + 0.3 * p.size && s.x0 >= p.x1 - p.size;
                        if same_line {
                            para.push(' ');
                            para.push_str(&s.text);
                            prev = Some(s);
                            continue;
                        }
                        let gap = s.y0 - p.y1;
                        let size_change = (s.size - p.size).abs() > 0.25 * p.size;
                        let column_jump = s.y0 < p.y0 - p.size;
                        let continues = !ends_sentence(&p.text) && s.text.chars().next().is_some_and(|c| c.is_lowercase());
                        let new_para = size_change
                            || (column_jump && !continues)
                            || (!column_jump && gap > 0.7 * s.size.max(p.size));
                        if new_para {
                            flush(&mut para, &mut blocks);
                        }
                    }
                    join_line(&mut para, &s.text);
                    prev = Some(s);
                }
            }
        }
        flush(&mut para, &mut blocks);
        for r in &pages[pi].rot {
            blocks.push(Block::Paragraph(vec![Inline::Text(r.clone())]));
        }
        out_pages.push(blocks);
    }

    Ok(Layout { pages: out_pages, diagnostics: diags })
}

fn strip_furniture(pages: &mut [PageData], diags: &mut Vec<Diagnostic>) {
    let n = pages.len();
    let in_band = |s: &Seg, h: f64| {
        let cy = s.cy();
        cy < 0.07 * h || cy > 0.93 * h
    };
    let mut counts: HashMap<String, HashSet<usize>> = HashMap::new();
    for (pi, p) in pages.iter().enumerate() {
        for s in &p.segs {
            if in_band(s, p.h) {
                counts.entry(furniture_key(&s.text)).or_default().insert(pi);
            }
        }
    }
    let need = ((n as f64) * 0.4).ceil().max(2.0) as usize;
    let repeated: HashSet<String> =
        counts.into_iter().filter(|(k, v)| n >= 2 && v.len() >= need && !k.is_empty()).map(|(k, _)| k).collect();
    let mut removed = 0usize;
    let mut samples: Vec<String> = Vec::new();
    for p in pages.iter_mut() {
        let h = p.h;
        p.segs.retain(|s| {
            let drop = in_band(s, h) && (repeated.contains(&furniture_key(&s.text)) || is_page_number(&s.text));
            if drop {
                removed += 1;
                if samples.len() < 3 && !samples.contains(&s.text) {
                    samples.push(s.text.clone());
                }
            }
            !drop
        });
    }
    if removed > 0 {
        diags.push(Diagnostic {
            code: "pdf.furniture_removed".into(),
            message: format!("{removed} running header/footer or page-number line(s) removed, e.g. {:?}", samples),
            page: None,
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbering() {
        assert_eq!(numbering_depth("1 Introduction"), Some(1));
        assert_eq!(numbering_depth("3.2 Residual Learning"), Some(2));
        assert_eq!(numbering_depth("IV. Results"), Some(1));
        assert_eq!(numbering_depth("제2장 총칙"), Some(1));
        assert_eq!(numbering_depth("2026"), None);
        assert_eq!(numbering_depth("0.5 of the data"), None);
    }

    #[test]
    fn page_numbers() {
        assert!(is_page_number("12"));
        assert!(is_page_number("- 3 -"));
        assert!(is_page_number("Page 3 of 10"));
        assert!(is_page_number("iv"));
        assert!(!is_page_number("Introduction"));
    }

    #[test]
    fn line_joining() {
        let mut a = String::from("learn-");
        join_line(&mut a, "ing works");
        assert_eq!(a, "learning works");
        let mut b = String::from("中文");
        join_line(&mut b, "文本");
        assert_eq!(b, "中文文本");
        let mut c = String::from("state-of-the-");
        join_line(&mut c, "Art");
        assert_eq!(c, "state-of-the- Art");
    }
}
