//! 스프레드시트 파서 (xlsx · xlsm · xls · xlsb · ods) — README §7. `calamine` 활용.
//!
//! - 시트별로 `Heading(2)` + 사용 영역 표 (첫 행이 머리행). 가장자리 빈 행·열은 잘라낸다.
//! - 날짜·시각 셀은 ISO 8601 (`2026-12-06`, `2026-01-02 03:04:05`), 부동소수는 엑셀처럼
//!   유효숫자 15자리로 표시한다 (0.1 은 날짜를 일련번호로 냈다).
//! - 병합 영역 → 표 병합 (`spans`). 숨김 시트는 `include_hidden` 이 아니면 빼고 진단을 남긴다.
//! - 셀 표시 서식(백분율, 통화, 자릿수)은 calamine 이 노출하지 않아 원래 값으로 낸다.

use std::io::{Cursor, Read};

use calamine::{Data, DataType, Reader, SheetVisible, Sheets};

use crate::error::ParseError;
use crate::ir::*;
use crate::options::ParseOptions;
use crate::registry::FormatParser;

const FMT: &str = "xlsx";

pub struct XlsxParser;

impl FormatParser for XlsxParser {
    fn supported_extensions(&self) -> &[&str] {
        &["xlsx", "xlsm", "xlsb", "xls", "ods"]
    }

    fn name(&self) -> &'static str {
        "xlsx"
    }

    fn can_parse_bytes(&self, _header: &[u8]) -> bool {
        false // ZIP(xlsx/xlsb/ods) 은 레지스트리가 판별, CFB(xls) 는 .hwp/.doc 와 같은 시그니처라 확장자로만.
    }

    fn parse(&self, input: &mut dyn Read, filename: &str) -> Result<Document, ParseError> {
        self.parse_with(input, filename, &ParseOptions::default())
    }

    fn parse_with(&self, input: &mut dyn Read, filename: &str, opts: &ParseOptions) -> Result<Document, ParseError> {
        let data = super::read_all(input, opts.limits.max_input_bytes, FMT)?;
        self.parse_owned(data, filename, opts)
    }

    fn parse_owned(&self, data: Vec<u8>, filename: &str, opts: &ParseOptions) -> Result<Document, ParseError> {
        let mut wb = open_book(data, filename)?;

        let mut doc = Document::new(DocumentMetadata::new(SourceFormat::Xlsx, filename));
        if let Ok(p) = wb.workbook_properties() {
            doc.metadata.title = p.title.filter(|s| !s.trim().is_empty());
            doc.metadata.author = p.creator.filter(|s| !s.trim().is_empty());
        }

        let sheets: Vec<(String, SheetVisible)> =
            wb.sheets_metadata().iter().map(|s| (s.name.clone(), s.visible)).collect();
        let mut hidden: Vec<String> = Vec::new();

        for (name, visible) in sheets {
            if visible != SheetVisible::Visible && !opts.include_hidden {
                hidden.push(name);
                continue;
            }
            let range = match wb.worksheet_range(&name) {
                Ok(r) => r,
                Err(e) => {
                    // 차트 시트처럼 셀이 없는 시트.
                    doc.diagnose("xlsx.sheet_skipped", format!("sheet '{name}': {e}"), None);
                    continue;
                }
            };
            let (h, w) = range.get_size();
            if h.saturating_mul(w) > opts.limits.max_sheet_cells {
                return Err(ParseError::limit(
                    FMT,
                    format!("sheet '{name}' has {h}x{w} cells > max_sheet_cells {}", opts.limits.max_sheet_cells),
                ));
            }
            let origin = range.start().unwrap_or((0, 0));
            let grid: Vec<Vec<String>> =
                range.rows().map(|row| row.iter().map(cell_to_string).collect::<Vec<_>>()).collect();
            let merges = merged_regions(&mut wb, &name);
            let Some((top, left, grid)) = trim_grid(grid) else { continue };

            let mut b = TableBuilder::new();
            let mut covered = std::collections::HashSet::new();
            let mut spans: Vec<(usize, usize, usize, usize)> = Vec::new();
            for (sr, sc, er, ec) in merges {
                // 시트 좌표 → 잘라낸 격자 좌표.
                let (Some(r0), Some(c0)) = (
                    (sr as usize).checked_sub(origin.0 as usize + top),
                    (sc as usize).checked_sub(origin.1 as usize + left),
                ) else {
                    continue;
                };
                let rows = (er - sr) as usize + 1;
                let cols = (ec - sc) as usize + 1;
                if r0 >= grid.len() || c0 >= grid[0].len() {
                    continue;
                }
                spans.push((r0, c0, rows.min(grid.len() - r0), cols.min(grid[0].len() - c0)));
                for r in r0..r0 + rows {
                    for c in c0..c0 + cols {
                        if (r, c) != (r0, c0) {
                            covered.insert((r, c));
                        }
                    }
                }
            }
            for (r, row) in grid.iter().enumerate() {
                for (c, v) in row.iter().enumerate() {
                    if covered.contains(&(r, c)) {
                        continue;
                    }
                    let (rs, cs) = spans
                        .iter()
                        .find(|s| s.0 == r && s.1 == c)
                        .map(|s| (s.2, s.3))
                        .unwrap_or((1, 1));
                    b.place(r, c, v.clone(), rs, cs);
                }
            }
            if let Some(table) = b.build() {
                doc.blocks.push(Block::Heading { level: 2, text: name });
                doc.blocks.push(Block::Table(table));
            }
        }
        if !hidden.is_empty() {
            doc.diagnose(
                "xlsx.hidden_sheets_skipped",
                format!("hidden sheet(s) not converted: {}", hidden.join(", ")),
                None,
            );
        }
        Ok(doc)
    }
}

/// 확장자로 리더를 고른다 (자동 판별은 실패 원인을 삼키므로 마지막 수단).
fn open_book(data: Vec<u8>, filename: &str) -> Result<Sheets<Cursor<Vec<u8>>>, ParseError> {
    let ext = filename.rsplit('.').next().unwrap_or("").to_ascii_lowercase();
    let c = Cursor::new(data);
    let err = |e: String| ParseError::container(FMT, format!("open: {e}"));
    Ok(match ext.as_str() {
        "xlsx" | "xlsm" => Sheets::Xlsx(calamine::Xlsx::new(c).map_err(|e| err(e.to_string()))?),
        "xlsb" => Sheets::Xlsb(calamine::Xlsb::new(c).map_err(|e| err(e.to_string()))?),
        "xls" => Sheets::Xls(calamine::Xls::new(c).map_err(|e| err(e.to_string()))?),
        "ods" => Sheets::Ods(calamine::Ods::new(c).map_err(|e| err(e.to_string()))?),
        _ => calamine::open_workbook_auto_from_rs(c).map_err(|e| err(e.to_string()))?,
    })
}

/// 병합 영역 (시작 행, 시작 열, 끝 행, 끝 열) — 시트 절대 좌표.
fn merged_regions<RS: Read + std::io::Seek>(wb: &mut Sheets<RS>, name: &str) -> Vec<(u32, u32, u32, u32)> {
    let dims = match wb {
        Sheets::Xlsx(x) => x.merge_cells_by_sheet_name(name).unwrap_or_default(),
        Sheets::Xlsb(x) => x.merge_cells_by_sheet_name(name).unwrap_or_default(),
        Sheets::Xls(x) => x.merge_cells_by_sheet_name(name).unwrap_or_default(),
        Sheets::Ods(_) => Vec::new(),
    };
    dims.into_iter().map(|d| (d.start.0, d.start.1, d.end.0, d.end.1)).collect()
}

/// 셀 값 → 표시 문자열.
fn cell_to_string(cell: &Data) -> String {
    match cell {
        Data::Empty => String::new(),
        Data::String(s) => s.clone(),
        Data::Float(f) => fmt_number(*f),
        Data::Int(i) => i.to_string(),
        Data::Bool(b) => if *b { "TRUE" } else { "FALSE" }.to_string(),
        Data::DateTime(dt) => {
            if dt.is_duration() {
                if let Some(d) = dt.as_duration() {
                    let secs = d.num_seconds();
                    let sign = if secs < 0 { "-" } else { "" };
                    let s = secs.abs();
                    return format!("{sign}{}:{:02}:{:02}", s / 3600, (s % 3600) / 60, s % 60);
                }
            }
            match cell.as_datetime() {
                Some(ndt) => {
                    if ndt.time() == chrono::NaiveTime::MIN {
                        ndt.format("%Y-%m-%d").to_string()
                    } else if ndt.date() == chrono::NaiveDate::from_ymd_opt(1899, 12, 31).unwrap_or_default()
                        || ndt.date() == chrono::NaiveDate::from_ymd_opt(1899, 12, 30).unwrap_or_default()
                    {
                        ndt.format("%H:%M:%S").to_string()
                    } else {
                        ndt.format("%Y-%m-%d %H:%M:%S").to_string()
                    }
                }
                None => fmt_number(dt.as_f64()),
            }
        }
        Data::DateTimeIso(s) | Data::DurationIso(s) => s.clone(),
        Data::Error(e) => e.to_string(),
    }
}

/// 엑셀은 유효숫자 15자리로 보여준다 (`0.1 + 0.2` → `0.3`).
fn fmt_number(f: f64) -> String {
    if !f.is_finite() {
        return f.to_string();
    }
    if f.fract() == 0.0 && f.abs() < 1e15 {
        return format!("{}", f as i64);
    }
    let s = format!("{:.14e}", f);
    s.parse::<f64>().map(|v| v.to_string()).unwrap_or_else(|_| f.to_string())
}

/// 가장자리(상/하/좌/우)의 완전 빈 행과 열을 제거. (잘린 위쪽 행 수, 왼쪽 열 수, 격자)
fn trim_grid(mut grid: Vec<Vec<String>>) -> Option<(usize, usize, Vec<Vec<String>>)> {
    let row_empty = |r: &Vec<String>| r.iter().all(|c| c.trim().is_empty());
    let mut top = 0;
    while grid.first().is_some_and(row_empty) {
        grid.remove(0);
        top += 1;
    }
    while grid.last().is_some_and(row_empty) {
        grid.pop();
    }
    if grid.is_empty() {
        return None;
    }
    let width = grid.iter().map(Vec::len).max().unwrap_or(0);
    for r in &mut grid {
        r.resize(width, String::new());
    }
    let mut left = 0;
    while left < width && grid.iter().all(|r| r[left].trim().is_empty()) {
        left += 1;
    }
    let mut right = width;
    while right > left && grid.iter().all(|r| r[right - 1].trim().is_empty()) {
        right -= 1;
    }
    let grid = grid.into_iter().map(|r| r[left..right].to_vec()).collect();
    Some((top, left, grid))
}

#[cfg(test)]
mod tests {
    use super::fmt_number;

    #[test]
    fn excel_like_numbers() {
        assert_eq!(fmt_number(0.1 + 0.2), "0.3");
        assert_eq!(fmt_number(2.0), "2");
        assert_eq!(fmt_number(1.5), "1.5");
        assert_eq!(fmt_number(-0.000123), "-0.000123");
    }
}
