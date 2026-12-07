//! 레벨이 붙은 평평한 목록 항목 → 중첩 IR 목록.
//! (DOCX `w:ilvl`, HWPX 문단 번호 수준처럼 항목마다 깊이만 아는 포맷용)

use crate::ir::{Block, Inline, ListItem, NestedList};

pub(crate) struct FlatItem {
    pub level: usize,
    pub ordered: bool,
    pub content: Vec<Inline>,
}

/// 항목들을 중첩 목록 블록으로. 깊이는 `max_depth` 에서 잘라 그 아래는 같은 깊이로 둔다.
pub(crate) fn build_list(items: Vec<FlatItem>, max_depth: usize) -> Option<Block> {
    if items.is_empty() {
        return None;
    }
    let cap = max_depth.clamp(1, 32) - 1;
    let items: Vec<FlatItem> =
        items.into_iter().map(|mut i| {
            i.level = i.level.min(cap);
            i
        }).collect();
    let base = items.iter().map(|i| i.level).min().unwrap_or(0);
    let list = build(&items, base);
    Some(Block::List { ordered: list.ordered, items: list.items })
}

fn build(items: &[FlatItem], base: usize) -> NestedList {
    let ordered = items.iter().find(|i| i.level == base).map(|i| i.ordered).unwrap_or(items[0].ordered);
    let mut out: Vec<ListItem> = Vec::new();
    let mut i = 0;
    while i < items.len() {
        if items[i].level <= base {
            out.push(ListItem::new(items[i].content.clone()));
            i += 1;
            continue;
        }
        // 더 깊은 항목들의 연속 구간 → 직전 항목의 하위 목록.
        let start = i;
        while i < items.len() && items[i].level > base {
            i += 1;
        }
        let deeper = &items[start..i];
        let sub_base = deeper.iter().map(|d| d.level).min().unwrap_or(base + 1);
        let sub = build(deeper, sub_base);
        if out.is_empty() {
            out.push(ListItem::new(Vec::new()));
        }
        let last = out.last_mut().expect("non-empty");
        match &mut last.sublist {
            Some(existing) => existing.items.extend(sub.items),
            None => last.sublist = Some(Box::new(sub)),
        }
    }
    NestedList { ordered, items: out }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn it(level: usize, ordered: bool, t: &str) -> FlatItem {
        FlatItem { level, ordered, content: vec![Inline::text(t)] }
    }

    #[test]
    fn nests_by_level() {
        let b = build_list(vec![it(0, true, "a"), it(1, false, "a1"), it(1, false, "a2"), it(0, true, "b")], 8)
            .unwrap();
        let Block::List { ordered, items } = b else { panic!() };
        assert!(ordered);
        assert_eq!(items.len(), 2);
        let sub = items[0].sublist.as_ref().unwrap();
        assert!(!sub.ordered);
        assert_eq!(sub.items.len(), 2);
    }
}
