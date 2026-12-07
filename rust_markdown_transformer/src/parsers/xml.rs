//! quick-xml 0.42 이벤트를 파서가 쓰기 쉬운 모양으로 정리하는 어댑터.
//!
//! - 0.38 부터 `&amp;` 같은 참조는 텍스트와 분리된 `GeneralRef` 이벤트로 온다 → 앞뒤 텍스트와 합친다.
//!   미리 정의된 5개 엔티티와 문자 참조만 푼다. DTD 의 사용자 정의 엔티티는 풀지 않는다
//!   (외부 엔티티·엔티티 폭탄을 원천 차단).
//! - 요소·속성 이름은 네임스페이스 접두사를 뗀 **로컬 이름**으로 비교한다 (`w:p`, `ns0:p` 모두 `p`).
//! - 요소 중첩 깊이가 상한을 넘으면 [`ParseError::Limit`] 를 낸다.

// 공용 도우미라 켜진 포맷 조합에 따라 일부가 쓰이지 않는다.
#![allow(dead_code)]

use quick_xml::events::Event;
use quick_xml::reader::Reader;
use quick_xml::XmlVersion;

use crate::error::ParseError;

/// 시작 태그.
#[derive(Debug, Clone)]
pub(crate) struct Tag {
    pub local: String,
    attrs: Vec<(String, String)>,
}

impl Tag {
    /// 로컬 이름으로 속성 조회 (`r:embed` → `embed`).
    pub fn attr(&self, local: &str) -> Option<&str> {
        self.attrs.iter().find(|(k, _)| local_of(k) == local).map(|(_, v)| v.as_str())
    }

    /// 접두사가 붙은 속성만 로컬 이름으로 조회 (`<p:sldId id="256" r:id="rId2">` 에서 `r:id`).
    pub fn attr_ns(&self, local: &str) -> Option<&str> {
        self.attrs.iter().find(|(k, _)| k.contains(':') && local_of(k) == local).map(|(_, v)| v.as_str())
    }

    /// 접두사까지 포함한 이름으로 속성 조회.
    #[allow(dead_code)]
    pub fn attr_q(&self, qname: &str) -> Option<&str> {
        self.attrs.iter().find(|(k, _)| k == qname).map(|(_, v)| v.as_str())
    }
}

#[derive(Debug, Clone)]
pub(crate) enum Ev {
    Start(Tag),
    Empty(Tag),
    End(String),
    Text(String),
    Eof,
}

pub(crate) struct XmlReader<'a> {
    r: Reader<&'a [u8]>,
    pending: Option<Ev>,
    depth: usize,
    max_depth: usize,
    fmt: &'static str,
}

pub(crate) fn local_of(name: &str) -> &str {
    match name.rfind(':') {
        Some(i) => &name[i + 1..],
        None => name,
    }
}

impl<'a> XmlReader<'a> {
    pub fn new(xml: &'a str, fmt: &'static str, max_depth: usize) -> Self {
        let mut r = Reader::from_str(xml);
        // 잘못 닫힌 태그는 오류로 (손상 입력을 조용히 넘기지 않는다).
        r.config_mut().check_end_names = true;
        XmlReader { r, pending: None, depth: 0, max_depth: max_depth.max(1), fmt }
    }

    fn tag(&self, e: &quick_xml::events::BytesStart) -> Tag {
        let local = local_of(e.name().as_ref()).to_string();
        let mut attrs = Vec::new();
        for a in e.attributes().flatten() {
            let key = a.key.as_ref().to_string();
            let val = a
                .normalized_value(XmlVersion::Implicit1_0)
                .map(|v| v.into_owned())
                .unwrap_or_else(|_| a.value.to_string());
            attrs.push((key, val));
        }
        Tag { local, attrs }
    }

    fn raw(&mut self) -> Result<Ev, ParseError> {
        loop {
            let ev = self.r.read_event().map_err(|e| ParseError::markup(self.fmt, e.to_string()))?;
            return Ok(match ev {
                Event::Start(e) => {
                    self.depth += 1;
                    if self.depth > self.max_depth {
                        return Err(ParseError::limit(
                            self.fmt,
                            format!("XML nesting deeper than max_nesting_depth {}", self.max_depth),
                        ));
                    }
                    Ev::Start(self.tag(&e))
                }
                Event::Empty(e) => Ev::Empty(self.tag(&e)),
                Event::End(e) => {
                    self.depth = self.depth.saturating_sub(1);
                    Ev::End(local_of(e.name().as_ref()).to_string())
                }
                Event::Text(t) => Ev::Text(t.xml10_content().into_owned()),
                Event::CData(t) => Ev::Text(t.xml10_content().into_owned()),
                Event::GeneralRef(r) => {
                    if r.is_char_ref() {
                        match r.resolve_char_ref() {
                            Ok(Some(c)) => Ev::Text(c.to_string()),
                            _ => Ev::Text(String::new()),
                        }
                    } else {
                        let name: &str = &r;
                        Ev::Text(
                            match name {
                                "amp" => "&",
                                "lt" => "<",
                                "gt" => ">",
                                "quot" => "\"",
                                "apos" => "'",
                                _ => "",
                            }
                            .to_string(),
                        )
                    }
                }
                Event::Eof => Ev::Eof,
                // 주석, 선언, PI, DOCTYPE 은 무시.
                _ => continue,
            });
        }
    }

    /// 다음 이벤트. 이어지는 텍스트 조각(텍스트·참조·CDATA)은 하나로 합친다.
    pub fn next(&mut self) -> Result<Ev, ParseError> {
        let ev = match self.pending.take() {
            Some(e) => e,
            None => self.raw()?,
        };
        if let Ev::Text(mut s) = ev {
            loop {
                match self.raw()? {
                    Ev::Text(t) => s.push_str(&t),
                    other => {
                        self.pending = Some(other);
                        break;
                    }
                }
            }
            return Ok(Ev::Text(s));
        }
        Ok(ev)
    }

    /// 방금 받은 `Start` 의 하위 트리를 끝까지 건너뛴다.
    pub fn skip_subtree(&mut self) -> Result<(), ParseError> {
        let mut depth = 1usize;
        while depth > 0 {
            match self.next()? {
                Ev::Start(_) => depth += 1,
                Ev::End(_) => depth -= 1,
                Ev::Eof => break,
                _ => {}
            }
        }
        Ok(())
    }

    /// 방금 받은 `Start` 의 하위 트리를 작은 DOM 으로 읽는다 (수식처럼 구조가 중요한 조각용).
    pub fn read_subtree(&mut self, root: Tag) -> Result<Node, ParseError> {
        let mut stack: Vec<Node> = vec![Node::new(root)];
        while let Some(_top) = stack.last() {
            match self.next()? {
                Ev::Start(t) => stack.push(Node::new(t)),
                Ev::Empty(t) => {
                    let n = Node::new(t);
                    stack.last_mut().expect("non-empty").children.push(Child::Node(n));
                }
                Ev::Text(s) => stack.last_mut().expect("non-empty").children.push(Child::Text(s)),
                Ev::End(_) => {
                    let n = stack.pop().expect("non-empty");
                    match stack.last_mut() {
                        Some(p) => p.children.push(Child::Node(n)),
                        None => return Ok(n),
                    }
                }
                Ev::Eof => break,
            }
        }
        // 닫히지 않은 채 끝났으면 쌓인 것을 접어 돌려준다.
        let mut node = stack.pop().ok_or_else(|| ParseError::markup(self.fmt, "empty subtree"))?;
        while let Some(mut p) = stack.pop() {
            p.children.push(Child::Node(node));
            node = p;
        }
        Ok(node)
    }
}

/// 작은 DOM 노드.
#[derive(Debug, Clone)]
pub(crate) struct Node {
    pub tag: Tag,
    pub children: Vec<Child>,
}

#[derive(Debug, Clone)]
pub(crate) enum Child {
    Node(Node),
    Text(String),
}

impl Node {
    fn new(tag: Tag) -> Self {
        Node { tag, children: Vec::new() }
    }

    pub fn local(&self) -> &str {
        &self.tag.local
    }

    /// 로컬 이름이 같은 첫 자식 요소.
    pub fn child(&self, local: &str) -> Option<&Node> {
        self.children.iter().find_map(|c| match c {
            Child::Node(n) if n.local() == local => Some(n),
            _ => None,
        })
    }

    pub fn nodes(&self) -> impl Iterator<Item = &Node> {
        self.children.iter().filter_map(|c| match c {
            Child::Node(n) => Some(n),
            _ => None,
        })
    }

    /// 하위의 모든 텍스트.
    pub fn text(&self) -> String {
        let mut s = String::new();
        self.collect_text(&mut s);
        s
    }

    fn collect_text(&self, out: &mut String) {
        for c in &self.children {
            match c {
                Child::Text(t) => out.push_str(t),
                Child::Node(n) => n.collect_text(out),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn merges_entity_refs_into_text() {
        let mut r = XmlReader::new("<a x=\"1 &amp; 2\">R&amp;D &#xAC00;&lt;</a>", "t", 8);
        match r.next().unwrap() {
            Ev::Start(t) => assert_eq!(t.attr("x"), Some("1 & 2")),
            e => panic!("{e:?}"),
        }
        match r.next().unwrap() {
            Ev::Text(s) => assert_eq!(s, "R&D 가<"),
            e => panic!("{e:?}"),
        }
    }

    #[test]
    fn depth_limit() {
        let xml = "<a><a><a><a></a></a></a></a>";
        let mut r = XmlReader::new(xml, "t", 3);
        let mut err = None;
        loop {
            match r.next() {
                Ok(Ev::Eof) => break,
                Ok(_) => {}
                Err(e) => {
                    err = Some(e);
                    break;
                }
            }
        }
        assert!(matches!(err, Some(ParseError::Limit { .. })));
    }
}
