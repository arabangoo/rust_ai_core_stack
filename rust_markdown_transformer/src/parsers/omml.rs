//! OMML(Office Math Markup Language, `m:oMath`) → LaTeX.
//!
//! ECMA-376 Part 1 §22.1 의 요소 이름을 따른 clean-room 변환이다. 다루는 것: 분수 `f`, 위·아래 첨자
//! `sSup`/`sSub`/`sSubSup`/`sPre`, 근호 `rad`, 괄호 `d`, 큰 연산자 `nary`, 함수 `func`, 악센트 `acc`,
//! 위·아래 선 `bar`, 극한 `limLow`/`limUpp`, 행렬 `m`, 수식 배열 `eqArr`. 모르는 요소는 하위 글자를
//! 그대로 이어 붙인다 (내용은 잃지 않는다).

use super::xml::Node;

/// `m:oMath` 또는 `m:oMathPara` 노드 → LaTeX.
pub(crate) fn to_latex(node: &Node) -> String {
    let s = conv(node);
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn children(n: &Node) -> String {
    n.nodes().map(conv).collect::<Vec<_>>().join("")
}

fn part(n: &Node, name: &str) -> String {
    n.child(name).map(children).unwrap_or_default()
}

fn prop<'a>(n: &'a Node, pr: &str, key: &str) -> Option<&'a str> {
    n.child(pr)?.child(key)?.tag.attr("val")
}

fn group(s: &str) -> String {
    format!("{{{}}}", s.trim())
}

fn conv(n: &Node) -> String {
    match n.local() {
        // 속성 요소는 출력하지 않는다.
        l if l.ends_with("Pr") => String::new(),
        "r" => n.child("t").map(|t| text_latex(&t.text())).unwrap_or_default(),
        "t" => text_latex(&n.text()),
        "f" => format!("\\frac{}{}", group(&part(n, "num")), group(&part(n, "den"))),
        "sSup" => format!("{}^{}", group(&part(n, "e")), group(&part(n, "sup"))),
        "sSub" => format!("{}_{}", group(&part(n, "e")), group(&part(n, "sub"))),
        "sSubSup" => format!("{}_{}^{}", group(&part(n, "e")), group(&part(n, "sub")), group(&part(n, "sup"))),
        "sPre" => format!("{{}}_{}^{}{}", group(&part(n, "sub")), group(&part(n, "sup")), group(&part(n, "e"))),
        "rad" => {
            let deg = part(n, "deg");
            let hide = prop(n, "radPr", "degHide").is_some_and(|v| v != "0" && v != "off");
            if deg.trim().is_empty() || hide {
                format!("\\sqrt{}", group(&part(n, "e")))
            } else {
                format!("\\sqrt[{}]{}", deg.trim(), group(&part(n, "e")))
            }
        }
        "d" => {
            let beg = prop(n, "dPr", "begChr").unwrap_or("(");
            let end = prop(n, "dPr", "endChr").unwrap_or(")");
            let sep = prop(n, "dPr", "sepChr").unwrap_or("|");
            let es: Vec<String> = n.nodes().filter(|c| c.local() == "e").map(children).collect();
            format!("\\left{} {} \\right{}", delim(beg), es.join(&format!(" {} ", delim_inner(sep))), delim(end))
        }
        "nary" => {
            let chr = prop(n, "naryPr", "chr").unwrap_or("∫");
            let op = match chr {
                "∑" => "\\sum",
                "∏" => "\\prod",
                "∐" => "\\coprod",
                "∫" => "\\int",
                "∬" => "\\iint",
                "∭" => "\\iiint",
                "∮" => "\\oint",
                "⋃" => "\\bigcup",
                "⋂" => "\\bigcap",
                "⋁" => "\\bigvee",
                "⋀" => "\\bigwedge",
                other => return format!("{other}{}", children(n)),
            };
            let sub = part(n, "sub");
            let sup = part(n, "sup");
            let mut s = op.to_string();
            if !sub.trim().is_empty() {
                s.push_str(&format!("_{}", group(&sub)));
            }
            if !sup.trim().is_empty() {
                s.push_str(&format!("^{}", group(&sup)));
            }
            format!("{s} {}", part(n, "e"))
        }
        "func" => {
            let name = n.child("fName").map(|f| f.text()).unwrap_or_default();
            let name = name.trim();
            let known = [
                "sin", "cos", "tan", "cot", "sec", "csc", "log", "ln", "exp", "lim", "max", "min", "sup",
                "inf", "det", "arg", "deg", "dim", "gcd", "sinh", "cosh", "tanh", "arcsin", "arccos", "arctan",
            ];
            let head = if known.contains(&name) {
                format!("\\{name}")
            } else {
                n.child("fName").map(children).unwrap_or_default()
            };
            format!("{head} {}", part(n, "e"))
        }
        "acc" => {
            let chr = prop(n, "accPr", "chr").unwrap_or("\u{0302}");
            let cmd = match chr {
                "\u{0303}" | "~" => "\\tilde",
                "\u{0304}" | "\u{00AF}" => "\\bar",
                "\u{20D7}" | "\u{2192}" => "\\vec",
                "\u{0307}" => "\\dot",
                "\u{0308}" => "\\ddot",
                "\u{030C}" => "\\check",
                "\u{0306}" => "\\breve",
                _ => "\\hat",
            };
            format!("{cmd}{}", group(&part(n, "e")))
        }
        "bar" => {
            let pos = prop(n, "barPr", "pos").unwrap_or("bot");
            let cmd = if pos == "top" { "\\overline" } else { "\\underline" };
            format!("{cmd}{}", group(&part(n, "e")))
        }
        "limLow" => format!("{}_{}", group(&part(n, "e")), group(&part(n, "lim"))),
        "limUpp" => format!("{}^{}", group(&part(n, "e")), group(&part(n, "lim"))),
        "m" => {
            let rows: Vec<String> = n
                .nodes()
                .filter(|r| r.local() == "mr")
                .map(|r| r.nodes().filter(|e| e.local() == "e").map(children).collect::<Vec<_>>().join(" & "))
                .collect();
            format!("\\begin{{matrix}} {} \\end{{matrix}}", rows.join(" \\\\ "))
        }
        "eqArr" => {
            let rows: Vec<String> = n.nodes().filter(|e| e.local() == "e").map(children).collect();
            format!("\\begin{{aligned}} {} \\end{{aligned}}", rows.join(" \\\\ "))
        }
        _ => children(n),
    }
}

fn delim(c: &str) -> String {
    match c {
        "" => ".".to_string(),
        "{" => "\\{".to_string(),
        "}" => "\\}".to_string(),
        "|" => "|".to_string(),
        "‖" => "\\|".to_string(),
        "⟨" | "〈" => "\\langle".to_string(),
        "⟩" | "〉" => "\\rangle".to_string(),
        "⌊" => "\\lfloor".to_string(),
        "⌋" => "\\rfloor".to_string(),
        "⌈" => "\\lceil".to_string(),
        "⌉" => "\\rceil".to_string(),
        other => other.to_string(),
    }
}

fn delim_inner(c: &str) -> String {
    if c == "|" {
        "\\mid".to_string()
    } else {
        c.to_string()
    }
}

/// 수식 안 글자: 흔한 기호를 LaTeX 명령으로, 특수 문자는 이스케이프.
fn text_latex(s: &str) -> String {
    let mut out = String::new();
    for c in s.chars() {
        let m = match c {
            '×' => "\\times ",
            '÷' => "\\div ",
            '±' => "\\pm ",
            '∓' => "\\mp ",
            '·' | '⋅' => "\\cdot ",
            '≤' => "\\le ",
            '≥' => "\\ge ",
            '≠' => "\\ne ",
            '≈' => "\\approx ",
            '≡' => "\\equiv ",
            '∞' => "\\infty ",
            '∂' => "\\partial ",
            '∇' => "\\nabla ",
            '∈' => "\\in ",
            '∉' => "\\notin ",
            '⊂' => "\\subset ",
            '⊆' => "\\subseteq ",
            '∪' => "\\cup ",
            '∩' => "\\cap ",
            '→' => "\\rightarrow ",
            '←' => "\\leftarrow ",
            '⇒' => "\\Rightarrow ",
            '⇔' => "\\Leftrightarrow ",
            '∀' => "\\forall ",
            '∃' => "\\exists ",
            'α' => "\\alpha ",
            'β' => "\\beta ",
            'γ' => "\\gamma ",
            'δ' => "\\delta ",
            'ε' => "\\epsilon ",
            'θ' => "\\theta ",
            'λ' => "\\lambda ",
            'μ' => "\\mu ",
            'π' => "\\pi ",
            'ρ' => "\\rho ",
            'σ' => "\\sigma ",
            'τ' => "\\tau ",
            'φ' => "\\phi ",
            'ω' => "\\omega ",
            'Δ' => "\\Delta ",
            'Σ' => "\\Sigma ",
            'Ω' => "\\Omega ",
            'Π' => "\\Pi ",
            '#' | '%' | '&' | '_' => {
                out.push('\\');
                out.push(c);
                continue;
            }
            '{' => "\\{",
            '}' => "\\}",
            _ => {
                out.push(c);
                continue;
            }
        };
        out.push_str(m);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parsers::xml::{Ev, XmlReader};

    fn latex(xml: &str) -> String {
        let mut r = XmlReader::new(xml, "t", 64);
        loop {
            if let Ev::Start(t) = r.next().unwrap() {
                let n = r.read_subtree(t).unwrap();
                return to_latex(&n);
            }
        }
    }

    #[test]
    fn fraction_power_sqrt() {
        let x = "<m:oMath xmlns:m='m'><m:f><m:num><m:r><m:t>a</m:t></m:r></m:num><m:den><m:r><m:t>b</m:t></m:r></m:den></m:f>\
                 <m:sSup><m:e><m:r><m:t>x</m:t></m:r></m:e><m:sup><m:r><m:t>2</m:t></m:r></m:sup></m:sSup>\
                 <m:rad><m:radPr><m:degHide m:val='1'/></m:radPr><m:deg/><m:e><m:r><m:t>y</m:t></m:r></m:e></m:rad></m:oMath>";
        assert_eq!(latex(x), "\\frac{a}{b}{x}^{2}\\sqrt{y}");
    }
}
