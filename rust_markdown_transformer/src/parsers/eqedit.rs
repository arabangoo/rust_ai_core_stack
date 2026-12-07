//! 한글 수식 편집기 스크립트(EqEdit, HWPX `<hp:script>`) → LaTeX (최선 노력 부분 변환).
//!
//! 공개된 수식 명령어 문법(`a over b`, `sqrt`, `root n of x`, `sum from a to b`, `LEFT ( ... RIGHT )`,
//! `cases`, `matrix`, 그리스 문자, 연산자 이름)을 다시 구현한 clean-room 변환이다.
//! 모르는 낱말은 그대로 둔다 (내용 손실 없음). 그래서 결과가 항상 컴파일 가능한 LaTeX 라는 보장은 없다.

pub(crate) fn to_latex(script: &str) -> String {
    let toks = tokenize(script);
    let mut p = P { t: toks, i: 0 };
    let out = p.seq(false);
    out.split_whitespace().collect::<Vec<_>>().join(" ")
}

#[derive(Debug, Clone, PartialEq)]
enum T {
    Open,
    Close,
    Sup,
    Sub,
    Amp,
    Row,
    Word(String),
    Str(String),
    Sym(String),
}

fn tokenize(s: &str) -> Vec<T> {
    let cs: Vec<char> = s.chars().collect();
    let mut out = Vec::new();
    let mut i = 0;
    while i < cs.len() {
        let c = cs[i];
        match c {
            '{' => out.push(T::Open),
            '}' => out.push(T::Close),
            '^' => out.push(T::Sup),
            '_' => out.push(T::Sub),
            '&' => out.push(T::Amp),
            '#' => out.push(T::Row),
            '~' | '`' => {}
            '"' => {
                let mut j = i + 1;
                let mut buf = String::new();
                while j < cs.len() && cs[j] != '"' {
                    buf.push(cs[j]);
                    j += 1;
                }
                out.push(T::Str(buf));
                i = j;
            }
            c if c.is_whitespace() => {}
            c if c.is_ascii_alphabetic() => {
                let mut j = i;
                let mut w = String::new();
                while j < cs.len() && cs[j].is_ascii_alphabetic() {
                    w.push(cs[j]);
                    j += 1;
                }
                out.push(T::Word(w));
                i = j;
                continue;
            }
            c if c.is_ascii_digit() || c == '.' => {
                let mut j = i;
                let mut w = String::new();
                while j < cs.len() && (cs[j].is_ascii_digit() || cs[j] == '.') {
                    w.push(cs[j]);
                    j += 1;
                }
                out.push(T::Sym(w));
                i = j;
                continue;
            }
            c if !c.is_ascii() && c.is_alphanumeric() => {
                let mut j = i;
                let mut w = String::new();
                while j < cs.len() && !cs[j].is_ascii() && cs[j].is_alphanumeric() {
                    w.push(cs[j]);
                    j += 1;
                }
                out.push(T::Str(w));
                i = j;
                continue;
            }
            _ => {
                let two: String = cs[i..(i + 2).min(cs.len())].iter().collect();
                let op = match two.as_str() {
                    "->" => Some("\\rightarrow"),
                    "<=" => Some("\\le"),
                    ">=" => Some("\\ge"),
                    "!=" => Some("\\ne"),
                    "+-" => Some("\\pm"),
                    "-+" => Some("\\mp"),
                    _ => None,
                };
                if let Some(op) = op {
                    out.push(T::Sym(op.to_string()));
                    i += 2;
                    continue;
                }
                out.push(T::Sym(c.to_string()));
            }
        }
        i += 1;
    }
    out
}

struct P {
    t: Vec<T>,
    i: usize,
}

const BIG_OPS: &[(&str, &str)] = &[
    ("sum", "\\sum"),
    ("prod", "\\prod"),
    ("coprod", "\\coprod"),
    ("int", "\\int"),
    ("dint", "\\iint"),
    ("tint", "\\iiint"),
    ("oint", "\\oint"),
    ("lim", "\\lim"),
    ("bigcup", "\\bigcup"),
    ("bigcap", "\\bigcap"),
    ("union", "\\bigcup"),
    ("inter", "\\bigcap"),
];

const ACCENTS: &[(&str, &str)] = &[
    ("bar", "\\overline"),
    ("vec", "\\vec"),
    ("hat", "\\hat"),
    ("dot", "\\dot"),
    ("ddot", "\\ddot"),
    ("tilde", "\\tilde"),
    ("under", "\\underline"),
    ("check", "\\check"),
    ("acute", "\\acute"),
    ("grave", "\\grave"),
];

const SYMBOLS: &[(&str, &str)] = &[
    ("times", "\\times"),
    ("div", "\\div"),
    ("pm", "\\pm"),
    ("mp", "\\mp"),
    ("cdot", "\\cdot"),
    ("cdots", "\\cdots"),
    ("ldots", "\\ldots"),
    ("le", "\\le"),
    ("leq", "\\le"),
    ("ge", "\\ge"),
    ("geq", "\\ge"),
    ("ne", "\\ne"),
    ("neq", "\\ne"),
    ("approx", "\\approx"),
    ("sim", "\\sim"),
    ("simeq", "\\simeq"),
    ("equiv", "\\equiv"),
    ("propto", "\\propto"),
    ("inf", "\\infty"),
    ("infinity", "\\infty"),
    ("partial", "\\partial"),
    ("nabla", "\\nabla"),
    ("in", "\\in"),
    ("notin", "\\notin"),
    ("subset", "\\subset"),
    ("supset", "\\supset"),
    ("subseteq", "\\subseteq"),
    ("supseteq", "\\supseteq"),
    ("cup", "\\cup"),
    ("cap", "\\cap"),
    ("forall", "\\forall"),
    ("exist", "\\exists"),
    ("exists", "\\exists"),
    ("therefore", "\\therefore"),
    ("because", "\\because"),
    ("angle", "\\angle"),
    ("deg", "^{\\circ}"),
    ("prime", "'"),
    ("rarrow", "\\rightarrow"),
    ("larrow", "\\leftarrow"),
    ("lrarrow", "\\leftrightarrow"),
    ("emptyset", "\\emptyset"),
    ("neg", "\\neg"),
    ("and", "\\wedge"),
    ("or", "\\vee"),
];

const FUNCS: &[&str] = &[
    "sin", "cos", "tan", "cot", "sec", "csc", "sinh", "cosh", "tanh", "arcsin", "arccos", "arctan", "log", "ln",
    "exp", "max", "min", "det", "gcd", "mod",
];

const GREEK: &[&str] = &[
    "alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta", "iota", "kappa", "lambda", "mu", "nu",
    "xi", "omicron", "pi", "rho", "sigma", "tau", "upsilon", "phi", "chi", "psi", "omega",
];

impl P {
    fn peek(&self) -> Option<&T> {
        self.t.get(self.i)
    }

    fn next(&mut self) -> Option<T> {
        let t = self.t.get(self.i).cloned();
        self.i += 1;
        t
    }

    fn peek_word(&self, w: &str) -> bool {
        matches!(self.peek(), Some(T::Word(x)) if x.eq_ignore_ascii_case(w))
    }

    /// 항목 나열. `in_group` 이면 `}` 에서 멈춘다.
    fn seq(&mut self, in_group: bool) -> String {
        let mut items: Vec<String> = Vec::new();
        while let Some(t) = self.peek().cloned() {
            match t {
                T::Close if in_group => {
                    self.i += 1;
                    break;
                }
                T::Close => {
                    self.i += 1;
                }
                T::Word(w) if w.eq_ignore_ascii_case("over") || w.eq_ignore_ascii_case("atop") => {
                    self.i += 1;
                    let num = items.pop().unwrap_or_default();
                    let den = self.atom();
                    if w.eq_ignore_ascii_case("over") {
                        items.push(format!("\\frac{{{num}}}{{{den}}}"));
                    } else {
                        items.push(format!("{{{num} \\atop {den}}}"));
                    }
                }
                T::Word(w) if w.eq_ignore_ascii_case("right") => {
                    // RIGHT 는 LEFT 가 처리한다. 짝 없는 RIGHT 는 그대로.
                    self.i += 1;
                    let d = self.delim();
                    items.push(format!("\\right{d}"));
                }
                T::Sup | T::Sub => {
                    self.i += 1;
                    let a = self.atom();
                    let op = if t == T::Sup { "^" } else { "_" };
                    let base = items.pop().unwrap_or_default();
                    items.push(format!("{base}{op}{{{a}}}"));
                }
                T::Amp => {
                    self.i += 1;
                    items.push("&".to_string());
                }
                T::Row => {
                    self.i += 1;
                    items.push("\\\\".to_string());
                }
                _ => {
                    let a = self.atom();
                    items.push(a);
                }
            }
        }
        items.join(" ")
    }

    fn delim(&mut self) -> String {
        match self.next() {
            Some(T::Sym(s)) => match s.as_str() {
                "{" => "\\{".into(),
                "}" => "\\}".into(),
                "|" => "|".into(),
                other => other.to_string(),
            },
            Some(T::Open) => "\\{".into(),
            Some(T::Close) => "\\}".into(),
            Some(T::Word(w)) if w.eq_ignore_ascii_case("lbrace") => "\\{".into(),
            Some(T::Word(w)) if w.eq_ignore_ascii_case("rbrace") => "\\}".into(),
            Some(T::Word(w)) if w.eq_ignore_ascii_case("langle") => "\\langle".into(),
            Some(T::Word(w)) if w.eq_ignore_ascii_case("rangle") => "\\rangle".into(),
            _ => ".".into(),
        }
    }

    fn atom(&mut self) -> String {
        let Some(t) = self.next() else { return String::new() };
        match t {
            T::Open => self.seq(true),
            T::Close => String::new(),
            T::Str(s) => {
                if s.chars().all(|c| c.is_ascii_alphanumeric()) {
                    format!("\\mathrm{{{s}}}")
                } else {
                    format!("\\text{{{s}}}")
                }
            }
            T::Sym(s) => match s.as_str() {
                "%" => "\\%".into(),
                "$" => "\\$".into(),
                _ => s,
            },
            T::Sup | T::Sub | T::Amp | T::Row => String::new(),
            T::Word(w) => self.word(&w),
        }
    }

    fn word(&mut self, w: &str) -> String {
        let lw = w.to_ascii_lowercase();
        if lw == "sqrt" {
            return format!("\\sqrt{{{}}}", self.atom());
        }
        if lw == "root" {
            let n = self.atom();
            if self.peek_word("of") {
                self.i += 1;
            }
            return format!("\\sqrt[{n}]{{{}}}", self.atom());
        }
        if lw == "left" {
            let d = self.delim();
            return format!("\\left{d}");
        }
        if let Some((_, cmd)) = ACCENTS.iter().find(|(k, _)| *k == lw) {
            return format!("{cmd}{{{}}}", self.atom());
        }
        if let Some((_, cmd)) = BIG_OPS.iter().find(|(k, _)| *k == lw) {
            let mut s = cmd.to_string();
            if self.peek_word("from") {
                self.i += 1;
                s.push_str(&format!("_{{{}}}", self.atom()));
            }
            if self.peek_word("to") {
                self.i += 1;
                s.push_str(&format!("^{{{}}}", self.atom()));
            }
            return s;
        }
        if matches!(lw.as_str(), "cases" | "matrix" | "pmatrix" | "bmatrix" | "dmatrix" | "eqalign" | "pile" | "lpile" | "rpile") {
            let env = match lw.as_str() {
                "cases" => "cases",
                "pmatrix" => "pmatrix",
                "bmatrix" => "bmatrix",
                "dmatrix" => "vmatrix",
                "eqalign" => "aligned",
                "pile" | "lpile" | "rpile" => "array",
                _ => "matrix",
            };
            let body = if matches!(self.peek(), Some(T::Open)) {
                self.i += 1;
                self.seq(true)
            } else {
                self.atom()
            };
            if env == "array" {
                return format!("\\begin{{array}}{{c}} {body} \\end{{array}}");
            }
            return format!("\\begin{{{env}}} {body} \\end{{{env}}}");
        }
        if matches!(lw.as_str(), "rm" | "it" | "bold") {
            // 글꼴 지정: 다음 낱말 하나에만 적용.
            let a = self.atom();
            return match lw.as_str() {
                "rm" => format!("\\mathrm{{{a}}}"),
                "bold" => format!("\\mathbf{{{a}}}"),
                _ => a,
            };
        }
        if let Some((_, cmd)) = SYMBOLS.iter().find(|(k, _)| *k == lw) {
            return cmd.to_string();
        }
        if FUNCS.contains(&lw.as_str()) {
            return if lw == "mod" { "\\bmod".into() } else { format!("\\{lw}") };
        }
        if GREEK.contains(&lw.as_str()) {
            let upper = w.chars().next().is_some_and(|c| c.is_ascii_uppercase());
            if upper {
                // TeX 에 대문자가 따로 있는 그리스 문자만 명령으로, 나머지는 라틴 대문자와 같다.
                let cap = ["gamma", "delta", "theta", "lambda", "xi", "pi", "sigma", "upsilon", "phi", "psi", "omega"];
                if cap.contains(&lw.as_str()) {
                    let mut c = lw.clone();
                    c[..1].make_ascii_uppercase();
                    return format!("\\{c}");
                }
                return GREEK_LATIN_UPPER
                    .iter()
                    .find(|(k, _)| *k == lw)
                    .map(|(_, v)| v.to_string())
                    .unwrap_or_else(|| w.to_string());
            }
            return format!("\\{lw}");
        }
        w.to_string()
    }
}

const GREEK_LATIN_UPPER: &[(&str, &str)] = &[
    ("alpha", "A"),
    ("beta", "B"),
    ("epsilon", "E"),
    ("zeta", "Z"),
    ("eta", "H"),
    ("iota", "I"),
    ("kappa", "K"),
    ("mu", "M"),
    ("nu", "N"),
    ("omicron", "O"),
    ("rho", "P"),
    ("tau", "T"),
    ("chi", "X"),
];

#[cfg(test)]
mod tests {
    use super::to_latex;

    #[test]
    fn basic_constructs() {
        assert_eq!(to_latex("x over y"), "\\frac{x}{y}");
        assert_eq!(to_latex("{a+b} over 2"), "\\frac{a + b}{2}");
        assert_eq!(to_latex("sqrt {x^2 + 1}"), "\\sqrt{x^{2} + 1}");
        assert_eq!(to_latex("sum from {i=1} to n a_i"), "\\sum_{i = 1}^{n} a_{i}");
        assert_eq!(to_latex("alpha TIMES BETA"), "\\alpha \\times B");
        assert_eq!(to_latex("LEFT ( x RIGHT )"), "\\left( x \\right)");
    }
}
