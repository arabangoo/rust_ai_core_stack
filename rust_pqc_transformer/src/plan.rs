//! Remediation plan: what to change, in which file and line, and how to check it.
//!
//! The plan proposes and never writes. It reads each configuration file again, checks
//! that the file still has the digest the scanner recorded, and turns verdicts into
//! plan items:
//!
//! - `edit`: a one-line change with the exact before and after text, also written as a
//!   unified diff. Only key establishment is edited, because hybrid ML-KEM key exchange
//!   is standardised (RFC 10024 for TLS 1.3, RFC 10042 for SSH). The engine inserts the
//!   post-quantum group in front of the existing list and keeps the classical entries
//!   as fallbacks, so clients without hybrid support still connect.
//! - `review`: the hybrid is already offered first; the classical fallbacks still carry
//!   a deadline under the policy. Removing them is a decision about clients.
//! - `manual`: no configuration edit is proposed (signatures, TLS 1.2 cipher suites,
//!   build-dependent aliases, sources that could not be read again).
//!
//! The replacement is not hard-coded. Each candidate is judged by the same policy bundle
//! at the same date, and the first one the bundle allows is proposed. A bundle that
//! allows none (CNSA 2.0 leaves the ML-KEM-1024 hybrids undetermined) gets a `manual`
//! item instead of a guess.

use std::collections::{BTreeMap, HashMap};
use std::fmt::Write;

use serde::Serialize;

use crate::observation::{sha256_hex, Action, Observation, ObservationKind, Subject, Usage};
use crate::policy::{self, Bundle, EvalContext, Verdict, VerdictResult};
use crate::registry::{self, Kind, Tier};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum PlanAction {
    /// A proposed one-line change, also present in the patch.
    Edit,
    /// The post-quantum option is in place; classical fallbacks remain to decide on.
    Review,
    /// No configuration edit is proposed. The detail says what to do instead.
    Manual,
}

impl PlanAction {
    pub fn as_str(&self) -> &'static str {
        match self {
            PlanAction::Edit => "edit",
            PlanAction::Review => "review",
            PlanAction::Manual => "manual",
        }
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct PlanItem {
    pub id: String,
    pub action: PlanAction,
    pub path: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub line: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub usage: Option<Usage>,
    /// The most severe verdict among the observations this item covers.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub verdict: Option<VerdictResult>,
    pub summary: String,
    pub detail: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub before: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub after: Option<String>,
    /// Registry id of the algorithm the plan proposes.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub proposed: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub standard: Option<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub requires: Vec<String>,
    /// Commands to run before applying the change.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub check: Vec<String>,
    /// Commands that show the change took effect.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub verify: Vec<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub rules: Vec<String>,
    pub observations: Vec<String>,
}

impl PlanItem {
    pub fn location(&self) -> String {
        match self.line {
            Some(l) => format!("{}:{}", self.path, l),
            None => self.path.clone(),
        }
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct Plan {
    pub items: Vec<PlanItem>,
    /// Unified diff of every `edit` item, relative to the scanned paths (`patch -p0`).
    pub patch: String,
}

impl Plan {
    pub fn count(&self, a: PlanAction) -> usize {
        self.items.iter().filter(|i| i.action == a).count()
    }
}

/// Builds the plan. `read` returns the current bytes of a scanned file, or `None`.
pub fn build(
    observations: &[Observation],
    verdicts: &[Verdict],
    bundle: &Bundle,
    ctx: &EvalContext,
    read: &dyn Fn(&str) -> Option<Vec<u8>>,
) -> Plan {
    let by_obs: HashMap<&str, &Verdict> = verdicts.iter().map(|v| (v.observation.as_str(), v)).collect();
    let clean_ctx = EvalContext { at: ctx.at, system_class: ctx.system_class.clone(), exceptions: Vec::new() };
    let mut files = Files { read, cache: HashMap::new() };
    let mut items: Vec<PlanItem> = Vec::new();
    let mut edits: BTreeMap<String, BTreeMap<u32, String>> = BTreeMap::new();

    // Group judged algorithm observations by location.
    let mut lines: BTreeMap<(String, Option<u32>), Vec<Judged<'_>>> = BTreeMap::new();
    for o in observations {
        let Some(v) = by_obs.get(o.id.as_str()) else { continue };
        if o.kind == ObservationKind::CollectFailed {
            items.push(manual(
                o.path.clone(),
                o.line,
                None,
                Some(v.result),
                "Source could not be read".into(),
                format!(
                    "{} A source that is not read is not judged, so the plan cannot cover it. Fix access and scan again.",
                    o.note.as_deref().unwrap_or("Collection failed.")
                ),
                vec![o.id.clone()],
            ));
            continue;
        }
        if matches!(o.subject, Subject::Algorithm { .. }) {
            lines.entry((o.path.clone(), o.line)).or_default().push((o, v));
        }
    }

    for ((path, line), obs) in &lines {
        let kex: Vec<_> = obs.iter().copied().filter(|(o, _)| usage(o) == Some(Usage::KeyEstablishment)).collect();
        let sig: Vec<_> = obs.iter().copied().filter(|(o, _)| usage(o) == Some(Usage::Signature)).collect();
        if let Some(item) = key_establishment(path, *line, &kex, bundle, &clean_ctx, &mut files, &mut edits) {
            items.push(item);
        }
        if let Some(item) = signature(path, *line, &sig) {
            items.push(item);
        }
    }

    // TLS 1.3 must be permitted for any hybrid group to be negotiated.
    let mut protos: BTreeMap<(String, u32), Vec<&Observation>> = BTreeMap::new();
    for o in observations {
        if let (Subject::Protocol { .. }, Some(l)) = (&o.subject, o.line) {
            protos.entry((o.path.clone(), l)).or_default().push(o);
        }
    }
    for ((path, line), obs) in &protos {
        let has13 = obs.iter().any(|o| matches!(&o.subject, Subject::Protocol { version, .. } if version == "TLSv1.3" || version.starts_with(">=")));
        if has13 {
            continue;
        }
        if let Some(item) = protocol_edit(path, *line, obs, &mut files, &mut edits) {
            items.push(item);
        }
    }

    items.sort_by_key(sort_key);
    let mut patch = String::new();
    for (path, e) in &edits {
        if let Some(Some(src)) = files.cache.get(path.as_str()) {
            patch.push_str(&unified_diff(path, &src.text, e));
        }
    }
    Plan { items, patch }
}

/// An observation together with the verdict on it.
type Judged<'a> = (&'a Observation, &'a Verdict);

fn sort_key(i: &PlanItem) -> (u8, u8, u8, String, Option<u32>) {
    let rank = match i.verdict {
        Some(VerdictResult::Disallowed) => 0,
        Some(VerdictResult::Deprecated) | None => 1,
        Some(VerdictResult::Unknown) => 2,
        Some(VerdictResult::Exception) => 3,
        Some(VerdictResult::Allowed) => 4,
    };
    let use_rank = match i.usage {
        Some(Usage::KeyEstablishment) => 0,
        None => 1,
        Some(Usage::Signature) => 2,
    };
    let act = match i.action {
        PlanAction::Edit => 0,
        PlanAction::Manual => 1,
        PlanAction::Review => 2,
    };
    (rank, use_rank, act, i.path.clone(), i.line)
}

fn usage(o: &Observation) -> Option<Usage> {
    match &o.subject {
        Subject::Algorithm { usage, .. } => Some(*usage),
        _ => None,
    }
}

fn algorithm(o: &Observation) -> Option<&str> {
    match &o.subject {
        Subject::Algorithm { algorithm, .. } => algorithm.as_deref(),
        _ => None,
    }
}

fn seen(o: &Observation) -> &str {
    match &o.subject {
        Subject::Algorithm { seen, .. } => seen,
        _ => "",
    }
}

fn severity(r: VerdictResult) -> u8 {
    match r {
        VerdictResult::Disallowed => 4,
        VerdictResult::Deprecated => 3,
        VerdictResult::Unknown => 2,
        VerdictResult::Exception => 1,
        VerdictResult::Allowed => 0,
    }
}

fn worst(obs: &[(&Observation, &Verdict)]) -> Option<VerdictResult> {
    obs.iter().map(|(_, v)| v.result).max_by_key(|r| severity(*r))
}

fn is_pq_kem(id: &str) -> bool {
    registry::by_id(id).is_some_and(|e| matches!(e.kind, Kind::Kem | Kind::HybridKem) && e.tier == Tier::Stable)
}

fn rules(obs: &[(&Observation, &Verdict)]) -> Vec<String> {
    let mut r: Vec<String> = obs.iter().filter_map(|(_, v)| v.rule.clone()).collect();
    r.sort();
    r.dedup();
    r
}

fn ids(obs: &[(&Observation, &Verdict)]) -> Vec<String> {
    obs.iter().map(|(o, _)| o.id.clone()).collect()
}

fn item_id(path: &str, line: Option<u32>, action: PlanAction, summary: &str) -> String {
    let key = format!("{path}\u{1f}{line:?}\u{1f}{}\u{1f}{summary}", action.as_str());
    format!("plan-{}", &sha256_hex(key.as_bytes())[..12])
}

// A private constructor: every field it takes is one the caller always has.
#[allow(clippy::too_many_arguments)]
fn blank(action: PlanAction, path: String, line: Option<u32>, usage: Option<Usage>, verdict: Option<VerdictResult>, summary: String, detail: String, observations: Vec<String>) -> PlanItem {
    PlanItem {
        id: item_id(&path, line, action, &summary),
        action,
        path,
        line,
        usage,
        verdict,
        summary,
        detail,
        before: None,
        after: None,
        proposed: None,
        standard: None,
        requires: Vec::new(),
        check: Vec::new(),
        verify: Vec::new(),
        rules: Vec::new(),
        observations,
    }
}

fn manual(path: String, line: Option<u32>, usage: Option<Usage>, verdict: Option<VerdictResult>, summary: String, detail: String, observations: Vec<String>) -> PlanItem {
    blank(PlanAction::Manual, path, line, usage, verdict, summary, detail, observations)
}

// ---- Source files ----------------------------------------------------------------------

struct Source {
    digest: String,
    text: String,
}

struct Files<'a> {
    read: &'a dyn Fn(&str) -> Option<Vec<u8>>,
    cache: HashMap<String, Option<Source>>,
}

impl Files<'_> {
    fn get(&mut self, path: &str) -> Option<&Source> {
        if !self.cache.contains_key(path) {
            let src = (self.read)(path).map(|b| Source { digest: sha256_hex(&b), text: String::from_utf8_lossy(&b).into_owned() });
            self.cache.insert(path.to_string(), src);
        }
        self.cache.get(path).and_then(|s| s.as_ref())
    }

    /// The raw text of a line, if the file still has the digest the scanner recorded.
    fn line(&mut self, o: &Observation) -> std::result::Result<String, String> {
        let Some(n) = o.line.filter(|n| *n > 0) else { return Err("the observation has no line number".into()) };
        // Without a recorded digest (a CBOM from another tool, for example) a local file
        // at the same path may not be the file that was judged, so nothing is edited.
        let Some(d) = &o.source_digest else {
            return Err("no digest of the source was recorded, so the plan cannot tell that the local file is the one judged; scan the files themselves to get edits".into());
        };
        let Some(src) = self.get(&o.path) else { return Err("the file could not be read again".into()) };
        if *d != src.digest {
            return Err("the file changed after it was scanned; scan again before planning".into());
        }
        split_lines(&src.text).get(n as usize - 1).map(|l| l.trim_end_matches('\r').to_string()).ok_or_else(|| "the line no longer exists".into())
    }
}

/// Lines without their `\n`. A trailing `\r` stays part of the line.
fn split_lines(text: &str) -> Vec<&str> {
    let mut v: Vec<&str> = text.split('\n').collect();
    if text.ends_with('\n') {
        v.pop();
    }
    v
}

// ---- Locating the value to change ------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Family {
    Nginx,
    Apache,
    Haproxy,
    OpensslCnf,
    Java,
    Ssh,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Target {
    /// A TLS group list; insert at this byte offset.
    Groups(usize),
    /// An SSH key exchange list; insert at this byte offset.
    Kex(usize),
    /// `KexAlgorithms +list`: entries appended to the OpenSSH default.
    KexAppend,
    /// A cipher string.
    Ciphers,
    /// A protocol list; append before this byte offset.
    Protocols(usize),
}

fn module(o: &Observation) -> &str {
    o.collector.rsplit(' ').next().unwrap_or("")
}

/// End of the directive name: the first whitespace or `=`.
fn name_end(l: &str, from: usize) -> usize {
    l[from..].find(|c: char| c.is_whitespace() || c == '=').map_or(l.len(), |i| from + i)
}

/// Start of a value: skips whitespace, `=` or `:`, and an opening quote.
fn value_start(l: &str, from: usize) -> usize {
    let b = l.as_bytes();
    let mut i = from;
    while i < b.len() && (b[i].is_ascii_whitespace() || b[i] == b'=' || b[i] == b':') {
        i += 1;
    }
    if i < b.len() && (b[i] == b'"' || b[i] == b'\'') {
        i += 1;
    }
    i
}

/// End of the meaningful content: before a `#` comment, trailing space and `;`.
fn content_end(l: &str) -> usize {
    let b = l.as_bytes();
    let mut end = b.len();
    for i in 1..b.len() {
        if b[i] == b'#' && b[i - 1].is_ascii_whitespace() {
            end = i;
            break;
        }
    }
    let t = l[..end].trim_end();
    let t = t.strip_suffix(';').unwrap_or(t).trim_end();
    t.len()
}

fn locate(module: &str, l: &str) -> Option<(Family, Target)> {
    let start = l.len() - l.trim_start().len();
    let end = name_end(l, start);
    let name = l[start..end].to_ascii_lowercase();
    match module {
        "openssl-cnf" => {
            let eq = l.find('=')?;
            let key = l[..eq].trim().to_ascii_lowercase();
            match key.as_str() {
                "groups" | "curves" => Some((Family::OpensslCnf, Target::Groups(value_start(l, eq + 1)))),
                "cipherstring" => Some((Family::OpensslCnf, Target::Ciphers)),
                _ => None,
            }
        }
        "java-security" => {
            if name.trim_end_matches(':') == "jdk.tls.namedgroups" {
                Some((Family::Java, Target::Groups(value_start(l, end))))
            } else {
                None
            }
        }
        "server-config" => match name.as_str() {
            "kexalgorithms" => {
                let at = value_start(l, end);
                match l.as_bytes().get(at) {
                    Some(b'+') => Some((Family::Ssh, Target::KexAppend)),
                    Some(b'-') => None,
                    Some(b'^') => Some((Family::Ssh, Target::Kex(at + 1))),
                    _ => Some((Family::Ssh, Target::Kex(at))),
                }
            }
            "ssl_ecdh_curve" | "proxy_ssl_ecdh_curve" => Some((Family::Nginx, Target::Groups(value_start(l, end)))),
            "ssl-default-bind-curves" | "ssl-default-server-curves" => Some((Family::Haproxy, Target::Groups(value_start(l, end)))),
            "ssl_conf_command" | "proxy_ssl_conf_command" | "sslopensslconfcmd" | "sslproxyopensslconfcmd" => {
                let family = if name.starts_with("ssl_") || name.starts_with("proxy_") { Family::Nginx } else { Family::Apache };
                let cs = value_start(l, end);
                let ce = name_end(l, cs);
                let cmd = l[cs..ce].trim_matches(|c| c == '"' || c == '\'').to_ascii_lowercase();
                match cmd.as_str() {
                    "groups" | "curves" => Some((family, Target::Groups(value_start(l, ce)))),
                    "cipherstring" => Some((family, Target::Ciphers)),
                    _ => None,
                }
            }
            "ssl_ciphers" | "proxy_ssl_ciphers" => Some((Family::Nginx, Target::Ciphers)),
            "sslciphersuite" | "sslproxyciphersuite" => Some((Family::Apache, Target::Ciphers)),
            "ssl-default-bind-ciphers" | "ssl-default-server-ciphers" => Some((Family::Haproxy, Target::Ciphers)),
            "ssl_protocols" | "proxy_ssl_protocols" => Some((Family::Nginx, Target::Protocols(content_end(l)))),
            "sslprotocol" | "sslproxyprotocol" => Some((Family::Apache, Target::Protocols(content_end(l)))),
            "bind" | "server" | "default-server" => {
                // HAProxy keyword arguments: `curves <list>` or `ciphers <list>`.
                let mut i = end;
                let mut ciphers = false;
                while i < l.len() {
                    let Some(off) = l[i..].find(|c: char| !c.is_whitespace()) else { break };
                    let ts = i + off;
                    let te = name_end(l, ts).max(ts + 1);
                    let tok = &l[ts..te];
                    if tok == "curves" {
                        return Some((Family::Haproxy, Target::Groups(value_start(l, te))));
                    }
                    ciphers |= tok == "ciphers";
                    i = te;
                }
                ciphers.then_some((Family::Haproxy, Target::Ciphers))
            }
            _ => None,
        },
        _ => None,
    }
}

// ---- Candidates ------------------------------------------------------------------------

/// TLS 1.3 groups in order of deployment: the X25519 hybrid is the one browsers and
/// OpenSSL 3.5 offer by default. Pure ML-KEM is last because its TLS document is a draft.
const TLS_CANDIDATES: &[&str] = &["X25519MLKEM768", "SecP256r1MLKEM768", "SecP384r1MLKEM1024", "ML-KEM-1024"];
/// SSH key exchange methods. `mlkem768x25519-sha256` is the OpenSSH default from 10.0.
const SSH_CANDIDATES: &[&str] = &["mlkem768x25519-sha256", "mlkem768nistp256-sha256", "mlkem1024nistp384-sha384"];

/// The name the candidate has in configuration files.
fn config_name(id: &str) -> &str {
    match id {
        "ML-KEM-1024" => "MLKEM1024",
        other => other,
    }
}

fn standard_of(id: &str, family: Family) -> String {
    match id {
        "ML-KEM-1024" => "FIPS 203; ML-KEM in TLS 1.3 is draft-ietf-tls-mlkem, not yet an RFC".into(),
        _ if family == Family::Ssh => "RFC 10042 (hybrid ML-KEM key exchange for SSH)".into(),
        _ => registry::by_id(id).map(|e| format!("{} (hybrid ML-KEM key agreement for TLS 1.3)", e.standard)).unwrap_or_default(),
    }
}

/// The first candidate the bundle allows at the evaluation date.
fn choose(family: Family, bundle: &Bundle, ctx: &EvalContext) -> Option<(&'static str, Option<String>)> {
    let list: Vec<&'static str> = match family {
        Family::Ssh => SSH_CANDIDATES.to_vec(),
        // JEP 527 implements the three hybrids, not pure ML-KEM.
        Family::Java => TLS_CANDIDATES.iter().copied().filter(|c| *c != "ML-KEM-1024").collect(),
        _ => TLS_CANDIDATES.to_vec(),
    };
    for id in list {
        let e = registry::by_id(id)?;
        let o = Observation::new(
            ObservationKind::ConfigAllowed,
            "pqct plan candidate",
            "(candidate)",
            None,
            None,
            Subject::Algorithm {
                seen: config_name(id).to_string(),
                algorithm: Some(e.id.to_string()),
                parameter: None,
                usage: Usage::KeyEstablishment,
                action: Some(Action::Agree),
                certificate: None,
            },
            None,
        );
        let v = policy::evaluate(&[o], bundle, ctx);
        if v.first().is_some_and(|v| v.result == VerdictResult::Allowed) {
            let next = v[0].next_change.map(|d| format!("{} (rule `{}`)", d, v[0].rule.as_deref().unwrap_or("")));
            return Some((id, next));
        }
    }
    None
}

fn requires(family: Family, id: &str) -> Vec<String> {
    let name = config_name(id);
    match family {
        Family::Ssh if id == "mlkem768x25519-sha256" => vec![
            "OpenSSH 9.9 or later on both ends (it is the default key exchange from OpenSSH 10.0)".into(),
        ],
        Family::Ssh => vec![format!("An SSH implementation on both ends that lists `{name}` in `ssh -Q kex`")],
        Family::Java => vec![
            format!("JDK 27 or later, which implements `{name}` in SunJSSE (JEP 527)"),
            "TLS 1.3 enabled: hybrid groups exist only in TLS 1.3".into(),
        ],
        _ => vec![
            format!("A TLS library that implements `{name}`: OpenSSL 3.5 or later. An older library rejects the name and the server does not start"),
            "TLS 1.3 enabled: hybrid groups exist only in TLS 1.3".into(),
        ],
    }
}

fn check(family: Family, path: &str, id: &str) -> Vec<String> {
    let name = config_name(id);
    match family {
        Family::Nginx => vec!["nginx -V 2>&1 | grep -i openssl".into(), "nginx -t".into()],
        Family::Apache => vec!["openssl version".into(), "apachectl configtest".into()],
        Family::Haproxy => vec!["haproxy -vv | grep -i openssl".into(), format!("haproxy -c -f {path}")],
        Family::OpensslCnf => vec!["openssl version".into()],
        Family::Java => vec!["java -version".into()],
        Family::Ssh => {
            let test = if path.ends_with("sshd_config") { format!("sshd -t -f {path}") } else { format!("ssh -G -F {path} localhost > /dev/null") };
            vec![format!("ssh -Q kex | grep -x {name}"), test]
        }
    }
}

fn verify(family: Family, id: &str) -> Vec<String> {
    let name = config_name(id);
    match family {
        Family::Ssh => vec!["ssh -v <host> exit 2>&1 | grep 'kex: algorithm'".into()],
        Family::Nginx => vec![
            format!("openssl s_client -connect <host>:443 -groups {name} -brief < /dev/null   (OpenSSL 3.5 or later as the client)"),
            "log `$ssl_curve` in the access log to count hybrid handshakes".into(),
        ],
        _ => vec![format!("openssl s_client -connect <host>:<port> -groups {name} -brief < /dev/null   (OpenSSL 3.5 or later as the client)")],
    }
}

/// The text to insert in front of an existing list.
fn insertion(family: Family, target: Target, rest: &str, name: &str) -> String {
    match target {
        Target::Kex(_) => format!("{name},"),
        _ => {
            // Only the list itself counts, not a trailing comment.
            let list = &rest[..content_end(rest)];
            let first = list.split_whitespace().next().unwrap_or("");
            if family != Family::Java && (first.starts_with('*') || first.contains('/')) {
                // OpenSSL 3.5 tuple syntax: a tuple of its own, first, with a key share.
                format!("*{name}/")
            } else if list.contains(", ") {
                format!("{name}, ")
            } else if family == Family::Java || (first.contains(',') && !first.contains(':')) {
                format!("{name},")
            } else {
                format!("{name}:")
            }
        }
    }
}

// ---- Items -----------------------------------------------------------------------------

fn key_establishment(
    path: &str,
    line: Option<u32>,
    obs: &[(&Observation, &Verdict)],
    bundle: &Bundle,
    ctx: &EvalContext,
    files: &mut Files<'_>,
    edits: &mut BTreeMap<String, BTreeMap<u32, String>>,
) -> Option<PlanItem> {
    let w = worst(obs)?;
    if severity(w) <= severity(VerdictResult::Exception) {
        return None;
    }
    let first = obs[0].0;
    let pq: Vec<&str> = obs.iter().filter_map(|(o, _)| algorithm(o)).filter(|a| is_pq_kem(a)).collect();
    let pq_allowed = obs.iter().any(|(o, v)| algorithm(o).is_some_and(is_pq_kem) && v.result == VerdictResult::Allowed);
    let flagged: Vec<String> = obs
        .iter()
        .filter(|(_, v)| severity(v.result) > severity(VerdictResult::Exception))
        .map(|(o, v)| format!("`{}` ({})", algorithm(o).unwrap_or(seen(o)), v.result.as_str()))
        .collect();
    let next: Vec<String> = obs.iter().filter_map(|(_, v)| v.next_change.map(|d| d.to_string())).collect();
    let next = next.into_iter().min();

    let raw = files.line(first);
    let located = raw.as_ref().ok().and_then(|l| locate(module(first), l).map(|t| (l.clone(), t)));

    let item = |action: PlanAction, summary: String, detail: String| {
        let mut i = blank(action, path.to_string(), line, Some(Usage::KeyEstablishment), Some(w), summary, detail, ids(obs));
        i.rules = rules(obs);
        i
    };

    let Some((l, (family, target))) = located else {
        let why = match &raw {
            Err(e) => e.clone(),
            Ok(_) => "the directive is not one the plan can edit".into(),
        };
        return Some(item(
            PlanAction::Manual,
            "Replace classical key establishment".into(),
            format!("Flagged: {}. No edit is proposed because {why}.", flagged.join(", ")),
        ));
    };

    if target == Target::Ciphers {
        return Some(item(
            PlanAction::Manual,
            "TLS 1.2 cipher suites use classical key exchange".into(),
            format!(
                "Flagged: {}. A TLS 1.2 cipher suite cannot carry a post-quantum key exchange; hybrid ML-KEM exists only as a TLS 1.3 group. \
                 Keep TLS 1.3 enabled with a hybrid-first group list (or the OpenSSL 3.5 default, which prefers X25519MLKEM768), \
                 and remove these suites when the TLS 1.2 clients that need them are retired.",
                flagged.join(", ")
            ),
        ));
    }
    if obs.iter().any(|(o, _)| algorithm(o).is_none() && seen(o).eq_ignore_ascii_case("DEFAULT")) {
        return Some(item(
            PlanAction::Manual,
            "Group list uses the library default".into(),
            "`DEFAULT` expands inside the TLS library and cannot be read offline. On OpenSSL 3.5 or later the default prefers X25519MLKEM768. \
             OpenSSL 3.5 before 3.5.6 and 3.6 before 3.6.2 servers mishandle `DEFAULT` in group lists and may not negotiate their preferred group \
             (CVE-2026-2673); use a fixed release, or list the groups explicitly."
                .into(),
        ));
    }
    if target == Target::KexAppend {
        return Some(item(
            PlanAction::Review,
            "Classical key exchange appended to the OpenSSH default".into(),
            format!(
                "Flagged: {}. `+` appends to the built-in list, which prefers mlkem768x25519-sha256 from OpenSSH 10.0. \
                 Remove the appended methods once no peer needs them.",
                flagged.join(", ")
            ),
        ));
    }
    if !pq.is_empty() && pq_allowed {
        let fallbacks: Vec<String> = flagged;
        return Some(item(
            PlanAction::Review,
            "Hybrid key exchange is in place; classical fallbacks remain".into(),
            format!(
                "The list already offers {} and the policy allows it. The other entries are fallbacks for peers without hybrid support: {}. \
                 They change status{}; remove them when every peer supports the hybrid.",
                pq.iter().map(|p| format!("`{p}`")).collect::<Vec<_>>().join(", "),
                fallbacks.join(", "),
                next.map(|d| format!(" on {d}")).unwrap_or_default()
            ),
        ));
    }

    let Some((cand, cand_next)) = choose(family, bundle, ctx) else {
        return Some(item(
            PlanAction::Manual,
            "No standard replacement is allowed by this policy".into(),
            format!(
                "Flagged: {}. None of the standard post-quantum key exchanges for this protocol is allowed by `{}` at {}, \
                 so the plan proposes none. Check the policy text for the method it requires.",
                flagged.join(", "),
                bundle.meta.id,
                ctx.at
            ),
        ));
    };
    let name = config_name(cand);
    let at = match target {
        Target::Groups(at) | Target::Kex(at) => at,
        _ => unreachable!("other targets returned above"),
    };
    let after = format!("{}{}{}", &l[..at], insertion(family, target, &l[at..], name), &l[at..]);
    let n = line?;
    let file_edits = edits.entry(path.to_string()).or_default();
    if file_edits.contains_key(&n) {
        return Some(item(PlanAction::Manual, format!("Add `{name}` to this list"), "Another edit already changes this line; apply that one first and plan again.".into()));
    }
    let mut detail = format!("Flagged: {}. Puts `{name}` first and keeps the existing entries as fallbacks", flagged.join(", "));
    if !pq.is_empty() {
        detail.push_str(&format!(". The list also names {}, which `{}` does not allow; remove it after the change", pq.join(", "), bundle.meta.id));
    }
    detail.push('.');
    if let Some(d) = cand_next {
        detail.push_str(&format!(" The policy allows `{cand}` until {d}."));
    }
    let kind = if registry::by_id(cand).is_some_and(|e| e.kind == Kind::HybridKem) { "hybrid" } else { "ML-KEM" };
    let mut i = item(PlanAction::Edit, format!("Add {kind} key exchange `{name}`"), detail);
    i.before = Some(l.clone());
    i.after = Some(after.clone());
    i.proposed = Some(cand.to_string());
    i.standard = Some(standard_of(cand, family));
    i.requires = requires(family, cand);
    i.check = check(family, path, cand);
    i.verify = verify(family, cand);
    file_edits.insert(n, after);
    Some(i)
}

fn signature(path: &str, line: Option<u32>, obs: &[(&Observation, &Verdict)]) -> Option<PlanItem> {
    let w = worst(obs)?;
    if severity(w) <= severity(VerdictResult::Exception) {
        return None;
    }
    let flagged: Vec<String> = obs
        .iter()
        .filter(|(_, v)| severity(v.result) > severity(VerdictResult::Exception))
        .map(|(o, v)| format!("`{}` ({})", algorithm(o).unwrap_or(seen(o)), v.result.as_str()))
        .collect();
    let m = module(obs[0].0);
    let classical = obs
        .iter()
        .filter(|(_, v)| severity(v.result) > severity(VerdictResult::Exception))
        .all(|(o, _)| algorithm(o).and_then(registry::by_id).is_none_or(|e| e.nist_category == Some(0)));
    if !classical {
        let mut i = manual(
            path.to_string(),
            line,
            Some(Usage::Signature),
            Some(w),
            "Signature not allowed by this policy".into(),
            format!("Flagged: {}. Reissue with the algorithm and parameter set the policy names; the rule's citation says which.", flagged.join(", ")),
            ids(obs),
        );
        i.rules = rules(obs);
        return Some(i);
    }
    let how = if m == "certificate" || m == "cert-manager" || obs.iter().any(|(o, _)| matches!(&o.subject, Subject::Algorithm { certificate: Some(_), .. })) {
        "Reissue the certificate with ML-DSA (FIPS 204, X.509 profile RFC 9881) once the issuing CA and every relying party support it. \
         TLS 1.3 authentication with ML-DSA is still a draft, so the plan proposes no configuration change."
    } else if m.starts_with("ssh") || path.contains("ssh") {
        "The only post-quantum SSH signature in use, ssh-mldsa44-ed25519, is an OpenSSH extension that is not yet standard (OpenSSH 10.6). \
         Keep the current keys and plan a rotation when both ends support a standard method."
    } else {
        "No standard post-quantum signature can be enabled by configuration here yet. Track it in the inventory and plan the change with the owner."
    };
    let mut i = manual(
        path.to_string(),
        line,
        Some(Usage::Signature),
        Some(w),
        "Classical signature".into(),
        format!("Flagged: {}. {how}", flagged.join(", ")),
        ids(obs),
    );
    i.rules = rules(obs);
    Some(i)
}

fn protocol_edit(
    path: &str,
    line: u32,
    obs: &[&Observation],
    files: &mut Files<'_>,
    edits: &mut BTreeMap<String, BTreeMap<u32, String>>,
) -> Option<PlanItem> {
    let first = obs[0];
    let l = files.line(first).ok()?;
    let (family, Target::Protocols(end)) = locate(module(first), &l)? else { return None };
    let add = if family == Family::Apache { " +TLSv1.3" } else { " TLSv1.3" };
    let after = format!("{}{}{}", &l[..end], add, &l[end..]);
    let file_edits = edits.entry(path.to_string()).or_default();
    if file_edits.contains_key(&line) {
        return None;
    }
    file_edits.insert(line, after.clone());
    let mut i = blank(
        PlanAction::Edit,
        path.to_string(),
        Some(line),
        None,
        None,
        "Permit TLS 1.3".into(),
        "This line does not permit TLS 1.3. Hybrid ML-KEM groups exist only in TLS 1.3, so no group list change takes effect until it is permitted. \
         TLS 1.2 stays permitted."
            .into(),
        obs.iter().map(|o| o.id.clone()).collect(),
    );
    i.before = Some(l);
    i.after = Some(after);
    i.standard = Some("RFC 8446 (TLS 1.3)".into());
    i.check = match family {
        Family::Nginx => vec!["nginx -t".into()],
        Family::Apache => vec!["apachectl configtest".into()],
        _ => Vec::new(),
    };
    i.verify = vec!["openssl s_client -connect <host>:443 -tls1_3 -brief < /dev/null".into()];
    Some(i)
}

// ---- Unified diff ----------------------------------------------------------------------

const CONTEXT: usize = 3;

/// Unified diff for single-line replacements. Line endings of the file are kept.
pub fn unified_diff(path: &str, text: &str, edits: &BTreeMap<u32, String>) -> String {
    if edits.is_empty() {
        return String::new();
    }
    let lines = split_lines(text);
    let no_eol = !text.is_empty() && !text.ends_with('\n');
    let crlf = |i: usize| lines[i].ends_with('\r');
    let mut out = format!("--- {path}\n+++ {path}\n");
    // Group edits whose context windows overlap into one hunk.
    let idx: Vec<usize> = edits.keys().map(|n| *n as usize - 1).filter(|i| *i < lines.len()).collect();
    let mut hunks: Vec<(usize, usize)> = Vec::new();
    for i in idx {
        let lo = i.saturating_sub(CONTEXT);
        let hi = (i + CONTEXT).min(lines.len() - 1);
        match hunks.last_mut() {
            Some((_, h)) if lo <= *h + 1 => *h = hi,
            _ => hunks.push((lo, hi)),
        }
    }
    for (lo, hi) in hunks {
        let len = hi - lo + 1;
        let _ = writeln!(out, "@@ -{},{} +{},{} @@", lo + 1, len, lo + 1, len);
        for i in lo..=hi {
            let last = i == lines.len() - 1 && no_eol;
            match edits.get(&(i as u32 + 1)) {
                Some(new) => {
                    let _ = writeln!(out, "-{}", lines[i]);
                    if last {
                        out.push_str("\\ No newline at end of file\n");
                    }
                    let cr = if crlf(i) { "\r" } else { "" };
                    let _ = writeln!(out, "+{new}{cr}");
                    if last {
                        out.push_str("\\ No newline at end of file\n");
                    }
                }
                None => {
                    let _ = writeln!(out, " {}", lines[i]);
                    if last {
                        out.push_str("\\ No newline at end of file\n");
                    }
                }
            }
        }
    }
    out
}

// ---- Markdown --------------------------------------------------------------------------

fn cell(s: &str) -> String {
    s.replace('|', "\\|").replace('\n', " ")
}

/// The plan for people, in priority order.
pub fn markdown(plan: &Plan, bundle: &Bundle, ctx: &EvalContext) -> String {
    let mut s = String::new();
    let _ = writeln!(s, "# Post-quantum remediation plan\n");
    let _ = writeln!(
        s,
        "Proposed under `{}` version {} at {}. The engine applies nothing: review each item, apply the patch yourself, \
         and confirm with the checks listed. Edits keep the existing entries as fallbacks so that peers without \
         post-quantum support still connect.\n",
        bundle.meta.id, bundle.meta.version, ctx.at
    );
    let _ = writeln!(
        s,
        "| Edit | Review | Manual |\n| --- | --- | --- |\n| {} | {} | {} |\n",
        plan.count(PlanAction::Edit),
        plan.count(PlanAction::Review),
        plan.count(PlanAction::Manual)
    );
    if plan.items.is_empty() {
        let _ = writeln!(s, "Nothing to change. Every judged observation is allowed under this policy at this date.");
        return s;
    }
    let _ = writeln!(s, "| # | Action | Verdict | Location | Change |\n| --- | --- | --- | --- | --- |");
    for (n, i) in plan.items.iter().enumerate() {
        let _ = writeln!(
            s,
            "| {} | {} | {} | `{}` | {} |",
            n + 1,
            i.action.as_str(),
            i.verdict.map(|v| v.as_str()).unwrap_or("-"),
            cell(&i.location()),
            cell(&i.summary)
        );
    }
    for (n, i) in plan.items.iter().enumerate() {
        let _ = writeln!(s, "\n## {}. {}\n", n + 1, i.summary);
        let _ = writeln!(s, "- Location: `{}`", i.location());
        let _ = writeln!(s, "- Action: {}", i.action.as_str());
        if let Some(p) = &i.proposed {
            let _ = writeln!(s, "- Proposed: `{}`", config_name(p));
        }
        if let Some(st) = &i.standard {
            let _ = writeln!(s, "- Standard: {st}");
        }
        if !i.rules.is_empty() {
            let _ = writeln!(s, "- Rules: {}", i.rules.iter().map(|r| format!("`{r}`")).collect::<Vec<_>>().join(", "));
        }
        let _ = writeln!(s, "\n{}", i.detail);
        if let (Some(b), Some(a)) = (&i.before, &i.after) {
            let _ = writeln!(s, "\n```diff\n-{b}\n+{a}\n```");
        }
        if !i.requires.is_empty() {
            let _ = writeln!(s, "\nRequires:\n");
            for r in &i.requires {
                let _ = writeln!(s, "- {r}");
            }
        }
        if !i.check.is_empty() {
            let _ = writeln!(s, "\nBefore applying:\n\n```bash\n{}\n```", i.check.join("\n"));
        }
        if !i.verify.is_empty() {
            let _ = writeln!(s, "\nAfter applying:\n\n```bash\n{}\n```", i.verify.join("\n"));
        }
    }
    if !plan.patch.is_empty() {
        let _ = writeln!(
            s,
            "\n## Applying\n\nThe edits above are one patch. From the directory the scan ran in:\n\n```bash\npatch -p0 --dry-run < remediation.patch\npatch -p0 < remediation.patch\n# undo\npatch -p0 -R < remediation.patch\n```"
        );
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn locate_directives() {
        let l = "        ssl_ecdh_curve      X25519:prime256v1;";
        assert_eq!(locate("server-config", l), Some((Family::Nginx, Target::Groups(28))));
        let l = "    SSLOpenSSLConfCmd Groups secp384r1:ffdhe2048";
        let Some((Family::Apache, Target::Groups(at))) = locate("server-config", l) else { panic!() };
        assert_eq!(&l[at..], "secp384r1:ffdhe2048");
        let l = "    bind :443 ssl crt /etc/haproxy/site.pem curves X448";
        let Some((Family::Haproxy, Target::Groups(at))) = locate("server-config", l) else { panic!() };
        assert_eq!(&l[at..], "X448");
        let l = "KexAlgorithms ^curve25519-sha256";
        let Some((Family::Ssh, Target::Kex(at))) = locate("server-config", l) else { panic!() };
        assert_eq!(&l[at..], "curve25519-sha256");
        assert_eq!(locate("server-config", "KexAlgorithms +diffie-hellman-group14-sha1"), Some((Family::Ssh, Target::KexAppend)));
        assert_eq!(locate("server-config", "KexAlgorithms -diffie-hellman-group14-sha1"), None);
        let l = "jdk.tls.namedGroups=x25519, secp256r1, \\";
        let Some((Family::Java, Target::Groups(at))) = locate("java-security", l) else { panic!() };
        assert_eq!(&l[at..], "x25519, secp256r1, \\");
        let l = "Groups = X25519:secp256r1";
        let Some((Family::OpensslCnf, Target::Groups(at))) = locate("openssl-cnf", l) else { panic!() };
        assert_eq!(&l[at..], "X25519:secp256r1");
        let l = "ssl_protocols TLSv1.2;  # old";
        let Some((Family::Nginx, Target::Protocols(end))) = locate("server-config", l) else { panic!() };
        assert_eq!(&l[..end], "ssl_protocols TLSv1.2");
    }

    #[test]
    fn insertion_keeps_list_style() {
        assert_eq!(insertion(Family::Nginx, Target::Groups(0), "X25519:prime256v1;", "X25519MLKEM768"), "X25519MLKEM768:");
        assert_eq!(insertion(Family::Java, Target::Groups(0), "x25519, secp256r1", "X25519MLKEM768"), "X25519MLKEM768, ");
        assert_eq!(insertion(Family::Java, Target::Groups(0), "x25519,secp256r1", "X25519MLKEM768"), "X25519MLKEM768,");
        assert_eq!(insertion(Family::OpensslCnf, Target::Groups(0), "*X25519/secp256r1", "X25519MLKEM768"), "*X25519MLKEM768/");
        assert_eq!(insertion(Family::Ssh, Target::Kex(0), "curve25519-sha256", "mlkem768x25519-sha256"), "mlkem768x25519-sha256,");
    }

    #[test]
    fn diff_merges_close_edits_and_keeps_crlf() {
        let text = "a\r\nb\r\nc\r\nd\r\ne\r\n";
        let mut e = BTreeMap::new();
        e.insert(2u32, "B".to_string());
        e.insert(4u32, "D".to_string());
        let d = unified_diff("x.conf", text, &e);
        assert_eq!(d.matches("@@").count(), 2, "one hunk");
        assert!(d.contains("-b\r\n+B\r\n"));
        assert!(d.contains("-d\r\n+D\r\n"));
        assert!(d.starts_with("--- x.conf\n+++ x.conf\n@@ -1,5 +1,5 @@\n"));
    }

    #[test]
    fn diff_marks_missing_final_newline() {
        let mut e = BTreeMap::new();
        e.insert(1u32, "B".to_string());
        let d = unified_diff("x.conf", "b", &e);
        assert_eq!(d, "--- x.conf\n+++ x.conf\n@@ -1,1 +1,1 @@\n-b\n\\ No newline at end of file\n+B\n\\ No newline at end of file\n");
    }
}
