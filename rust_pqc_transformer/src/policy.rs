//! Policy engine.
//!
//! A pure function: the same observations, the same bundle and the same evaluation
//! date always give the same verdicts. It does not read the clock, the network or the
//! file system. Missing evidence is `unknown`, never `allowed`.

use serde::{Deserialize, Serialize};
use std::collections::HashSet;

use crate::date::Date;
use crate::error::{Error, Result};
use crate::observation::{sha256_hex, Action, Observation, ObservationKind, Subject, Usage};
use crate::registry;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum VerdictResult {
    Allowed,
    Exception,
    Deprecated,
    Disallowed,
    Unknown,
}

impl VerdictResult {
    pub fn as_str(&self) -> &'static str {
        match self {
            VerdictResult::Allowed => "allowed",
            VerdictResult::Exception => "exception",
            VerdictResult::Deprecated => "deprecated",
            VerdictResult::Disallowed => "disallowed",
            VerdictResult::Unknown => "unknown",
        }
    }
}

/// What a rule says when it matches and no date has passed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum RuleVerdict {
    Allowed,
    Deprecated,
    Disallowed,
    Unknown,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BundleMeta {
    pub id: String,
    pub version: String,
    pub title: String,
    pub source: String,
    pub min_reader: String,
    #[serde(default)]
    pub provisional: bool,
    pub classes: Vec<String>,
    pub default_class: String,
    #[serde(default)]
    pub note: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Rule {
    pub id: String,
    #[serde(default)]
    pub family: Vec<String>,
    #[serde(default)]
    pub algorithm: Vec<String>,
    #[serde(default)]
    pub usage: Vec<Usage>,
    #[serde(default)]
    pub actions: Vec<Action>,
    #[serde(default)]
    pub classes: Vec<String>,
    #[serde(default)]
    pub verdict: Option<RuleVerdict>,
    #[serde(default)]
    pub deprecated_after: Option<Date>,
    #[serde(default)]
    pub disallowed_after: Option<Date>,
    pub cite: String,
    #[serde(default)]
    pub note: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct BundleFile {
    bundle: BundleMeta,
    #[serde(default, rename = "rule")]
    rules: Vec<Rule>,
}

/// A validated policy bundle.
#[derive(Clone, Debug)]
pub struct Bundle {
    pub meta: BundleMeta,
    pub rules: Vec<Rule>,
    /// SHA-256 of the bundle file bytes.
    pub digest: String,
}

/// Identifies the bundle that produced a verdict.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BundleRef {
    pub id: String,
    pub version: String,
    pub digest: String,
    pub provisional: bool,
}

impl Bundle {
    /// Parses and validates a bundle. `name` is used in error messages only.
    pub fn parse(name: &str, text: &str) -> Result<Self> {
        let err = |m: String| Error::Bundle { name: name.to_string(), message: m };
        let file: BundleFile = toml::from_str(text).map_err(|e| err(e.to_string()))?;
        let meta = file.bundle;
        if !reader_satisfies(crate::VERSION, &meta.min_reader) {
            return Err(err(format!(
                "requires reader {} or later, this is {}",
                meta.min_reader,
                crate::VERSION
            )));
        }
        if meta.classes.is_empty() || !meta.classes.contains(&meta.default_class) {
            return Err(err("default_class must be one of classes".into()));
        }
        let mut seen = HashSet::new();
        for r in &file.rules {
            if !seen.insert(r.id.as_str()) {
                return Err(err(format!("duplicate rule id `{}`", r.id)));
            }
            if r.family.is_empty() && r.algorithm.is_empty() {
                return Err(err(format!("rule `{}` names no family and no algorithm", r.id)));
            }
            for f in &r.family {
                if !registry::FAMILIES.contains(&f.as_str()) {
                    return Err(err(format!("rule `{}`: unknown family `{f}`", r.id)));
                }
            }
            for a in &r.algorithm {
                if registry::by_id(a).is_none() {
                    return Err(err(format!("rule `{}`: unknown algorithm `{a}`", r.id)));
                }
            }
            for c in &r.classes {
                if !meta.classes.contains(c) {
                    return Err(err(format!("rule `{}`: class `{c}` not declared", r.id)));
                }
            }
            if let (Some(dep), Some(dis)) = (r.deprecated_after, r.disallowed_after) {
                if dep > dis {
                    return Err(err(format!("rule `{}`: deprecated_after is after disallowed_after", r.id)));
                }
            }
            if r.cite.trim().is_empty() {
                return Err(err(format!("rule `{}` has no citation", r.id)));
            }
        }
        Ok(Bundle {
            meta,
            rules: file.rules,
            digest: sha256_hex(text.as_bytes()),
        })
    }

    pub fn reference(&self) -> BundleRef {
        BundleRef {
            id: self.meta.id.clone(),
            version: self.meta.version.clone(),
            digest: self.digest.clone(),
            provisional: self.meta.provisional,
        }
    }

    /// Resolves the system class to use, validating it against the bundle.
    pub fn class(&self, requested: Option<&str>) -> Result<String> {
        let c = requested.unwrap_or(&self.meta.default_class);
        if self.meta.classes.iter().any(|x| x == c) {
            Ok(c.to_string())
        } else {
            Err(Error::UnknownClass {
                class: c.to_string(),
                bundle: self.meta.id.clone(),
                defined: self.meta.classes.join(", "),
            })
        }
    }
}

/// `min_reader` is `major.minor`. The reader satisfies it if it is that version or later.
fn reader_satisfies(reader: &str, min: &str) -> bool {
    fn parts(v: &str) -> (u64, u64) {
        let mut it = v.split('.').map(|p| p.parse::<u64>().unwrap_or(0));
        (it.next().unwrap_or(0), it.next().unwrap_or(0))
    }
    parts(reader) >= parts(min)
}

/// An accepted, time-limited deviation, owned by a named person.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Exception {
    pub id: String,
    /// Matches observations whose path starts with this prefix.
    #[serde(default)]
    pub path_prefix: Option<String>,
    /// Matches observations about this registry algorithm id.
    #[serde(default)]
    pub algorithm: Option<String>,
    /// Matches observations belonging to this certificate fingerprint.
    #[serde(default)]
    pub certificate: Option<String>,
    pub owner: String,
    pub reason: String,
    pub expires: Date,
    pub approved_by: String,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ExceptionFile {
    #[serde(default, rename = "exception")]
    exceptions: Vec<Exception>,
}

pub fn parse_exceptions(text: &str) -> Result<Vec<Exception>> {
    let f: ExceptionFile = toml::from_str(text).map_err(|e| Error::Exceptions(e.to_string()))?;
    for x in &f.exceptions {
        if x.path_prefix.is_none() && x.algorithm.is_none() && x.certificate.is_none() {
            return Err(Error::Exceptions(format!(
                "exception `{}` must match on path_prefix, algorithm or certificate",
                x.id
            )));
        }
    }
    Ok(f.exceptions)
}

/// Everything the engine needs besides the observations. All of it is explicit.
#[derive(Clone, Debug)]
pub struct EvalContext {
    pub at: Date,
    pub system_class: String,
    pub exceptions: Vec<Exception>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Verdict {
    pub observation: String,
    pub result: VerdictResult,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rule: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cite: Option<String>,
    pub reason: String,
    /// The next date on which this verdict changes, if the rule states one.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub next_change: Option<Date>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub exception: Option<String>,
    pub bundle: BundleRef,
    pub evaluated_at: Date,
    pub system_class: String,
}

/// Evaluates every judged observation. Informational observations (certificates,
/// protocols, key material) get no verdict.
pub fn evaluate(observations: &[Observation], bundle: &Bundle, ctx: &EvalContext) -> Vec<Verdict> {
    observations
        .iter()
        .filter(|o| o.is_judged())
        .map(|o| evaluate_one(o, bundle, ctx))
        .collect()
}

fn evaluate_one(o: &Observation, bundle: &Bundle, ctx: &EvalContext) -> Verdict {
    let mut v = Verdict {
        observation: o.id.clone(),
        result: VerdictResult::Unknown,
        rule: None,
        cite: None,
        reason: String::new(),
        next_change: None,
        exception: None,
        bundle: bundle.reference(),
        evaluated_at: ctx.at,
        system_class: ctx.system_class.clone(),
    };

    if o.kind == ObservationKind::CollectFailed {
        v.reason = format!(
            "source could not be read: {}",
            o.note.as_deref().unwrap_or("no detail")
        );
        return v;
    }
    let Subject::Algorithm { seen, algorithm, usage, action, certificate, .. } = &o.subject else {
        v.reason = "not a judged observation".into();
        return v;
    };
    let Some(alg_id) = algorithm else {
        v.reason = format!("`{seen}` does not resolve to a known algorithm; it cannot be judged offline");
        return v;
    };
    let Some(entry) = registry::by_id(alg_id) else {
        v.reason = format!("registry has no entry `{alg_id}`");
        return v;
    };

    let mut best: Option<(u8, &Rule)> = None;
    for r in &bundle.rules {
        let by_alg = r.algorithm.iter().any(|a| a == entry.id);
        let by_fam = r.family.iter().any(|f| f == entry.family);
        if !(by_alg || by_fam) {
            continue;
        }
        if !r.usage.is_empty() && !r.usage.contains(usage) {
            continue;
        }
        if !r.actions.is_empty() {
            match action {
                Some(a) if r.actions.contains(a) => {}
                _ => continue,
            }
        }
        if !r.classes.is_empty() && !r.classes.contains(&ctx.system_class) {
            continue;
        }
        let score = (if by_alg { 4 } else { 0 })
            + (if r.classes.is_empty() { 0 } else { 2 })
            + (if r.actions.is_empty() { 0 } else { 1 });
        if best.is_none_or(|(s, _)| score > s) {
            best = Some((score, r));
        }
    }

    let Some((_, rule)) = best else {
        v.reason = format!(
            "no rule in bundle `{}` covers {} ({}) for {:?}{}",
            bundle.meta.id,
            entry.id,
            entry.family,
            usage,
            action.map(|a| format!(" / {a:?}")).unwrap_or_default()
        );
        return v;
    };

    let base = rule.verdict.unwrap_or(RuleVerdict::Allowed);
    let (result, reason, next) = match base {
        RuleVerdict::Unknown => (
            VerdictResult::Unknown,
            rule.note.clone().unwrap_or_else(|| "the rule leaves this undetermined".into()),
            None,
        ),
        RuleVerdict::Disallowed => (VerdictResult::Disallowed, "disallowed by rule".into(), None),
        base => {
            if rule.disallowed_after.is_some_and(|d| ctx.at > d) {
                (
                    VerdictResult::Disallowed,
                    format!("disallowed after {}", rule.disallowed_after.unwrap()),
                    None,
                )
            } else if base == RuleVerdict::Deprecated || rule.deprecated_after.is_some_and(|d| ctx.at > d) {
                let why = match rule.deprecated_after {
                    Some(d) if ctx.at > d => format!("deprecated after {d}"),
                    _ => "deprecated by rule".into(),
                };
                (VerdictResult::Deprecated, why, rule.disallowed_after)
            } else {
                let next = rule.deprecated_after.or(rule.disallowed_after);
                let why = match next {
                    Some(d) => format!("allowed until {d}"),
                    None => "allowed".into(),
                };
                (VerdictResult::Allowed, why, next)
            }
        }
    };
    v.result = result;
    v.reason = reason;
    v.next_change = next;
    v.rule = Some(rule.id.clone());
    v.cite = Some(rule.cite.clone());

    if matches!(v.result, VerdictResult::Deprecated | VerdictResult::Disallowed) {
        if let Some(x) = ctx.exceptions.iter().find(|x| exception_matches(x, o, entry.id, certificate.as_deref())) {
            if ctx.at <= x.expires {
                v.reason = format!(
                    "{} (underlying verdict: {}); exception `{}` by {} until {}: {}",
                    v.reason,
                    v.result.as_str(),
                    x.id,
                    x.owner,
                    x.expires,
                    x.reason
                );
                v.result = VerdictResult::Exception;
                v.exception = Some(x.id.clone());
                v.next_change = Some(x.expires);
            } else {
                v.reason = format!("{}; exception `{}` expired on {}", v.reason, x.id, x.expires);
            }
        }
    }
    v
}

fn exception_matches(x: &Exception, o: &Observation, alg: &str, cert: Option<&str>) -> bool {
    x.path_prefix.as_deref().is_none_or(|p| o.path.starts_with(p))
        && x.algorithm.as_deref().is_none_or(|a| a == alg)
        && x.certificate.as_deref().is_none_or(|c| Some(c) == cert)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::observation::Subject;

    fn obs(alg: &str, usage: Usage, action: Action) -> Observation {
        Observation::new(
            ObservationKind::FilePresent,
            "test",
            "x/y.pem",
            Some(1),
            None,
            Subject::Algorithm {
                seen: alg.into(),
                algorithm: Some(alg.into()),
                parameter: None,
                usage,
                action: Some(action),
                certificate: None,
            },
            None,
        )
    }

    const B: &str = r#"
[bundle]
id = "t"
version = "1"
title = "test"
source = "test"
min_reader = "0.1"
classes = ["general", "high"]
default_class = "general"

[[rule]]
id = "classical-sig"
family = ["RSA", "ECDSA"]
usage = ["signature"]
deprecated_after = "2030-12-31"
disallowed_after = "2035-12-31"
cite = "doc A"

[[rule]]
id = "classical-sig-high"
family = ["RSA", "ECDSA"]
usage = ["signature"]
classes = ["high"]
disallowed_after = "2031-12-31"
cite = "doc B"

[[rule]]
id = "mldsa"
family = ["ML-DSA"]
cite = "FIPS 204"

[[rule]]
id = "mldsa44-no"
algorithm = ["ML-DSA-44"]
verdict = "disallowed"
cite = "doc C"
"#;

    fn ctx(at: &str, class: &str) -> EvalContext {
        EvalContext { at: Date::parse(at).unwrap(), system_class: class.into(), exceptions: vec![] }
    }

    #[test]
    fn date_boundaries() {
        let b = Bundle::parse("t", B).unwrap();
        let o = [obs("RSA", Usage::Signature, Action::Sign)];
        let v = &evaluate(&o, &b, &ctx("2030-12-31", "general"))[0];
        assert_eq!(v.result, VerdictResult::Allowed);
        assert_eq!(v.next_change, Some(Date::parse("2030-12-31").unwrap()));
        let v = &evaluate(&o, &b, &ctx("2031-01-01", "general"))[0];
        assert_eq!(v.result, VerdictResult::Deprecated);
        assert_eq!(v.cite.as_deref(), Some("doc A"));
        let v = &evaluate(&o, &b, &ctx("2036-01-01", "general"))[0];
        assert_eq!(v.result, VerdictResult::Disallowed);
    }

    #[test]
    fn class_specific_rule_wins() {
        let b = Bundle::parse("t", B).unwrap();
        let o = [obs("ECDSA", Usage::Signature, Action::Sign)];
        let v = &evaluate(&o, &b, &ctx("2032-01-01", "high"))[0];
        assert_eq!(v.result, VerdictResult::Disallowed);
        assert_eq!(v.rule.as_deref(), Some("classical-sig-high"));
    }

    #[test]
    fn algorithm_rule_beats_family_rule() {
        let b = Bundle::parse("t", B).unwrap();
        let v = &evaluate(&[obs("ML-DSA-44", Usage::Signature, Action::Sign)], &b, &ctx("2026-12-08", "general"))[0];
        assert_eq!(v.result, VerdictResult::Disallowed);
        let v = &evaluate(&[obs("ML-DSA-65", Usage::Signature, Action::Sign)], &b, &ctx("2026-12-08", "general"))[0];
        assert_eq!(v.result, VerdictResult::Allowed);
    }

    #[test]
    fn uncovered_is_unknown_not_allowed() {
        let b = Bundle::parse("t", B).unwrap();
        let v = &evaluate(&[obs("X25519", Usage::KeyEstablishment, Action::Agree)], &b, &ctx("2026-12-08", "general"))[0];
        assert_eq!(v.result, VerdictResult::Unknown);
        assert!(v.rule.is_none());
    }

    #[test]
    fn unresolved_algorithm_is_unknown() {
        let b = Bundle::parse("t", B).unwrap();
        let mut o = obs("RSA", Usage::Signature, Action::Sign);
        if let Subject::Algorithm { algorithm, .. } = &mut o.subject {
            *algorithm = None;
        }
        assert_eq!(evaluate(&[o], &b, &ctx("2026-12-08", "general"))[0].result, VerdictResult::Unknown);
    }

    #[test]
    fn exceptions_apply_until_expiry() {
        let b = Bundle::parse("t", B).unwrap();
        let x = parse_exceptions(
            r#"
[[exception]]
id = "EX-1"
path_prefix = "x/"
algorithm = "RSA"
owner = "ops"
reason = "vendor appliance"
expires = "2032-06-30"
approved_by = "ciso"
"#,
        )
        .unwrap();
        let o = [obs("RSA", Usage::Signature, Action::Sign)];
        let mut c = ctx("2031-06-01", "general");
        c.exceptions = x.clone();
        assert_eq!(evaluate(&o, &b, &c)[0].result, VerdictResult::Exception);
        let mut c = ctx("2032-07-01", "general");
        c.exceptions = x;
        let v = &evaluate(&o, &b, &c)[0];
        assert_eq!(v.result, VerdictResult::Deprecated);
        assert!(v.reason.contains("expired"));
    }

    #[test]
    fn rejects_bad_bundles() {
        assert!(Bundle::parse("t", &B.replace("\"ECDSA\"]\nusage", "\"ECDSAA\"]\nusage")).is_err());
        assert!(Bundle::parse("t", &B.replace("min_reader = \"0.1\"", "min_reader = \"9.0\"")).is_err());
        assert!(Bundle::parse("t", &B.replace("id = \"mldsa\"", "id = \"classical-sig\"")).is_err());
        assert!(Bundle::parse("t", &B.replace("default_class = \"general\"", "default_class = \"x\"")).is_err());
    }

    #[test]
    fn same_input_same_output() {
        let b = Bundle::parse("t", B).unwrap();
        let o = [obs("RSA", Usage::Signature, Action::Sign), obs("ML-DSA-65", Usage::Signature, Action::Sign)];
        let c = ctx("2031-01-01", "general");
        assert_eq!(
            serde_json::to_string(&evaluate(&o, &b, &c)).unwrap(),
            serde_json::to_string(&evaluate(&o, &b, &c)).unwrap()
        );
    }
}
