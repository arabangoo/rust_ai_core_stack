//! Report for people. Long-lived confidentiality first: key establishment before
//! signatures, and disallowed before deprecated before unknown.

use std::collections::{BTreeMap, HashMap};
use std::fmt::Write;

use crate::observation::{Action, Observation, Subject, Usage};
use crate::policy::{Bundle, EvalContext, Verdict, VerdictResult};

fn rank(r: VerdictResult) -> u8 {
    match r {
        VerdictResult::Disallowed => 0,
        VerdictResult::Deprecated => 1,
        VerdictResult::Unknown => 2,
        VerdictResult::Exception => 3,
        VerdictResult::Allowed => 4,
    }
}

fn cell(s: &str) -> String {
    s.replace('|', "\\|").replace('\n', " ")
}

pub fn markdown(
    collected_at: &str,
    observations: &[Observation],
    verdicts: &[Verdict],
    bundle: &Bundle,
    ctx: &EvalContext,
) -> String {
    let obs: HashMap<&str, &Observation> = observations.iter().map(|o| (o.id.as_str(), o)).collect();
    let mut s = String::new();
    let code = crate::exit_code(verdicts);

    let _ = writeln!(s, "# Post-quantum transition report\n");
    let _ = writeln!(s, "| Item | Value |\n| --- | --- |");
    let _ = writeln!(s, "| Policy | `{}` version {} ({}) |", bundle.meta.id, bundle.meta.version, cell(&bundle.meta.title));
    let _ = writeln!(s, "| Policy digest | `{}` |", bundle.digest);
    let _ = writeln!(s, "| System class | `{}` |", ctx.system_class);
    let _ = writeln!(s, "| Evaluated at | {} |", ctx.at);
    let _ = writeln!(s, "| Collected at | {} |", collected_at);
    let _ = writeln!(s, "| Exit code | {} |", code);
    if bundle.meta.provisional {
        let _ = writeln!(
            s,
            "\n**Provisional policy.** This bundle encodes draft or secondary sources and is expected to be replaced.\n"
        );
    }

    let mut counts: BTreeMap<u8, (VerdictResult, usize)> = BTreeMap::new();
    for v in verdicts {
        counts.entry(rank(v.result)).or_insert((v.result, 0)).1 += 1;
    }
    let _ = writeln!(s, "\n## Summary\n\n| Verdict | Count |\n| --- | --- |");
    for (r, n) in counts.values() {
        let _ = writeln!(s, "| {} | {} |", r.as_str(), n);
    }

    let mut rows: Vec<(&Verdict, &Observation)> =
        verdicts.iter().filter_map(|v| obs.get(v.observation.as_str()).map(|o| (v, *o))).collect();
    rows.sort_by(|(va, oa), (vb, ob)| {
        let ua = matches!(oa.subject, Subject::Algorithm { usage: Usage::Signature, .. });
        let ub = matches!(ob.subject, Subject::Algorithm { usage: Usage::Signature, .. });
        (rank(va.result), ua, &oa.path, oa.line).cmp(&(rank(vb.result), ub, &ob.path, ob.line))
    });

    let attention: Vec<_> = rows.iter().filter(|(v, _)| v.result != VerdictResult::Allowed).collect();
    let _ = writeln!(s, "\n## Needs attention\n");
    if attention.is_empty() {
        let _ = writeln!(s, "Nothing. Every judged observation is allowed under this policy at this date.");
    } else {
        let _ = writeln!(s, "| Verdict | Algorithm | Usage | Location | Rule | Reason | Next change |\n| --- | --- | --- | --- | --- | --- | --- |");
        for (v, o) in attention {
            let (alg, usage) = describe(o);
            let _ = writeln!(
                s,
                "| {} | {} | {} | `{}` | {} | {} | {} |",
                v.result.as_str(),
                cell(&alg),
                usage,
                cell(&o.location()),
                v.rule.as_deref().map(|r| format!("`{r}`")).unwrap_or_default(),
                cell(&match &v.cite {
                    Some(c) => format!("{} ({c})", v.reason),
                    None => v.reason.clone(),
                }),
                v.next_change.map(|d| d.to_string()).unwrap_or_default()
            );
        }
    }

    let allowed: Vec<_> = rows.iter().filter(|(v, _)| v.result == VerdictResult::Allowed).collect();
    if !allowed.is_empty() {
        let _ = writeln!(s, "\n## Allowed\n\n| Algorithm | Usage | Location | Rule | Allowed until |\n| --- | --- | --- | --- | --- |");
        for (v, o) in allowed {
            let (alg, usage) = describe(o);
            let _ = writeln!(
                s,
                "| {} | {} | `{}` | `{}` | {} |",
                cell(&alg),
                usage,
                cell(&o.location()),
                v.rule.as_deref().unwrap_or(""),
                v.next_change.map(|d| d.to_string()).unwrap_or_else(|| "no date set".into())
            );
        }
    }

    // Certificates, grouped by fingerprint.
    let mut certs: BTreeMap<&str, (Vec<String>, &Subject)> = BTreeMap::new();
    for o in observations {
        if let Subject::Certificate { fingerprint, .. } = &o.subject {
            certs.entry(fingerprint).or_insert_with(|| (Vec::new(), &o.subject)).0.push(o.location());
        }
    }
    if !certs.is_empty() {
        let _ = writeln!(s, "\n## Certificates\n\n| Subject | Public key | Signature | Not after | Locations |\n| --- | --- | --- | --- | --- |");
        for (_, (locs, subj)) in certs {
            if let Subject::Certificate {
                subject, public_key, public_key_parameter, signature, signature_parameter, not_after, ..
            } = subj
            {
                let with = |a: &str, p: &Option<String>| match p {
                    Some(p) => format!("{a} ({p})"),
                    None => a.to_string(),
                };
                let _ = writeln!(
                    s,
                    "| {} | {} | {} | {} | {} |",
                    cell(subject),
                    with(public_key, public_key_parameter),
                    with(signature, signature_parameter),
                    not_after,
                    locs.iter().map(|l| format!("`{}`", cell(l))).collect::<Vec<_>>().join("<br>")
                );
            }
        }
    }

    let protos: Vec<_> = observations
        .iter()
        .filter_map(|o| match &o.subject {
            Subject::Protocol { version, .. } => Some((version.as_str(), o.location())),
            _ => None,
        })
        .collect();
    if !protos.is_empty() {
        let _ = writeln!(s, "\n## Protocol versions permitted by configuration\n\n| Version | Location |\n| --- | --- |");
        for (v, l) in protos {
            let _ = writeln!(s, "| {} | `{}` |", cell(v), cell(&l));
        }
    }

    let keys: Vec<_> = observations
        .iter()
        .filter_map(|o| match &o.subject {
            Subject::KeyMaterial { material, format } => Some((material, format, o.location())),
            _ => None,
        })
        .collect();
    if !keys.is_empty() {
        let _ = writeln!(s, "\n## Key material found (content not read)\n\n| Kind | Format | Location |\n| --- | --- | --- |");
        for (m, f, l) in keys {
            let _ = writeln!(s, "| {} | {} | `{}` |", m, cell(f), cell(&l));
        }
    }

    s
}

fn describe(o: &Observation) -> (String, &'static str) {
    match &o.subject {
        Subject::Algorithm { seen, algorithm, parameter, usage, action, .. } => {
            let mut a = algorithm.clone().unwrap_or_else(|| format!("unresolved `{seen}`"));
            if let Some(p) = parameter {
                a.push_str(&format!(" ({p})"));
            }
            let u = match (usage, action) {
                (Usage::KeyEstablishment, _) => "key establishment",
                (Usage::Signature, Some(Action::Verify)) => "signature (verify)",
                (Usage::Signature, Some(Action::Sign)) => "signature (sign)",
                (Usage::Signature, _) => "signature",
            };
            (a, u)
        }
        Subject::Unreadable => ("(source not read)".into(), "collection"),
        _ => (String::new(), ""),
    }
}
