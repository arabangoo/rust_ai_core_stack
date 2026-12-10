//! Python binding. Every function returns a JSON string, the same records the
//! command line writes with `--json`.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::{bundles, cbom, exit_code, policy, registry, scan, Date, EvalContext, Observation};

fn err(e: impl std::fmt::Display) -> PyErr {
    PyValueError::new_err(e.to_string())
}

fn judge(
    collected_at: &str,
    observations: Vec<Observation>,
    policy_name: &str,
    at: &str,
    system_class: Option<&str>,
    exceptions_toml: Option<&str>,
    output: &str,
) -> PyResult<String> {
    let bundle = bundles::load(policy_name).map_err(err)?;
    let class = bundle.class(system_class).map_err(err)?;
    let exceptions = match exceptions_toml {
        Some(t) => policy::parse_exceptions(t).map_err(err)?,
        None => Vec::new(),
    };
    let ctx = EvalContext { at: Date::parse(at).map_err(err)?, system_class: class, exceptions };
    let verdicts = policy::evaluate(&observations, &bundle, &ctx);
    let doc = match output {
        "cbom" => cbom::export(collected_at, &observations, &verdicts, &bundle, &ctx),
        "json" => serde_json::json!({
            "collected_at": collected_at,
            "policy": bundle.reference(),
            "evaluated_at": ctx.at,
            "system_class": ctx.system_class,
            "observations": observations,
            "verdicts": verdicts,
            "exit_code": exit_code(&verdicts),
        }),
        "report" => {
            return Ok(crate::report::markdown(collected_at, &observations, &verdicts, &bundle, &ctx));
        }
        "plan" | "plan-report" | "patch" => {
            let p = crate::plan::build(&observations, &verdicts, &bundle, &ctx, &|p| std::fs::read(p).ok());
            return match output {
                "plan-report" => Ok(crate::plan::markdown(&p, &bundle, &ctx)),
                "patch" => Ok(p.patch),
                _ => serde_json::to_string(&p).map_err(err),
            };
        }
        other => return Err(err(format!("output must be json, cbom, report, plan, plan-report or patch, not `{other}`"))),
    };
    serde_json::to_string(&doc).map_err(err)
}

/// Scans paths offline and judges the findings.
// Keyword arguments are the natural Python interface here.
#[allow(clippy::too_many_arguments)]
#[pyfunction]
#[pyo3(signature = (paths, policy, at, system_class=None, exceptions_toml=None, collected_at=None, output="json"))]
fn scan_paths(
    py: Python<'_>,
    paths: Vec<String>,
    policy: &str,
    at: &str,
    system_class: Option<&str>,
    exceptions_toml: Option<&str>,
    collected_at: Option<String>,
    output: &str,
) -> PyResult<String> {
    let result = py
        .detach(|| scan::scan(&paths, &scan::ScanOptions { collected_at, ..Default::default() }))
        .map_err(err)?;
    judge(&result.collected_at, result.observations, policy, at, system_class, exceptions_toml, output)
}

/// Judges a CycloneDX CBOM (as a JSON string) produced by another tool.
#[pyfunction]
#[pyo3(signature = (cbom_json, policy, at, system_class=None, exceptions_toml=None, output="json"))]
fn judge_cbom(
    cbom_json: &str,
    policy: &str,
    at: &str,
    system_class: Option<&str>,
    exceptions_toml: Option<&str>,
    output: &str,
) -> PyResult<String> {
    let observations = cbom::import(cbom_json).map_err(err)?;
    judge(&crate::date::now_timestamp(), observations, policy, at, system_class, exceptions_toml, output)
}

/// Looks up the algorithm registry by name, alias or OID. Returns JSON or None.
#[pyfunction]
fn registry_lookup(name: &str) -> PyResult<Option<String>> {
    let e = registry::by_name(name).or_else(|| registry::by_oid(name).map(|(e, _)| e));
    e.map(|e| serde_json::to_string(e).map_err(err)).transpose()
}

/// Ids of the built-in policy bundles.
#[pyfunction]
fn builtin_policies() -> Vec<&'static str> {
    bundles::BUILTIN.iter().map(|(id, _)| *id).collect()
}

#[pymodule]
fn rust_pqc_transformer(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", crate::VERSION)?;
    m.add_function(wrap_pyfunction!(scan_paths, m)?)?;
    m.add_function(wrap_pyfunction!(judge_cbom, m)?)?;
    m.add_function(wrap_pyfunction!(registry_lookup, m)?)?;
    m.add_function(wrap_pyfunction!(builtin_policies, m)?)?;
    Ok(())
}
