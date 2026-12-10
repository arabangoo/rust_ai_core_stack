//! `pqct`: offline post-quantum transition engine: inventory, policy judgement and remediation plan.

use std::path::PathBuf;
use std::process::ExitCode;

use clap::{Parser, Subcommand};
use rust_pqc_transformer::{
    bundles, cbom, exit, exit_code, plan,
    policy::{self, Bundle, EvalContext},
    registry, report,
    scan::{self, ScanOptions},
    Date, Observation,
};

#[derive(Parser)]
#[command(name = "pqct", version, about = "Post-quantum transition engine: inventory, policy judgement and remediation plan, offline")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(clap::Args)]
struct Judgement {
    /// Built-in bundle id (see `pqct policy list`) or path to a bundle file.
    #[arg(long)]
    policy: String,
    /// Evaluation date, YYYY-MM-DD. Required: the tool never assumes today.
    #[arg(long)]
    at: String,
    /// System class defined by the bundle. Defaults to the bundle's default class.
    #[arg(long)]
    system_class: Option<String>,
    /// TOML file with time-limited exceptions.
    #[arg(long)]
    exceptions: Option<PathBuf>,
    /// Write a CycloneDX 1.7 CBOM here.
    #[arg(long)]
    cbom: Option<PathBuf>,
    /// Write the Markdown report here. Without --cbom, --report, --json, --plan or --patch the report goes to stdout.
    #[arg(long)]
    report: Option<PathBuf>,
    /// Write observations and verdicts as JSON here. With --plan or --patch it also holds the plan.
    #[arg(long)]
    json: Option<PathBuf>,
    /// Write the remediation plan (Markdown) here. Nothing is changed on disk.
    #[arg(long)]
    plan: Option<PathBuf>,
    /// Write the proposed edits as a unified diff here, for `patch -p0`. Nothing is changed on disk.
    #[arg(long)]
    patch: Option<PathBuf>,
}

#[derive(Subcommand)]
enum Command {
    /// Scan files and directories offline and judge what was found.
    Scan {
        #[arg(required = true)]
        paths: Vec<PathBuf>,
        #[command(flatten)]
        judgement: Judgement,
        /// Collection time to record (RFC 3339). Defaults to now. Set it for reproducible output.
        #[arg(long)]
        collected_at: Option<String>,
    },
    /// Judge a CycloneDX CBOM produced by another tool.
    Judge {
        cbom_file: PathBuf,
        #[command(flatten)]
        judgement: Judgement,
    },
    /// Look up the algorithm registry.
    Registry {
        #[command(subcommand)]
        command: RegistryCommand,
    },
    /// List or show built-in policy bundles.
    Policy {
        #[command(subcommand)]
        command: PolicyCommand,
    },
}

#[derive(Subcommand)]
enum RegistryCommand {
    /// Show one entry, by name, alias, OID (--oid) or TLS group code point (--tls-group 0x11EC).
    Show {
        name: Option<String>,
        #[arg(long)]
        oid: Option<String>,
        #[arg(long)]
        tls_group: Option<String>,
    },
    /// List all entries.
    List,
}

#[derive(Subcommand)]
enum PolicyCommand {
    List,
    Show { id: String },
}

fn main() -> ExitCode {
    match run(Cli::parse()) {
        Ok(code) => ExitCode::from(code as u8),
        Err(e) => {
            eprintln!("pqct: {e}");
            ExitCode::from(exit::USAGE as u8)
        }
    }
}

fn run(cli: Cli) -> Result<i32, Box<dyn std::error::Error>> {
    match cli.command {
        Command::Scan { paths, judgement, collected_at } => {
            let result = scan::scan(&paths, &ScanOptions { collected_at, ..ScanOptions::default() })?;
            judge_and_write(&result.collected_at, result.observations, &judgement)
        }
        Command::Judge { cbom_file, judgement } => {
            let text = std::fs::read_to_string(&cbom_file)?;
            let observations = cbom::import(&text)?;
            let collected_at = rust_pqc_transformer::date::now_timestamp();
            judge_and_write(&collected_at, observations, &judgement)
        }
        Command::Registry { command } => {
            match command {
                RegistryCommand::List => {
                    for e in registry::entries() {
                        println!("{:<38} {:<17} {:<20} {:?}", e.id, e.family, format!("{:?}", e.kind), e.tier);
                    }
                }
                RegistryCommand::Show { name, oid, tls_group } => {
                    let entry = if let Some(o) = oid {
                        registry::by_oid(&o).map(|(e, _)| e)
                    } else if let Some(g) = tls_group {
                        let code = u16::from_str_radix(g.trim_start_matches("0x").trim_start_matches("0X"), 16)?;
                        registry::by_tls_group(code)
                    } else if let Some(n) = name {
                        registry::by_name(&n)
                    } else {
                        return Err("give a name, --oid or --tls-group".into());
                    };
                    match entry {
                        Some(e) => println!("{}", serde_json::to_string_pretty(e)?),
                        None => {
                            eprintln!("pqct: not in the registry");
                            return Ok(exit::UNKNOWN);
                        }
                    }
                }
            }
            Ok(exit::ALLOWED)
        }
        Command::Policy { command } => {
            match command {
                PolicyCommand::List => {
                    for (id, text) in bundles::BUILTIN {
                        let b = Bundle::parse(id, text)?;
                        let p = if b.meta.provisional { " (provisional)" } else { "" };
                        println!("{:<16} {}{}  classes: {}", id, b.meta.title, p, b.meta.classes.join(", "));
                    }
                }
                PolicyCommand::Show { id } => {
                    let (_, text) = bundles::BUILTIN
                        .iter()
                        .find(|(b, _)| *b == id)
                        .ok_or_else(|| format!("no built-in bundle `{id}`"))?;
                    print!("{text}");
                }
            }
            Ok(exit::ALLOWED)
        }
    }
}

fn judge_and_write(collected_at: &str, observations: Vec<Observation>, j: &Judgement) -> Result<i32, Box<dyn std::error::Error>> {
    let bundle = bundles::load(&j.policy)?;
    let class = bundle.class(j.system_class.as_deref())?;
    let exceptions = match &j.exceptions {
        Some(p) => policy::parse_exceptions(&std::fs::read_to_string(p)?)?,
        None => Vec::new(),
    };
    let ctx = EvalContext { at: Date::parse(&j.at)?, system_class: class, exceptions };
    let verdicts = policy::evaluate(&observations, &bundle, &ctx);
    let remediation = (j.plan.is_some() || j.patch.is_some())
        .then(|| plan::build(&observations, &verdicts, &bundle, &ctx, &|p| std::fs::read(p).ok()));

    if let (Some(p), Some(r)) = (&j.plan, &remediation) {
        std::fs::write(p, plan::markdown(r, &bundle, &ctx))?;
    }
    if let (Some(p), Some(r)) = (&j.patch, &remediation) {
        std::fs::write(p, &r.patch)?;
    }
    if let Some(p) = &j.cbom {
        let doc = cbom::export(collected_at, &observations, &verdicts, &bundle, &ctx);
        std::fs::write(p, serde_json::to_string_pretty(&doc)? + "\n")?;
    }
    if let Some(p) = &j.json {
        let mut doc = serde_json::json!({
            "collected_at": collected_at,
            "policy": bundle.reference(),
            "evaluated_at": ctx.at,
            "system_class": ctx.system_class,
            "observations": observations,
            "verdicts": verdicts,
            "exit_code": exit_code(&verdicts),
        });
        if let Some(r) = &remediation {
            doc["plan"] = serde_json::to_value(&r.items)?;
        }
        std::fs::write(p, serde_json::to_string_pretty(&doc)? + "\n")?;
    }
    let text = report::markdown(collected_at, &observations, &verdicts, &bundle, &ctx);
    match &j.report {
        Some(p) => std::fs::write(p, text)?,
        None if j.cbom.is_none() && j.json.is_none() && remediation.is_none() => print!("{text}"),
        None => {}
    }
    Ok(exit_code(&verdicts))
}
