//! rust_pqc_transformer: post-quantum transition inventory and policy judgement.
//!
//! The crate does three things and nothing else:
//!
//! 1. [`scan`] reads certificate files and TLS configuration files offline and records
//!    [`Observation`]s. It never opens private keys or key stores.
//! 2. [`policy`] evaluates observations against a [`Bundle`] of published transition rules
//!    at an evaluation date the caller passes in. The engine never reads the clock.
//! 3. [`cbom`] and [`report`] turn observations and verdicts into a CycloneDX 1.7
//!    cryptography bill of materials and a human-readable report.
//!
//! It does not implement or call any cryptographic algorithm.

pub mod bundles;
pub mod cbom;
pub mod date;
pub mod error;
pub mod observation;
pub mod policy;
pub mod registry;
pub mod report;
pub mod scan;

#[cfg(feature = "python")]
mod python;

pub use date::Date;
pub use error::{Error, Result};
pub use observation::{Action, Observation, ObservationKind, Subject, Usage};
pub use policy::{Bundle, EvalContext, Exception, Verdict, VerdictResult};

/// Version of this library, used for `min_reader` checks in policy bundles.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// Exit codes shared by the command line tool and the Python binding.
pub mod exit {
    /// Every judged observation is allowed (or covered by an unexpired exception).
    pub const ALLOWED: i32 = 0;
    /// At least one deprecated, none disallowed, nothing unknown.
    pub const DEPRECATED: i32 = 10;
    /// At least one disallowed, nothing unknown.
    pub const DISALLOWED: i32 = 20;
    /// At least one unknown verdict or collection failure.
    pub const UNKNOWN: i32 = 30;
    /// Usage or input error (bad arguments, unreadable bundle).
    pub const USAGE: i32 = 2;
}

/// Exit code for a set of verdicts. `unknown` (including collection failures) wins,
/// so that a pipeline cannot pass because a source could not be read.
pub fn exit_code(verdicts: &[Verdict]) -> i32 {
    let mut code = exit::ALLOWED;
    for v in verdicts {
        let c = match v.result {
            VerdictResult::Allowed | VerdictResult::Exception => exit::ALLOWED,
            VerdictResult::Deprecated => exit::DEPRECATED,
            VerdictResult::Disallowed => exit::DISALLOWED,
            VerdictResult::Unknown => exit::UNKNOWN,
        };
        code = code.max(c);
    }
    code
}
