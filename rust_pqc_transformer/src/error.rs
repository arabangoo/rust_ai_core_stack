use std::path::PathBuf;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("invalid date `{0}`: expected YYYY-MM-DD")]
    InvalidDate(String),

    #[error("cannot read {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    #[error("policy bundle `{name}`: {message}")]
    Bundle { name: String, message: String },

    #[error("unknown built-in policy bundle `{0}` (run `pqct policy list`)")]
    UnknownBundle(String),

    #[error("system class `{class}` is not defined by bundle `{bundle}` (defined: {defined})")]
    UnknownClass {
        class: String,
        bundle: String,
        defined: String,
    },

    #[error("exceptions file: {0}")]
    Exceptions(String),

    #[error("CBOM input: {0}")]
    CbomInput(String),

    #[error("invalid timestamp `{0}`: expected RFC 3339")]
    InvalidTimestamp(String),
}

pub type Result<T> = std::result::Result<T, Error>;
