//! Policy bundles shipped inside the binary, so an air-gapped site needs no extra files.

use std::path::Path;

use crate::error::{Error, Result};
use crate::policy::Bundle;

/// `(id, file contents)` of every built-in bundle.
pub const BUILTIN: &[(&str, &str)] = &[
    ("us-nist-ir8547", include_str!("../bundles/us-nist-ir8547.toml")),
    ("us-federal-hva", include_str!("../bundles/us-federal-hva.toml")),
    ("us-cnsa-2.0", include_str!("../bundles/us-cnsa-2.0.toml")),
    ("uk-ncsc", include_str!("../bundles/uk-ncsc.toml")),
    ("eu-roadmap", include_str!("../bundles/eu-roadmap.toml")),
    ("kr-provisional", include_str!("../bundles/kr-provisional.toml")),
];

/// Loads a bundle by built-in id, or from a file path if the argument is not a built-in id.
pub fn load(name_or_path: &str) -> Result<Bundle> {
    if let Some((id, text)) = BUILTIN.iter().find(|(id, _)| *id == name_or_path) {
        return Bundle::parse(id, text);
    }
    let p = Path::new(name_or_path);
    if p.exists() {
        let text = std::fs::read_to_string(p).map_err(|e| Error::Io { path: p.to_path_buf(), source: e })?;
        return Bundle::parse(name_or_path, &text);
    }
    Err(Error::UnknownBundle(name_or_path.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_builtin_bundle_parses() {
        for (id, text) in BUILTIN {
            let b = Bundle::parse(id, text).unwrap_or_else(|e| panic!("{id}: {e}"));
            assert_eq!(&b.meta.id, id);
        }
    }
}
