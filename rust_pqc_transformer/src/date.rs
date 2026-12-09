use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::fmt;

use crate::error::{Error, Result};

/// A calendar date `YYYY-MM-DD`. Ordering is chronological.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct Date(time::Date);

impl Date {
    pub fn parse(s: &str) -> Result<Self> {
        let fmt = time::macros::format_description!("[year]-[month]-[day]");
        time::Date::parse(s.trim(), &fmt)
            .map(Date)
            .map_err(|_| Error::InvalidDate(s.to_string()))
    }

    pub fn inner(&self) -> time::Date {
        self.0
    }
}

impl fmt::Display for Date {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let d = self.0;
        write!(f, "{:04}-{:02}-{:02}", d.year(), u8::from(d.month()), d.day())
    }
}

impl Serialize for Date {
    fn serialize<S: Serializer>(&self, s: S) -> std::result::Result<S::Ok, S::Error> {
        s.serialize_str(&self.to_string())
    }
}

impl<'de> Deserialize<'de> for Date {
    fn deserialize<D: Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        let s = String::deserialize(d)?;
        Date::parse(&s).map_err(serde::de::Error::custom)
    }
}

/// Validates an RFC 3339 timestamp and returns it normalised to UTC with seconds precision.
pub fn normalise_timestamp(s: &str) -> Result<String> {
    use time::format_description::well_known::Rfc3339;
    let t = time::OffsetDateTime::parse(s.trim(), &Rfc3339)
        .map_err(|_| Error::InvalidTimestamp(s.to_string()))?;
    let t = t
        .to_offset(time::UtcOffset::UTC)
        .replace_nanosecond(0)
        .expect("zero nanoseconds is always valid");
    Ok(t.format(&Rfc3339).expect("RFC 3339 formatting of a UTC time cannot fail"))
}

/// Current time as RFC 3339 UTC. Used only by the scanner to stamp collection time,
/// never by the policy engine.
pub fn now_timestamp() -> String {
    use time::format_description::well_known::Rfc3339;
    let t = time::OffsetDateTime::now_utc()
        .replace_nanosecond(0)
        .expect("zero nanoseconds is always valid");
    t.format(&Rfc3339).expect("RFC 3339 formatting of a UTC time cannot fail")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_and_orders() {
        let a = Date::parse("2030-12-31").unwrap();
        let b = Date::parse("2031-01-01").unwrap();
        assert!(a < b);
        assert_eq!(a.to_string(), "2030-12-31");
    }

    #[test]
    fn rejects_bad_dates() {
        assert!(Date::parse("2030-02-30").is_err());
        assert!(Date::parse("31/12/2030").is_err());
        assert!(Date::parse("").is_err());
    }

    #[test]
    fn normalises_timestamp() {
        assert_eq!(
            normalise_timestamp("2026-12-08T13:00:00+09:00").unwrap(),
            "2026-12-08T04:00:00Z"
        );
        assert!(normalise_timestamp("yesterday").is_err());
    }
}
