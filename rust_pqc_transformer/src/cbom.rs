//! CycloneDX 1.7 cryptography bill of materials: export, and import of CBOMs made by
//! other tools.
//!
//! Algorithm assets are split by parameter (RSA-2048 and RSA-3072 are different
//! assets) and carry the CycloneDX 1.7 `algorithmFamily`, `ellipticCurve`,
//! `parameterSetIdentifier`, `classicalSecurityLevel` and `nistQuantumSecurityLevel`
//! where they are known. Classical security levels follow NIST SP 800-57 Part 1
//! Rev. 5, Table 2.

use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, BTreeSet, HashMap};

use crate::error::{Error, Result};
use crate::observation::{sha256_hex, Action, Observation, ObservationKind, Subject, Usage};
use crate::policy::{Bundle, EvalContext, Verdict};
use crate::registry::{self, Entry, Kind};

/// Normalised parameter: `2048 bits` becomes `2048`; curves and hashes stay as they are.
fn norm_param(p: &Option<String>) -> Option<String> {
    p.as_ref().map(|p| p.trim_end_matches(" bits").trim().to_string()).filter(|p| !p.is_empty())
}

fn is_hash(p: &str) -> bool {
    p.starts_with("SHA") || p.starts_with("MD5")
}

/// `bom-ref` and display name of an algorithm asset.
fn alg_key(algorithm: &Option<String>, seen: &str, parameter: &Option<String>) -> (String, String) {
    let Some(id) = algorithm else {
        return (format!("alg:unresolved:{seen}"), seen.to_string());
    };
    match norm_param(parameter) {
        Some(p) if is_hash(&p) => (format!("alg:{id}:{p}"), format!("{id} with {p}")),
        Some(p) => (format!("alg:{id}:{p}"), format!("{id}-{p}")),
        None => (format!("alg:{id}"), id.clone()),
    }
}

/// CycloneDX 1.7 algorithm family, restricted to the enumeration in the 1.7.2 release of
/// `cryptography-defs.schema.json`. Families added after 1.7.2 (Composite-ML-DSA, HQC,
/// Falcon) are left out so that documents validate against the released schema.
fn cdx_family(e: &Entry) -> Option<&'static str> {
    Some(match e.family {
        "RSA" => match (e.id, e.kind) {
            ("RSASSA-PSS", _) => "RSASSA-PSS",
            (_, Kind::KeyTransport) => "RSAES-PKCS1",
            _ => "RSASSA-PKCS1",
        },
        "DSA" => "DSA",
        "ECDSA" => "ECDSA",
        "EdDSA" => "EdDSA",
        "ECDH" => "ECDH",
        "FFDH" => "FFDH",
        "ML-KEM" => "ML-KEM",
        "ML-DSA" => "ML-DSA",
        "SLH-DSA" => "SLH-DSA",
        "LMS" => "LMS",
        "XMSS" => "XMSS",
        _ => return None,
    })
}

/// CycloneDX 1.7 elliptic curve name (`ellipticCurvesEnum`).
fn cdx_curve(e: &Entry, param: Option<&str>) -> Option<&'static str> {
    let by_name = |c: &str| -> Option<&'static str> {
        Some(match c {
            "P-256" => "nist/P-256",
            "P-384" => "nist/P-384",
            "P-521" => "nist/P-521",
            "secp256k1" => "secg/secp256k1",
            "brainpoolP256r1" => "brainpool/brainpoolP256r1",
            "brainpoolP384r1" => "brainpool/brainpoolP384r1",
            "brainpoolP512r1" => "brainpool/brainpoolP512r1",
            _ => return None,
        })
    };
    match e.id {
        "X25519" => Some("other/Curve25519"),
        "X448" => Some("other/Curve448"),
        "Ed25519" => Some("other/Ed25519"),
        "Ed448" => Some("other/Ed448"),
        "ECDH-P256" => Some("nist/P-256"),
        "ECDH-P384" => Some("nist/P-384"),
        "ECDH-P521" => Some("nist/P-521"),
        "ECDH-secp256k1" => Some("secg/secp256k1"),
        "ECDSA" | "ECDH" => param.and_then(by_name),
        _ => None,
    }
}

/// Parameter set identifier, as CycloneDX describes it (key length, or the FIPS name suffix).
fn cdx_parameter_set(e: &Entry, param: Option<&str>) -> Option<String> {
    match e.family {
        "RSA" | "DSA" => param.filter(|p| p.chars().all(|c| c.is_ascii_digit())).map(str::to_string),
        "ML-KEM" => e.id.strip_prefix("ML-KEM-").map(str::to_string),
        "ML-DSA" => e.id.strip_prefix("ML-DSA-").map(str::to_string),
        "SLH-DSA" => e.id.strip_prefix("SLH-DSA-").map(str::to_string),
        "FFDH" => e.id.strip_prefix("FFDHE").map(str::to_string),
        _ => None,
    }
}

/// Classical security strength in bits, NIST SP 800-57 Part 1 Rev. 5 Table 2.
/// Sizes between table rows take the lower row.
fn classical_bits(e: &Entry, param: Option<&str>) -> Option<u32> {
    let ffc_ifc = |bits: u32| match bits {
        b if b >= 15360 => 256,
        b if b >= 7680 => 192,
        b if b >= 3072 => 128,
        b if b >= 2048 => 112,
        b if b >= 1024 => 80,
        _ => 0,
    };
    let curve = |c: &str| match c {
        "P-256" | "secp256k1" | "brainpoolP256r1" => Some(128),
        "P-384" | "brainpoolP384r1" => Some(192),
        "P-521" | "brainpoolP512r1" => Some(256),
        _ => None,
    };
    match e.id {
        "X25519" | "Ed25519" | "ECDH-P256" | "ECDH-secp256k1" => Some(128),
        "X448" | "Ed448" => Some(224),
        "ECDH-P384" => Some(192),
        "ECDH-P521" => Some(256),
        "ECDSA" | "ECDH" => param.and_then(curve),
        _ => match e.family {
            "RSA" | "DSA" => param.and_then(|p| p.parse().ok()).map(ffc_ifc),
            "FFDH" => e.id.strip_prefix("FFDHE").and_then(|b| b.parse().ok()).map(ffc_ifc),
            _ => None,
        },
    }
}

fn action_str(a: Action) -> &'static str {
    match a {
        Action::Generate => "generate",
        Action::Sign => "sign",
        Action::Verify => "verify",
        Action::Agree => "agree",
        Action::Encapsulate => "encapsulate",
        Action::Decapsulate => "decapsulate",
    }
}

fn crypto_function(a: Action) -> &'static str {
    match a {
        Action::Generate => "keygen",
        Action::Sign => "sign",
        Action::Verify => "verify",
        Action::Agree => "keyderive",
        Action::Encapsulate => "encapsulate",
        Action::Decapsulate => "decapsulate",
    }
}

fn usage_str(u: Usage) -> &'static str {
    match u {
        Usage::KeyEstablishment => "key-establishment",
        Usage::Signature => "signature",
    }
}

struct Comp {
    value: Map<String, Value>,
    occurrences: Vec<Value>,
    functions: BTreeSet<&'static str>,
    worst: Option<crate::policy::VerdictResult>,
    related: Vec<(String, String)>,
}

impl Comp {
    fn new(bom_ref: &str, name: &str, crypto: Value) -> Self {
        let mut value = Map::new();
        value.insert("type".into(), json!("cryptographic-asset"));
        value.insert("bom-ref".into(), json!(bom_ref));
        value.insert("name".into(), json!(name));
        value.insert("cryptoProperties".into(), crypto);
        Comp { value, occurrences: Vec::new(), functions: BTreeSet::new(), worst: None, related: Vec::new() }
    }
}

fn occurrence(o: &Observation, context: String) -> Value {
    let mut m = Map::new();
    m.insert("location".into(), json!(o.path));
    if let Some(l) = o.line {
        m.insert("line".into(), json!(l));
    }
    if !context.is_empty() {
        m.insert("additionalContext".into(), json!(context));
    }
    Value::Object(m)
}

/// Builds the CycloneDX `cryptoProperties` of an algorithm asset.
fn algorithm_crypto(entry: Option<&Entry>, param: Option<&str>) -> Value {
    let mut ap = Map::new();
    ap.insert("primitive".into(), json!(entry.map_or("unknown", |e| e.primitive)));
    if let Some(e) = entry {
        if let Some(f) = cdx_family(e) {
            ap.insert("algorithmFamily".into(), json!(f));
        }
        if let Some(c) = cdx_curve(e, param) {
            ap.insert("ellipticCurve".into(), json!(c));
        }
        if let Some(p) = cdx_parameter_set(e, param) {
            ap.insert("parameterSetIdentifier".into(), json!(p));
        }
        if let Some(b) = classical_bits(e, param) {
            ap.insert("classicalSecurityLevel".into(), json!(b));
        }
        if let Some(cat) = e.nist_category {
            ap.insert("nistQuantumSecurityLevel".into(), json!(cat));
        }
    }
    let mut cp = Map::new();
    cp.insert("assetType".into(), json!("algorithm"));
    cp.insert("algorithmProperties".into(), Value::Object(ap));
    if let Some(oid) = entry.and_then(|e| e.oid) {
        cp.insert("oid".into(), json!(oid));
    }
    Value::Object(cp)
}

/// Builds a CycloneDX 1.7 document. Verdicts are carried in `pqct:` properties and in
/// each occurrence's `additionalContext`, because CycloneDX has no verdict field.
pub fn export(
    collected_at: &str,
    observations: &[Observation],
    verdicts: &[Verdict],
    bundle: &Bundle,
    ctx: &EvalContext,
) -> Value {
    let by_obs: HashMap<&str, &Verdict> = verdicts.iter().map(|v| (v.observation.as_str(), v)).collect();
    let mut comps: BTreeMap<String, Comp> = BTreeMap::new();
    let mut failures: Vec<Value> = Vec::new();

    for o in observations {
        match &o.subject {
            Subject::Algorithm { seen, algorithm, parameter, usage, action, .. } => {
                let (r, name) = alg_key(algorithm, seen, parameter);
                let entry = algorithm.as_deref().and_then(registry::by_id);
                let param = norm_param(parameter);
                let c = comps.entry(r.clone()).or_insert_with(|| {
                    let mut c = Comp::new(&r, &name, algorithm_crypto(entry, param.as_deref()));
                    if let Some(e) = entry {
                        c.value.insert(
                            "properties".into(),
                            json!([
                                {"name": "pqct:algorithm", "value": e.id},
                                {"name": "pqct:family", "value": e.family},
                                {"name": "pqct:tier", "value": serde_json::to_value(e.tier).unwrap()},
                            ]),
                        );
                    }
                    c
                });
                if let Some(a) = action {
                    c.functions.insert(crypto_function(*a));
                }
                let v = by_obs.get(o.id.as_str());
                if let Some(v) = v {
                    c.worst = Some(c.worst.map_or(v.result, |w| w.max(v.result)));
                }
                let mut ctx_parts = vec![format!("usage={}", usage_str(*usage))];
                if let Some(a) = action {
                    ctx_parts.push(format!("action={}", action_str(*a)));
                }
                if algorithm.is_some() && seen != algorithm.as_deref().unwrap_or("") {
                    ctx_parts.push(format!("seen={seen}"));
                }
                if let Some(p) = parameter {
                    ctx_parts.push(format!("parameter={p}"));
                }
                if let Some(v) = v {
                    ctx_parts.push(format!("verdict={}", v.result.as_str()));
                    if let Some(rule) = &v.rule {
                        ctx_parts.push(format!("rule={rule}"));
                    }
                }
                ctx_parts.push(format!("observation={}", o.id));
                c.occurrences.push(occurrence(o, ctx_parts.join(" ")));
            }
            Subject::Certificate {
                fingerprint, tbs_sha256, subject, issuer, serial, not_before, not_after,
                public_key, public_key_parameter, signature, signature_parameter, file_extension,
            } => {
                let r = format!("cert:{fingerprint}");
                let c = comps.entry(r.clone()).or_insert_with(|| {
                    let pk = registry::by_id(public_key).map(|e| e.id.to_string());
                    let sig = registry::by_id(signature).map(|e| e.id.to_string());
                    let (pk_ref, _) = alg_key(&pk, public_key, public_key_parameter);
                    let (sig_ref, _) = alg_key(&sig, signature, signature_parameter);
                    let cp = json!({
                        "assetType": "certificate",
                        "certificateProperties": {
                            "subjectName": subject,
                            "issuerName": issuer,
                            "serialNumber": serial,
                            "notValidBefore": not_before,
                            "notValidAfter": not_after,
                            "certificateFormat": "X.509",
                            "certificateFileExtension": file_extension,
                            "fingerprint": {"alg": "SHA-256", "content": tbs_sha256}
                        }
                    });
                    let mut c = Comp::new(&r, subject, cp);
                    c.related = vec![("publicKeyAlgorithm".into(), pk_ref), ("signatureAlgorithm".into(), sig_ref)];
                    c.value.insert("properties".into(), json!([{"name": "pqct:sha256-der", "value": fingerprint}]));
                    c
                });
                c.occurrences.push(occurrence(o, format!("observation={}", o.id)));
            }
            Subject::Protocol { protocol, version } => {
                let r = format!("protocol:{protocol}:{version}");
                let c = comps.entry(r.clone()).or_insert_with(|| {
                    Comp::new(
                        &r,
                        &format!("{} {version}", protocol.to_uppercase()),
                        json!({"assetType": "protocol", "protocolProperties": {"type": protocol, "version": version}}),
                    )
                });
                c.occurrences.push(occurrence(o, o.note.clone().unwrap_or_default()));
            }
            Subject::KeyMaterial { material, format } => {
                let r = format!("material:{material}:{format}");
                let kind = if material == "private-key" { "private-key" } else { "other" };
                let c = comps.entry(r.clone()).or_insert_with(|| {
                    Comp::new(
                        &r,
                        &format!("{material} ({format})"),
                        json!({"assetType": "related-crypto-material",
                               "relatedCryptoMaterialProperties": {"type": kind, "format": format}}),
                    )
                });
                c.occurrences.push(occurrence(o, "content not read".into()));
            }
            Subject::Unreadable => {
                failures.push(json!({
                    "name": "pqct:collect-failed",
                    "value": format!("{}: {}", o.location(), o.note.as_deref().unwrap_or(""))
                }));
            }
        }
    }

    // Certificates point only at algorithm assets that exist in this document.
    let refs: BTreeSet<String> = comps.keys().cloned().collect();
    let components: Vec<Value> = comps
        .into_values()
        .map(|mut c| {
            if !c.functions.is_empty() {
                if let Some(ap) = c
                    .value
                    .get_mut("cryptoProperties")
                    .and_then(|cp| cp.get_mut("algorithmProperties"))
                    .and_then(Value::as_object_mut)
                {
                    ap.insert("cryptoFunctions".into(), json!(c.functions.iter().collect::<Vec<_>>()));
                }
            }
            let related: Vec<Value> = c
                .related
                .iter()
                .filter(|(_, r)| refs.contains(r))
                .map(|(t, r)| json!({"type": t, "ref": r}))
                .collect();
            if !related.is_empty() {
                if let Some(cert) = c
                    .value
                    .get_mut("cryptoProperties")
                    .and_then(|cp| cp.get_mut("certificateProperties"))
                    .and_then(Value::as_object_mut)
                {
                    cert.insert("relatedCryptographicAssets".into(), Value::Array(related));
                }
            }
            if let Some(w) = c.worst {
                let props = c.value.entry("properties").or_insert_with(|| json!([]));
                if let Some(a) = props.as_array_mut() {
                    a.push(json!({"name": "pqct:worst-verdict", "value": w.as_str()}));
                }
            }
            c.value.insert("evidence".into(), json!({"occurrences": c.occurrences}));
            Value::Object(c.value)
        })
        .collect();

    let r = bundle.reference();
    let code = crate::exit_code(verdicts);
    let mut meta_props = vec![
        json!({"name": "pqct:policy:id", "value": r.id}),
        json!({"name": "pqct:policy:version", "value": r.version}),
        json!({"name": "pqct:policy:digest", "value": r.digest}),
        json!({"name": "pqct:policy:provisional", "value": r.provisional.to_string()}),
        json!({"name": "pqct:evaluated-at", "value": ctx.at.to_string()}),
        json!({"name": "pqct:system-class", "value": ctx.system_class}),
        json!({"name": "pqct:exit-code", "value": code.to_string()}),
    ];
    meta_props.extend(failures);

    // A serial number derived from the content, so the same input gives the same document.
    let mut seed = format!("{}|{}|{}|{}", collected_at, r.digest, ctx.at, ctx.system_class);
    for o in observations {
        seed.push('|');
        seed.push_str(&o.id);
    }
    let serial = uuid_from_digest(&sha256_hex(seed.as_bytes()));

    json!({
        "bomFormat": "CycloneDX",
        "specVersion": "1.7",
        "serialNumber": format!("urn:uuid:{serial}"),
        "version": 1,
        "metadata": {
            "timestamp": collected_at,
            "tools": {"components": [{"type": "application", "name": "pqct", "version": crate::VERSION}]},
            "properties": meta_props
        },
        "components": components
    })
}

/// Formats the first 128 bits of a hex digest as an RFC 9562 UUID (version 8, custom).
fn uuid_from_digest(hex: &str) -> String {
    let mut h: Vec<char> = hex.chars().take(32).collect();
    h[12] = '8';
    h[16] = match h[16] {
        '0' | '4' | '8' | 'c' => '8',
        '1' | '5' | '9' | 'd' => '9',
        '2' | '6' | 'a' | 'e' => 'a',
        _ => 'b',
    };
    let s: String = h.into_iter().collect();
    format!("{}-{}-{}-{}-{}", &s[0..8], &s[8..12], &s[12..16], &s[16..20], &s[20..32])
}

/// Resolves an algorithm asset from another tool: OID first, then the name, then the
/// CycloneDX family with its parameter set, then the name without a trailing parameter.
fn resolve_foreign(name: &str, oid: Option<&str>, family: Option<&str>, paramset: Option<&str>) -> Option<&'static Entry> {
    if let Some(e) = oid.and_then(|o| registry::by_oid(o).map(|(e, _)| e)) {
        return Some(e);
    }
    if let Some(e) = registry::by_name(name) {
        return Some(e);
    }
    if let Some(f) = family {
        let ps = paramset.unwrap_or("");
        let id = match f {
            "ML-KEM" if !ps.is_empty() => format!("ML-KEM-{ps}"),
            "ML-DSA" if !ps.is_empty() => format!("ML-DSA-{ps}"),
            "SLH-DSA" if !ps.is_empty() => format!("SLH-DSA-{ps}"),
            "RSASSA-PKCS1" => "RSA".into(),
            "RSASSA-PSS" => "RSASSA-PSS".into(),
            "RSAES-PKCS1" | "RSAES-OAEP" => "RSA-KEX".into(),
            "ECDSA" => "ECDSA".into(),
            "ECDH" => "ECDH".into(),
            "FFDH" => "FFDH".into(),
            "DSA" => "DSA".into(),
            _ => String::new(),
        };
        if let Some(e) = registry::by_id(&id) {
            return Some(e);
        }
    }
    // "RSA-2048", "ECDSA-P256": drop trailing segments until something resolves.
    let parts: Vec<&str> = name.split(['-', '_']).collect();
    for n in (1..parts.len()).rev() {
        if let Some(e) = registry::by_name(&parts[..n].join("-")) {
            return Some(e);
        }
    }
    None
}

/// The parameter of a foreign algorithm asset. What `parameterSetIdentifier` means
/// depends on the asset: for a signature OID such as ecdsa-with-SHA256 it is the hash
/// length, not a key size, so the hash the OID names is used instead; a bare number on
/// an elliptic-curve algorithm does not say which curve and is dropped.
fn foreign_parameter(entry: Option<&Entry>, oid: Option<&str>, paramset: Option<&str>, curve: Option<&str>) -> Option<String> {
    if let Some((_, hash)) = oid.and_then(registry::by_oid) {
        if !hash.is_empty() {
            return Some(hash.to_string());
        }
    }
    let family = entry.map(|e| e.family).unwrap_or("");
    if let (Some(c), "ECDSA" | "ECDH") = (curve, family) {
        return Some(c.rsplit('/').next().unwrap_or(c).to_string());
    }
    let ps = paramset?;
    match family {
        "RSA" if ps.chars().all(|c| c.is_ascii_digit()) => Some(format!("{ps} bits")),
        "ECDSA" | "ECDH" | "EdDSA" => None,
        // The parameter set is already part of the registry id (ML-KEM-768).
        "ML-KEM" | "ML-DSA" | "SLH-DSA" => None,
        _ => Some(ps.to_string()),
    }
}

/// Reads a CycloneDX CBOM written by another tool (or by this one) and turns its
/// algorithm assets into observations of kind `imported`.
pub fn import(text: &str) -> Result<Vec<Observation>> {
    let doc: Value = serde_json::from_str(text).map_err(|e| Error::CbomInput(e.to_string()))?;
    if doc.get("bomFormat").and_then(Value::as_str) != Some("CycloneDX") {
        return Err(Error::CbomInput("bomFormat is not CycloneDX".into()));
    }
    let tool = doc
        .pointer("/metadata/tools/components/0/name")
        .or_else(|| doc.pointer("/metadata/tools/0/name"))
        .and_then(Value::as_str)
        .unwrap_or("unknown-tool");
    let collector = format!("import:{tool}");
    let mut out = Vec::new();
    let comps = doc.get("components").and_then(Value::as_array).cloned().unwrap_or_default();
    for c in &comps {
        if c.get("type").and_then(Value::as_str) != Some("cryptographic-asset") {
            continue;
        }
        let Some(cp) = c.get("cryptoProperties") else { continue };
        if cp.get("assetType").and_then(Value::as_str) != Some("algorithm") {
            continue;
        }
        let name = c.get("name").and_then(Value::as_str).unwrap_or("");
        let oid = cp.get("oid").and_then(Value::as_str);
        let family = cp.pointer("/algorithmProperties/algorithmFamily").and_then(Value::as_str);
        let paramset = cp.pointer("/algorithmProperties/parameterSetIdentifier").and_then(Value::as_str);
        let curve = cp
            .pointer("/algorithmProperties/ellipticCurve")
            .or_else(|| cp.pointer("/algorithmProperties/curve"))
            .and_then(Value::as_str);
        // Our own export names the registry id in a property; prefer it.
        let own_id = c
            .get("properties")
            .and_then(Value::as_array)
            .and_then(|ps| ps.iter().find(|p| p.get("name").and_then(Value::as_str) == Some("pqct:algorithm")))
            .and_then(|p| p.get("value").and_then(Value::as_str));
        let entry = own_id.and_then(registry::by_id).or_else(|| resolve_foreign(name, oid, family, paramset));
        let primitive = cp.pointer("/algorithmProperties/primitive").and_then(Value::as_str).unwrap_or("");
        let default_usage = match primitive {
            "signature" => Some(Usage::Signature),
            "kem" | "key-agree" | "pke" => Some(Usage::KeyEstablishment),
            _ => match entry.map(|e| e.primitive) {
                Some("signature") => Some(Usage::Signature),
                Some("kem" | "key-agree" | "pke") => Some(Usage::KeyEstablishment),
                _ => None,
            },
        };
        let functions: Vec<&str> = cp
            .pointer("/algorithmProperties/cryptoFunctions")
            .and_then(Value::as_array)
            .map(|a| a.iter().filter_map(Value::as_str).collect())
            .unwrap_or_default();
        let default_action = if functions.len() == 1 { action_from_function(functions[0]) } else { None };

        let occs = c.pointer("/evidence/occurrences").and_then(Value::as_array).cloned().unwrap_or_default();
        let placeholder = vec![json!({"location": format!("(component {name})")})];
        let occs = if occs.is_empty() { placeholder } else { occs };
        for occ in occs {
            let path = occ.get("location").and_then(Value::as_str).unwrap_or("").to_string();
            let line = occ.get("line").and_then(Value::as_u64).map(|l| l as u32);
            let context = occ.get("additionalContext").and_then(Value::as_str).unwrap_or("");
            let usage = field(context, "usage")
                .and_then(|u| match u.as_str() {
                    "key-establishment" => Some(Usage::KeyEstablishment),
                    "signature" => Some(Usage::Signature),
                    _ => None,
                })
                .or(default_usage);
            let Some(usage) = usage else { continue }; // symmetric or unknown primitive: not judged
            let action = field(context, "action").and_then(|a| action_from_str(&a)).or(default_action);
            let parameter = field(context, "parameter").or_else(|| foreign_parameter(entry, oid, paramset, curve));
            let seen = field(context, "seen")
                .or_else(|| oid.map(str::to_string))
                .or_else(|| entry.map(|e| e.id.to_string()))
                .unwrap_or_else(|| name.to_string());
            out.push(Observation::new(
                ObservationKind::Imported,
                &collector,
                &path,
                line,
                None,
                Subject::Algorithm {
                    seen,
                    algorithm: entry.map(|e| e.id.to_string()),
                    parameter,
                    usage,
                    action,
                    certificate: None,
                },
                Some(format!("reported by {tool}")),
            ));
        }
    }
    // Collection failures recorded by this tool travel in metadata properties. They are
    // carried back so that re-judging a CBOM cannot turn "could not read" into a pass.
    let props = doc.pointer("/metadata/properties").and_then(Value::as_array).cloned().unwrap_or_default();
    for p in props {
        if p.get("name").and_then(Value::as_str) != Some("pqct:collect-failed") {
            continue;
        }
        let value = p.get("value").and_then(Value::as_str).unwrap_or("");
        let (loc, why) = value.split_once(": ").unwrap_or((value, ""));
        let (path, line) = match loc.rsplit_once(':') {
            Some((p, l)) if !l.is_empty() && l.chars().all(|c| c.is_ascii_digit()) => (p, l.parse::<u32>().ok()),
            _ => (loc, None),
        };
        out.push(Observation::new(
            ObservationKind::CollectFailed,
            &collector,
            path,
            line,
            None,
            Subject::Unreadable,
            Some(why.to_string()),
        ));
    }
    out.sort_by(|a, b| (&a.path, a.line, &a.id).cmp(&(&b.path, b.line, &b.id)));
    out.dedup_by(|a, b| a.id == b.id);
    Ok(out)
}

/// Reads `key=value` out of an `additionalContext` string. A value runs until the
/// next `name=` token, so `parameter=2048 bits` keeps its space.
fn field(context: &str, key: &str) -> Option<String> {
    let toks: Vec<&str> = context.split(' ').collect();
    let pat = format!("{key}=");
    let i = toks.iter().position(|t| t.starts_with(&pat))?;
    let mut v = toks[i][pat.len()..].to_string();
    for t in &toks[i + 1..] {
        if t.contains('=') {
            break;
        }
        v.push(' ');
        v.push_str(t);
    }
    Some(v)
}

fn action_from_str(s: &str) -> Option<Action> {
    Some(match s {
        "generate" => Action::Generate,
        "sign" => Action::Sign,
        "verify" => Action::Verify,
        "agree" => Action::Agree,
        "encapsulate" => Action::Encapsulate,
        "decapsulate" => Action::Decapsulate,
        _ => return None,
    })
}

fn action_from_function(s: &str) -> Option<Action> {
    Some(match s {
        "keygen" | "generate" => Action::Generate,
        "sign" => Action::Sign,
        "verify" => Action::Verify,
        "keyderive" => Action::Agree,
        "encapsulate" => Action::Encapsulate,
        "decapsulate" => Action::Decapsulate,
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_context_fields() {
        let c = "usage=signature action=sign parameter=2048 bits verdict=allowed rule=r observation=obs-1";
        assert_eq!(field(c, "usage").as_deref(), Some("signature"));
        assert_eq!(field(c, "action").as_deref(), Some("sign"));
        assert_eq!(field(c, "parameter").as_deref(), Some("2048 bits"));
        assert_eq!(field(c, "missing"), None);
    }

    #[test]
    fn imports_a_foreign_cbom() {
        let doc = r#"{
          "bomFormat": "CycloneDX", "specVersion": "1.6",
          "metadata": {"tools": {"components": [{"type": "application", "name": "cbomkit-theia"}]}},
          "components": [
            {"type": "cryptographic-asset", "name": "RSA-2048",
             "cryptoProperties": {"assetType": "algorithm", "oid": "1.2.840.113549.1.1.1",
               "algorithmProperties": {"primitive": "signature", "cryptoFunctions": ["sign"]}},
             "evidence": {"occurrences": [{"location": "etc/ssl/a.pem", "line": 3}]}},
            {"type": "cryptographic-asset", "name": "ML-KEM",
             "cryptoProperties": {"assetType": "algorithm",
               "algorithmProperties": {"primitive": "kem", "algorithmFamily": "ML-KEM", "parameterSetIdentifier": "768"}}},
            {"type": "cryptographic-asset", "name": "ECDSA-P384",
             "cryptoProperties": {"assetType": "algorithm", "algorithmProperties": {"primitive": "signature"}}},
            {"type": "cryptographic-asset", "name": "AES128-GCM",
             "cryptoProperties": {"assetType": "algorithm", "algorithmProperties": {"primitive": "ae"}}}
          ]
        }"#;
        let obs = import(doc).unwrap();
        let algs: Vec<_> = obs
            .iter()
            .map(|o| match &o.subject {
                Subject::Algorithm { algorithm, .. } => algorithm.clone(),
                _ => None,
            })
            .collect();
        assert_eq!(obs.len(), 3, "{algs:?}");
        assert!(algs.contains(&Some("RSA".into())));
        assert!(algs.contains(&Some("ML-KEM-768".into())));
        assert!(algs.contains(&Some("ECDSA".into())));
        assert!(obs.iter().all(|o| o.kind == ObservationKind::Imported));
    }

    #[test]
    fn foreign_parameters_keep_their_meaning() {
        // Shapes written by CBOMkit-theia 1.2 for an ECDSA P-256 certificate and an RSA one.
        let doc = r#"{
          "bomFormat": "CycloneDX", "specVersion": "1.6",
          "components": [
            {"type": "cryptographic-asset", "name": "ECDSA-SHA256",
             "cryptoProperties": {"assetType": "algorithm", "oid": "1.2.840.10045.4.3.2",
               "algorithmProperties": {"primitive": "signature", "parameterSetIdentifier": "256"}}},
            {"type": "cryptographic-asset", "name": "ECDSA",
             "cryptoProperties": {"assetType": "algorithm", "oid": "1.2.840.10045.2.1",
               "algorithmProperties": {"primitive": "signature", "parameterSetIdentifier": "256"}}},
            {"type": "cryptographic-asset", "name": "ECDH",
             "cryptoProperties": {"assetType": "algorithm",
               "algorithmProperties": {"primitive": "key-agree", "algorithmFamily": "ECDH", "ellipticCurve": "nist/P-384"}}},
            {"type": "cryptographic-asset", "name": "RSA",
             "cryptoProperties": {"assetType": "algorithm", "oid": "1.2.840.113549.1.1.1",
               "algorithmProperties": {"primitive": "signature", "parameterSetIdentifier": "2048"}}},
            {"type": "cryptographic-asset", "name": "ML-DSA-65",
             "cryptoProperties": {"assetType": "algorithm", "oid": "2.16.840.1.101.3.4.3.18",
               "algorithmProperties": {"primitive": "signature", "parameterSetIdentifier": "65"}}}
          ]
        }"#;
        // import() returns observations in a stable sorted order.
        let params: Vec<_> = import(doc)
            .unwrap()
            .into_iter()
            .map(|o| match o.subject {
                Subject::Algorithm { algorithm, parameter, .. } => (algorithm.unwrap_or_default(), parameter),
                _ => unreachable!(),
            })
            .collect();
        assert_eq!(
            params,
            [
                ("ECDH".to_string(), Some("P-384".to_string())),
                ("ECDSA".to_string(), None),
                ("ECDSA".to_string(), Some("SHA-256".to_string())),
                ("ML-DSA-65".to_string(), None),
                ("RSA".to_string(), Some("2048 bits".to_string())),
            ]
        );
    }

    #[test]
    fn rejects_non_cyclonedx() {
        assert!(import(r#"{"spdxVersion": "SPDX-2.3"}"#).is_err());
    }

    #[test]
    fn enrichment_values() {
        let rsa = registry::by_id("RSA").unwrap();
        assert_eq!(classical_bits(rsa, Some("2048")), Some(112));
        assert_eq!(classical_bits(rsa, Some("4096")), Some(128));
        assert_eq!(cdx_family(rsa), Some("RSASSA-PKCS1"));
        assert_eq!(cdx_family(registry::by_id("RSA-KEX").unwrap()), Some("RSAES-PKCS1"));
        let ec = registry::by_id("ECDSA").unwrap();
        assert_eq!(cdx_curve(ec, Some("P-384")), Some("nist/P-384"));
        assert_eq!(classical_bits(ec, Some("P-384")), Some(192));
        assert_eq!(cdx_parameter_set(registry::by_id("ML-KEM-768").unwrap(), None).as_deref(), Some("768"));
        assert_eq!(cdx_parameter_set(registry::by_id("SLH-DSA-SHA2-128s").unwrap(), None).as_deref(), Some("SHA2-128s"));
        assert_eq!(cdx_curve(registry::by_id("X25519").unwrap(), None), Some("other/Curve25519"));
        assert_eq!(cdx_family(registry::by_id("X25519MLKEM768").unwrap()), None);
    }

    #[test]
    fn every_family_and_curve_is_in_the_released_schema() {
        let defs: Value =
            serde_json::from_str(include_str!("../tests/schema/cryptography-defs.schema.json")).unwrap();
        let fams: Vec<&str> = defs["definitions"]["algorithmFamiliesEnum"]["enum"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(Value::as_str)
            .collect();
        let curves: Vec<&str> = defs["definitions"]["ellipticCurvesEnum"]["enum"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(Value::as_str)
            .collect();
        for e in registry::entries() {
            if let Some(f) = cdx_family(e) {
                assert!(fams.contains(&f), "{} maps to {f}, not in CycloneDX 1.7.2", e.id);
            }
            for p in [None, Some("P-256"), Some("P-384"), Some("P-521"), Some("secp256k1"), Some("brainpoolP256r1")] {
                if let Some(c) = cdx_curve(e, p) {
                    assert!(curves.contains(&c), "{} maps to curve {c}, not in CycloneDX 1.7.2", e.id);
                }
            }
        }
    }

    #[test]
    fn uuid_is_well_formed() {
        let u = uuid_from_digest(&sha256_hex(b"x"));
        assert_eq!(u.len(), 36);
        assert_eq!(&u[14..15], "8");
        assert!(matches!(&u[19..20], "8" | "9" | "a" | "b"));
    }
}
