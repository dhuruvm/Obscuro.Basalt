#![forbid(unsafe_code)]

//! `basalt-core` defines the foundational domain types, boundary validators,
//! SHA-256 content digests, RFC 8785 JSON Canonicalization Scheme (JCS), and
//! SQL:2011 / Snodgrass bi-temporal interval algebra for the Basalt memory integrity plane.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use chrono::{DateTime, Utc};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use sha2::{Digest, Sha256};
use thiserror::Error;
use uuid::Uuid;

/// Maximum length in bytes for identifiers (tenant IDs, record IDs, principal IDs).
pub const MAX_IDENTIFIER_LEN: usize = 256;
/// Maximum length in bytes for short schema fields (subjects, predicates, policy tags).
pub const MAX_FIELD_LEN: usize = 512;
/// Maximum length in bytes for text summaries stored in canonical records.
pub const MAX_SUMMARY_LEN: usize = 16_384;
/// Default maximum evidence payload size (16 MiB).
pub const DEFAULT_MAX_EVIDENCE_BYTES: usize = 16 * 1024 * 1024;

#[derive(Debug, Error, PartialEq, Eq)]
pub enum CoreError {
    #[error("invalid identifier for `{field}`: {reason}")]
    InvalidIdentifier { field: &'static str, reason: String },

    #[error("invalid field `{field}`: {reason}")]
    InvalidField { field: &'static str, reason: String },

    #[error("invalid temporal interval: {0}")]
    InvalidTemporalInterval(String),

    #[error("invalid hex digest: {0}")]
    InvalidDigest(String),

    #[error("non-finite floating point value rejected at schema boundary")]
    NonFiniteFloat,

    #[error("JSON canonicalization failed: {0}")]
    CanonicalizationError(String),
}

/// Validates an identifier at a trust boundary: non-empty, bounded length, no control chars or whitespace-only values.
pub fn validate_identifier(field: &'static str, value: &str) -> Result<(), CoreError> {
    if value.is_empty() || value.trim().is_empty() {
        return Err(CoreError::InvalidIdentifier {
            field,
            reason: "must not be empty".to_string(),
        });
    }
    if value.len() > MAX_IDENTIFIER_LEN {
        return Err(CoreError::InvalidIdentifier {
            field,
            reason: format!("exceeds maximum length of {MAX_IDENTIFIER_LEN} bytes"),
        });
    }
    if value.chars().any(|c| c.is_control()) {
        return Err(CoreError::InvalidIdentifier {
            field,
            reason: "must not contain ASCII or Unicode control characters".to_string(),
        });
    }
    Ok(())
}

/// Validates a bounded text field, forbidding NUL and non-whitespace control characters.
pub fn validate_text_field(
    field: &'static str,
    value: &str,
    max_len: usize,
) -> Result<(), CoreError> {
    if value.is_empty() || value.trim().is_empty() {
        return Err(CoreError::InvalidField {
            field,
            reason: "must not be empty".to_string(),
        });
    }
    if value.len() > max_len {
        return Err(CoreError::InvalidField {
            field,
            reason: format!("exceeds maximum length of {max_len} bytes"),
        });
    }
    if value
        .chars()
        .any(|c| c.is_control() && c != '\n' && c != '\r' && c != '\t')
    {
        return Err(CoreError::InvalidField {
            field,
            reason: "contains disallowed control characters".to_string(),
        });
    }
    Ok(())
}

macro_rules! define_typed_id {
    ($name:ident, $field_label:literal, $prefix:literal) => {
        #[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
        #[serde(transparent)]
        pub struct $name(String);

        impl $name {
            pub fn new(raw: impl Into<String>) -> Result<Self, CoreError> {
                let s = raw.into();
                validate_identifier($field_label, &s)?;
                Ok(Self(s))
            }

            pub fn generate() -> Self {
                Self(format!("{}_{}", $prefix, Uuid::new_v4().simple()))
            }

            pub fn as_str(&self) -> &str {
                &self.0
            }
        }

        impl fmt::Display for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str(&self.0)
            }
        }
    };
}

define_typed_id!(TenantId, "tenant_id", "ten");
define_typed_id!(EvidenceId, "evidence_id", "ev");
define_typed_id!(RecordId, "record_id", "rec");
define_typed_id!(SubjectId, "subject_id", "sub");
define_typed_id!(PrincipalId, "principal_id", "prn");

/// A FIPS 180-4 SHA-256 32-byte cryptographic digest serialized deterministically as 64 lowercase hex characters.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Sha256Digest([u8; 32]);

impl Sha256Digest {
    pub const ZERO: Self = Self([0u8; 32]);

    pub fn from_bytes(bytes: [u8; 32]) -> Self {
        Self(bytes)
    }

    pub fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }

    pub fn compute(data: &[u8]) -> Self {
        let mut hasher = Sha256::new();
        hasher.update(data);
        let out = hasher.finalize();
        let mut arr = [0u8; 32];
        arr.copy_from_slice(&out);
        Self(arr)
    }

    pub fn compute_domain_separated(domain_prefix: u8, parts: &[&[u8]]) -> Self {
        let mut hasher = Sha256::new();
        hasher.update([domain_prefix]);
        for part in parts {
            hasher.update(part);
        }
        let out = hasher.finalize();
        let mut arr = [0u8; 32];
        arr.copy_from_slice(&out);
        Self(arr)
    }

    pub fn to_hex(&self) -> String {
        hex::encode(self.0)
    }

    pub fn from_hex(hex_str: &str) -> Result<Self, CoreError> {
        let bytes = hex::decode(hex_str).map_err(|e| CoreError::InvalidDigest(e.to_string()))?;
        if bytes.len() != 32 {
            return Err(CoreError::InvalidDigest(format!(
                "expected 32 bytes, got {}",
                bytes.len()
            )));
        }
        let mut arr = [0u8; 32];
        arr.copy_from_slice(&bytes);
        Ok(Self(arr))
    }
}

impl fmt::Debug for Sha256Digest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Sha256({})", self.to_hex())
    }
}

impl fmt::Display for Sha256Digest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_hex())
    }
}

impl Serialize for Sha256Digest {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(&self.to_hex())
    }
}

impl<'de> Deserialize<'de> for Sha256Digest {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let s = String::deserialize(deserializer)?;
        Self::from_hex(&s).map_err(serde::de::Error::custom)
    }
}

/// IETF RFC 8785 JSON Canonicalization Scheme (JCS) implementation.
pub mod jcs {
    use super::CoreError;
    use serde::Serialize;
    use serde_json::Value;
    use std::cmp::Ordering;

    /// Compares two strings by UTF-16 code unit sequence as mandated by RFC 8785 Section 3.2.3.
    fn cmp_utf16(a: &str, b: &str) -> Ordering {
        a.encode_utf16().cmp(b.encode_utf16())
    }

    fn write_escaped_string(s: &str, out: &mut String) {
        out.push('"');
        for ch in s.chars() {
            match ch {
                '\u{0008}' => out.push_str("\\b"),
                '\u{0009}' => out.push_str("\\t"),
                '\u{000A}' => out.push_str("\\n"),
                '\u{000C}' => out.push_str("\\f"),
                '\u{000D}' => out.push_str("\\r"),
                '"' => out.push_str("\\\""),
                '\\' => out.push_str("\\\\"),
                c if (c as u32) < 0x20 => {
                    out.push_str(&format!("\\u{:04x}", c as u32));
                }
                c => out.push(c),
            }
        }
        out.push('"');
    }

    fn write_canonical_value(val: &Value, out: &mut String) -> Result<(), CoreError> {
        match val {
            Value::Null => out.push_str("null"),
            Value::Bool(true) => out.push_str("true"),
            Value::Bool(false) => out.push_str("false"),
            Value::Number(num) => {
                if let Some(i) = num.as_i64() {
                    out.push_str(&i.to_string());
                } else if let Some(u) = num.as_u64() {
                    out.push_str(&u.to_string());
                } else if let Some(f) = num.as_f64() {
                    if !f.is_finite() {
                        return Err(CoreError::NonFiniteFloat);
                    }
                    if f == 0.0 {
                        out.push('0');
                    } else if f.fract() == 0.0 && f.abs() < 9_007_199_254_740_992.0 {
                        out.push_str(&(f as i64).to_string());
                    } else {
                        out.push_str(&serde_json::to_string(&f).map_err(|e| {
                            CoreError::CanonicalizationError(e.to_string())
                        })?);
                    }
                } else {
                    return Err(CoreError::NonFiniteFloat);
                }
            }
            Value::String(s) => write_escaped_string(s, out),
            Value::Array(items) => {
                out.push('[');
                for (idx, item) in items.iter().enumerate() {
                    if idx > 0 {
                        out.push(',');
                    }
                    write_canonical_value(item, out)?;
                }
                out.push(']');
            }
            Value::Object(map) => {
                let mut entries: Vec<(&String, &Value)> = map.iter().collect();
                entries.sort_by(|(ka, _), (kb, _)| cmp_utf16(ka, kb));
                out.push('{');
                for (idx, (k, v)) in entries.iter().enumerate() {
                    if idx > 0 {
                        out.push(',');
                    }
                    write_escaped_string(k, out);
                    out.push(':');
                    write_canonical_value(v, out)?;
                }
                out.push('}');
            }
        }
        Ok(())
    }

    /// Serializes a `serde_json::Value` into its deterministic RFC 8785 canonical JSON string.
    pub fn canonicalize_value(val: &Value) -> Result<String, CoreError> {
        let mut out = String::new();
        write_canonical_value(val, &mut out)?;
        Ok(out)
    }

    /// Serializes any `Serialize` value into deterministic RFC 8785 canonical UTF-8 bytes.
    pub fn canonical_bytes<T: Serialize>(item: &T) -> Result<Vec<u8>, CoreError> {
        let val = serde_json::to_value(item)
            .map_err(|e| CoreError::CanonicalizationError(e.to_string()))?;
        Ok(canonicalize_value(&val)?.into_bytes())
    }
}

/// Computes the SHA-256 digest over the RFC 8785 canonical JSON representation of `item`.
pub fn canonical_sha256<T: Serialize>(item: &T) -> Result<Sha256Digest, CoreError> {
    let bytes = jcs::canonical_bytes(item)?;
    Ok(Sha256Digest::compute(&bytes))
}

/// Role assigned to an acting principal in Basalt.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PrincipalRole {
    ModelRuntime,
    ExternalConnector,
    TrustedIngestor,
    HumanReviewer,
    SystemAdmin,
}

impl PrincipalRole {
    pub fn default_trust_tier(self) -> TrustTier {
        match self {
            Self::ModelRuntime => TrustTier::Tier0ModelGenerated,
            Self::ExternalConnector => TrustTier::Tier1UnverifiedExternal,
            Self::TrustedIngestor => TrustTier::Tier2AuthenticatedSource,
            Self::HumanReviewer => TrustTier::Tier3HumanVerified,
            Self::SystemAdmin => TrustTier::Tier4SystemAttested,
        }
    }
}

/// Monotonically ordered source trust tier.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TrustTier {
    Tier0ModelGenerated = 0,
    Tier1UnverifiedExternal = 1,
    Tier2AuthenticatedSource = 2,
    Tier3HumanVerified = 3,
    Tier4SystemAttested = 4,
}

/// Authenticated caller identity scoped to a specific tenant.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Principal {
    pub id: PrincipalId,
    pub tenant_id: TenantId,
    pub role: PrincipalRole,
    /// Policy tags this principal is cleared to read or write.
    pub allowed_tags: BTreeSet<String>,
    /// Optional hex-encoded 32-byte Ed25519 verifying key for cryptographic non-repudiation.
    pub public_key_hex: Option<String>,
}

impl Principal {
    pub fn new(
        id: PrincipalId,
        tenant_id: TenantId,
        role: PrincipalRole,
        allowed_tags: impl IntoIterator<Item = String>,
        public_key_hex: Option<String>,
    ) -> Self {
        Self {
            id,
            tenant_id,
            role,
            allowed_tags: allowed_tags.into_iter().collect(),
            public_key_hex,
        }
    }
}

/// Functional memory category governing TTL, decay half-life, and erasure rules.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MemoryClass {
    WorkingSession,
    EpisodicInteraction,
    SemanticFact,
    DocumentChunk,
    SafetyPolicy,
}

impl MemoryClass {
    /// Returns the default exponential confidence decay half-life in seconds (`None` = no decay).
    pub fn default_half_life_seconds(self) -> Option<f64> {
        match self {
            Self::WorkingSession => Some(12.0 * 3600.0),
            Self::EpisodicInteraction => Some(30.0 * 86_400.0),
            Self::SemanticFact => Some(180.0 * 86_400.0),
            Self::DocumentChunk => Some(365.0 * 86_400.0),
            Self::SafetyPolicy => None,
        }
    }
}

/// Lifecycle and adjudication state of a memory record.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MemoryStatus {
    Candidate,
    Quarantined,
    Verified,
    Disputed,
    Superseded,
    Rejected,
    Expired,
    Tombstoned,
}

/// Strongly-typed canonical fact object value (replacing unconstrained free-form JSON).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", content = "value", rename_all = "snake_case")]
pub enum FactValue {
    Text(String),
    Integer(i64),
    Float(f64),
    Boolean(bool),
    List(Vec<String>),
    Structured(BTreeMap<String, String>),
}

impl FactValue {
    pub fn validate(&self) -> Result<(), CoreError> {
        match self {
            Self::Text(s) => validate_text_field("fact_value.text", s, MAX_SUMMARY_LEN),
            Self::Integer(_) | Self::Boolean(_) => Ok(()),
            Self::Float(f) => {
                if !f.is_finite() {
                    Err(CoreError::NonFiniteFloat)
                } else {
                    Ok(())
                }
            }
            Self::List(items) => {
                for item in items {
                    validate_text_field("fact_value.list_item", item, MAX_FIELD_LEN)?;
                }
                Ok(())
            }
            Self::Structured(map) => {
                for (k, v) in map {
                    validate_identifier("fact_value.map_key", k)?;
                    validate_text_field("fact_value.map_val", v, MAX_FIELD_LEN)?;
                }
                Ok(())
            }
        }
    }

    /// Produces a normalized lexical representation suitable for full-text indexing and span matching.
    pub fn to_lexical_string(&self) -> String {
        match self {
            Self::Text(s) => s.clone(),
            Self::Integer(i) => i.to_string(),
            Self::Float(f) => f.to_string(),
            Self::Boolean(b) => b.to_string(),
            Self::List(items) => items.join(" "),
            Self::Structured(map) => map
                .iter()
                .map(|(k, v)| format!("{k}:{v}"))
                .collect::<Vec<_>>()
                .join(" "),
        }
    }
}

/// SQL:2011 / Snodgrass bi-temporal interval tracking orthogonal Valid Time and Transaction Time.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BiTemporalInterval {
    /// Domain valid start (inclusive).
    pub valid_from: DateTime<Utc>,
    /// Domain valid end (exclusive), `None` if open-ended.
    pub valid_until: Option<DateTime<Utc>>,
    /// System transaction commit timestamp (inclusive).
    pub recorded_at: DateTime<Utc>,
    /// System transaction retirement/supersession timestamp (exclusive), `None` if currently active.
    pub superseded_at: Option<DateTime<Utc>>,
}

impl BiTemporalInterval {
    pub fn new(
        valid_from: DateTime<Utc>,
        valid_until: Option<DateTime<Utc>>,
        recorded_at: DateTime<Utc>,
    ) -> Result<Self, CoreError> {
        let interval = Self {
            valid_from,
            valid_until,
            recorded_at,
            superseded_at: None,
        };
        interval.validate()?;
        Ok(interval)
    }

    pub fn validate(&self) -> Result<(), CoreError> {
        if let Some(until) = self.valid_until {
            if until <= self.valid_from {
                return Err(CoreError::InvalidTemporalInterval(
                    "valid_until must be strictly greater than valid_from".to_string(),
                ));
            }
        }
        if let Some(sup) = self.superseded_at {
            if sup < self.recorded_at {
                return Err(CoreError::InvalidTemporalInterval(
                    "superseded_at cannot precede recorded_at".to_string(),
                ));
            }
        }
        Ok(())
    }

    pub fn is_valid_at(&self, t: DateTime<Utc>) -> bool {
        t >= self.valid_from && self.valid_until.is_none_or(|end| t < end)
    }

    pub fn is_transaction_active_at(&self, t: DateTime<Utc>) -> bool {
        t >= self.recorded_at && self.superseded_at.is_none_or(|end| t < end)
    }

    /// Evaluates a bi-temporal `AS OF (valid_at, transaction_at)` predicate.
    pub fn is_active_as_of(&self, valid_at: DateTime<Utc>, transaction_at: DateTime<Utc>) -> bool {
        self.is_valid_at(valid_at) && self.is_transaction_active_at(transaction_at)
    }

    /// Allen's interval overlap check over the `[valid_from, valid_until)` dimension.
    pub fn valid_overlaps(&self, other: &Self) -> bool {
        let a_precede_b = self.valid_until.is_some_and(|a_end| a_end <= other.valid_from);
        let b_precede_a = other.valid_until.is_some_and(|b_end| b_end <= self.valid_from);
        !(a_precede_b || b_precede_a)
    }
}

/// Immutable pointer to an object committed in `basalt-evidence`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EvidenceRef {
    pub evidence_id: EvidenceId,
    pub source_uri: String,
    pub content_hash: Sha256Digest,
    pub retrieved_at: DateTime<Utc>,
    pub mime_type: String,
    pub byte_len: u64,
}

/// Canonical memory record stored in `basalt-store`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MemoryRecord {
    pub record_id: RecordId,
    pub tenant_id: TenantId,
    pub memory_class: MemoryClass,
    pub subject_id: Option<SubjectId>,
    pub subject: String,
    pub predicate: String,
    pub object: FactValue,
    pub text_summary: String,
    pub evidence: Vec<EvidenceRef>,
    pub status: MemoryStatus,
    pub temporal: BiTemporalInterval,
    pub supersedes: Option<RecordId>,
    pub conflict_group: Option<String>,
    pub trust_tier: TrustTier,
    pub initial_confidence: f64,
    pub policy_tags: BTreeSet<String>,
    pub embedding: Option<Vec<f32>>,
    pub author_principal: PrincipalId,
    pub record_hash: Sha256Digest,
}

impl MemoryRecord {
    /// Computes the deterministic RFC 8785 JCS SHA-256 digest of the record's semantic fields
    /// (excluding `record_hash` itself).
    pub fn compute_semantic_hash(&self) -> Result<Sha256Digest, CoreError> {
        #[derive(Serialize)]
        struct HashProjection<'a> {
            record_id: &'a RecordId,
            tenant_id: &'a TenantId,
            memory_class: MemoryClass,
            subject_id: &'a Option<SubjectId>,
            subject: &'a str,
            predicate: &'a str,
            object: &'a FactValue,
            text_summary: &'a str,
            evidence: &'a [EvidenceRef],
            status: MemoryStatus,
            temporal: &'a BiTemporalInterval,
            supersedes: &'a Option<RecordId>,
            conflict_group: &'a Option<String>,
            trust_tier: TrustTier,
            policy_tags: &'a BTreeSet<String>,
            author_principal: &'a PrincipalId,
        }

        canonical_sha256(&HashProjection {
            record_id: &self.record_id,
            tenant_id: &self.tenant_id,
            memory_class: self.memory_class,
            subject_id: &self.subject_id,
            subject: &self.subject,
            predicate: &self.predicate,
            object: &self.object,
            text_summary: &self.text_summary,
            evidence: &self.evidence,
            status: self.status,
            temporal: &self.temporal,
            supersedes: &self.supersedes,
            conflict_group: &self.conflict_group,
            trust_tier: self.trust_tier,
            policy_tags: &self.policy_tags,
            author_principal: &self.author_principal,
        })
    }

    pub fn refresh_hash(&mut self) -> Result<(), CoreError> {
        self.record_hash = self.compute_semantic_hash()?;
        Ok(())
    }

    /// Evaluates exponential confidence decay at `query_time`: `c(t) = c0 * 2^(-dt / half_life)`.
    pub fn effective_confidence_at(&self, query_time: DateTime<Utc>) -> f64 {
        let base = self.initial_confidence.clamp(0.0, 1.0);
        let Some(half_life) = self.memory_class.default_half_life_seconds() else {
            return base;
        };
        let elapsed_secs = (query_time - self.temporal.valid_from)
            .num_seconds()
            .max(0) as f64;
        base * 2.0_f64.powf(-elapsed_secs / half_life)
    }
}

/// Candidate memory write request submitted through `basalt-policy`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CandidateWrite {
    pub tenant_id: TenantId,
    pub memory_class: MemoryClass,
    pub subject_id: Option<SubjectId>,
    pub subject: String,
    pub predicate: String,
    pub object: FactValue,
    pub text_summary: String,
    pub evidence_ids: Vec<EvidenceId>,
    pub valid_from: DateTime<Utc>,
    pub valid_until: Option<DateTime<Utc>>,
    pub supersedes: Option<RecordId>,
    pub initial_confidence: f64,
    pub policy_tags: BTreeSet<String>,
    pub embedding: Option<Vec<f32>>,
    /// Optional Ed25519 signature over the canonical signing payload for high-trust principals.
    pub signature_hex: Option<String>,
}

impl CandidateWrite {
    pub fn validate_schema(&self) -> Result<(), CoreError> {
        validate_text_field("subject", &self.subject, MAX_FIELD_LEN)?;
        validate_text_field("predicate", &self.predicate, MAX_FIELD_LEN)?;
        validate_text_field("text_summary", &self.text_summary, MAX_SUMMARY_LEN)?;
        self.object.validate()?;
        if !self.initial_confidence.is_finite()
            || !(0.0..=1.0).contains(&self.initial_confidence)
        {
            return Err(CoreError::InvalidField {
                field: "initial_confidence",
                reason: "must be a finite float in [0.0, 1.0]".to_string(),
            });
        }
        if let Some(until) = self.valid_until {
            if until <= self.valid_from {
                return Err(CoreError::InvalidTemporalInterval(
                    "valid_until must exceed valid_from".to_string(),
                ));
            }
        }
        if let Some(emb) = &self.embedding {
            if emb.is_empty() || emb.iter().any(|v| !v.is_finite()) {
                return Err(CoreError::InvalidField {
                    field: "embedding",
                    reason: "must be non-empty and contain only finite f32 values".to_string(),
                });
            }
        }
        for tag in &self.policy_tags {
            validate_identifier("policy_tag", tag)?;
        }
        Ok(())
    }

    /// Canonical JCS bytes covered by `signature_hex` when signed writes are required.
    pub fn signing_payload_bytes(&self) -> Result<Vec<u8>, CoreError> {
        #[derive(Serialize)]
        struct SigningView<'a> {
            tenant_id: &'a TenantId,
            memory_class: MemoryClass,
            subject_id: &'a Option<SubjectId>,
            subject: &'a str,
            predicate: &'a str,
            object: &'a FactValue,
            text_summary: &'a str,
            evidence_ids: &'a [EvidenceId],
            valid_from: DateTime<Utc>,
            valid_until: Option<DateTime<Utc>>,
            supersedes: &'a Option<RecordId>,
            policy_tags: &'a BTreeSet<String>,
        }

        jcs::canonical_bytes(&SigningView {
            tenant_id: &self.tenant_id,
            memory_class: self.memory_class,
            subject_id: &self.subject_id,
            subject: &self.subject,
            predicate: &self.predicate,
            object: &self.object,
            text_summary: &self.text_summary,
            evidence_ids: &self.evidence_ids,
            valid_from: self.valid_from,
            valid_until: self.valid_until,
            supersedes: &self.supersedes,
            policy_tags: &self.policy_tags,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::TimeZone;
    use serde_json::json;

    #[test]
    fn rfc8785_jcs_sorts_keys_deterministically() {
        let v1 = json!({
            "z": 1,
            "a": [true, false, null, "line\nbreak"],
            "m": {"b": 2, "a": 1}
        });
        let v2 = json!({
            "m": {"a": 1, "b": 2},
            "a": [true, false, null, "line\nbreak"],
            "z": 1
        });
        let c1 = jcs::canonicalize_value(&v1).unwrap();
        let c2 = jcs::canonicalize_value(&v2).unwrap();
        assert_eq!(c1, c2);
        assert_eq!(
            c1,
            r#"{"a":[true,false,null,"line\nbreak"],"m":{"a":1,"b":2},"z":1}"#
        );
    }

    #[test]
    fn identifier_rejects_control_chars_and_empty() {
        assert!(TenantId::new("").is_err());
        assert!(TenantId::new("   ").is_err());
        assert!(TenantId::new("acme\0corp").is_err());
        assert!(TenantId::new("acme\ncorp").is_err());
        assert!(TenantId::new("acme-prod-01").is_ok());
    }

    #[test]
    fn bitemporal_interval_as_of_and_overlap() {
        let t0 = Utc.with_ymd_and_hms(2026, 1, 1, 0, 0, 0).unwrap();
        let t1 = Utc.with_ymd_and_hms(2026, 6, 1, 0, 0, 0).unwrap();
        let t2 = Utc.with_ymd_and_hms(2026, 12, 1, 0, 0, 0).unwrap();

        let mut iv1 = BiTemporalInterval::new(t0, Some(t1), t0).unwrap();
        iv1.superseded_at = Some(t1);
        let iv2 = BiTemporalInterval::new(t1, None, t1).unwrap();

        assert!(!iv1.valid_overlaps(&iv2));
        assert!(iv1.is_active_as_of(
            Utc.with_ymd_and_hms(2026, 3, 1, 0, 0, 0).unwrap(),
            Utc.with_ymd_and_hms(2026, 3, 1, 0, 0, 0).unwrap()
        ));
        assert!(!iv1.is_active_as_of(
            Utc.with_ymd_and_hms(2026, 3, 1, 0, 0, 0).unwrap(),
            t2
        ));
        assert!(iv2.is_active_as_of(t2, t2));
    }
}
