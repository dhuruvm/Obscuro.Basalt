#![forbid(unsafe_code)]

//! `basalt-checkpoint` provides durable artifact authentication, adapter-to-memory lineage tracking,
//! and native zero-unsafe `.safetensors` binary format verification across PyTorch (DCP & single-node),
//! TensorFlow, Unsloth (LoRA/QLoRA), NVIDIA NeMo, Hugging Face Candle, and Tracel Burn.
//!
//! Security defenses implemented:
//! - Rejects legacy Python `pickle` checkpoints (`.pt`, `.bin`, `.ckpt`) by default policy to prevent
//!   arbitrary code execution (ACE) on model load.
//! - Parses `.safetensors` binaries strictly per Hugging Face specification:
//!   - 8-byte little-endian header size bounded to `<= 100 MiB` (anti-DoS),
//!   - duplicate-free JSON keys via a custom `serde::de::Visitor` (anti-smuggling),
//!   - checked `dtype_bytes * prod(shape)` arithmetic (anti-integer-overflow),
//!   - contiguous `[0..data_buffer_len]` zero-hole, zero-overlap tensor offset verification (anti-polyglot).
//! - Verifies Ed25519 manifest signatures, per-shard SHA-256 checksums, and completion markers.
//! - Detects post-fine-tuning drift when canonical facts in `basalt-store` supersede facts captured
//!   at `AdapterLineage::trained_at`.

use std::collections::BTreeMap;
use std::fmt;
use std::fs::{self, File};
use std::io::Write;
use std::path::Path;

use basalt_core::{jcs, CoreError, MemoryRecord, MemoryStatus, Sha256Digest, TenantId};
use basalt_crypto::{verify_jcs_signature, CryptoError, SigningKeyPair};
use basalt_store::{CanonicalStore, StoreError};
use chrono::{DateTime, Utc};
use serde::de::{MapAccess, Visitor};
use serde::{Deserialize, Deserializer, Serialize};
use thiserror::Error;

/// Maximum permitted `.safetensors` JSON header length (100 MiB per Hugging Face spec).
pub const MAX_SAFETENSORS_HEADER_BYTES: usize = 100 * 1024 * 1024;

#[derive(Debug, Error)]
pub enum CheckpointError {
    #[error("core error: {0}")]
    Core(#[from] CoreError),

    #[error("crypto verification error: {0}")]
    Crypto(#[from] CryptoError),

    #[error("store error during lineage drift check: {0}")]
    Store(#[from] StoreError),

    #[error("checkpoint manifest is incomplete (`completion_marker == false`)")]
    IncompleteCheckpoint,

    #[error("unsafe legacy pickle format `{shard}` rejected by default security policy")]
    UnsafePickleFormatRejected { shard: String },

    #[error("missing checkpoint shard on disk: `{0}`")]
    MissingShard(String),

    #[error("shard `{shard}` size mismatch: expected {expected} bytes, found {actual} bytes")]
    ShardSizeMismatch {
        shard: String,
        expected: u64,
        actual: u64,
    },

    #[error("shard `{shard}` SHA-256 mismatch: expected {expected}, computed {actual}")]
    ShardHashMismatch {
        shard: String,
        expected: String,
        actual: String,
    },

    #[error("invalid `.safetensors` binary structure: {0}")]
    InvalidSafetensors(String),

    #[error("I/O error during checkpoint operation: {0}")]
    Io(#[from] std::io::Error),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MlFramework {
    PyTorchSingleNode,
    PyTorchDistributedCheckpoint,
    TensorFlowSavedModel,
    UnslothLoRA,
    NvidiaNeMo,
    HuggingFaceCandle,
    TracelBurn,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ArtifactFormat {
    Safetensors,
    PyTorchDcpShard,
    TensorFlowRecord,
    LegacyPicklePt,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum TensorDtype {
    BOOL,
    U8,
    I8,
    #[serde(rename = "F8_E4M3")]
    F8E4m3,
    #[serde(rename = "F8_E5M2")]
    F8E5m2,
    I16,
    U16,
    F16,
    BF16,
    I32,
    U32,
    F32,
    I64,
    U64,
    F64,
}

impl TensorDtype {
    pub fn byte_width(self) -> usize {
        match self {
            Self::BOOL | Self::U8 | Self::I8 | Self::F8E4m3 | Self::F8E5m2 => 1,
            Self::I16 | Self::U16 | Self::F16 | Self::BF16 => 2,
            Self::I32 | Self::U32 | Self::F32 => 4,
            Self::I64 | Self::U64 | Self::F64 => 8,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::BOOL => "BOOL",
            Self::U8 => "U8",
            Self::I8 => "I8",
            Self::F8E4m3 => "F8_E4M3",
            Self::F8E5m2 => "F8_E5M2",
            Self::I16 => "I16",
            Self::U16 => "U16",
            Self::F16 => "F16",
            Self::BF16 => "BF16",
            Self::I32 => "I32",
            Self::U32 => "U32",
            Self::F32 => "F32",
            Self::I64 => "I64",
            Self::U64 => "U64",
            Self::F64 => "F64",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TensorHeaderEntry {
    pub dtype: TensorDtype,
    pub shape: Vec<usize>,
    pub data_offsets: [usize; 2],
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ValidatedSafetensorsSummary {
    pub header_byte_len: usize,
    pub data_buffer_byte_len: usize,
    pub metadata: BTreeMap<String, String>,
    pub tensors: BTreeMap<String, TensorHeaderEntry>,
}

/// Custom wrapper around `BTreeMap<String, serde_json::Value>` that strictly rejects duplicate JSON keys.
struct NoDuplicateJsonMap(BTreeMap<String, serde_json::Value>);

impl<'de> Deserialize<'de> for NoDuplicateJsonMap {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct StrictMapVisitor;

        impl<'de> Visitor<'de> for StrictMapVisitor {
            type Value = NoDuplicateJsonMap;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a JSON object without duplicate keys")
            }

            fn visit_map<M: MapAccess<'de>>(self, mut access: M) -> Result<Self::Value, M::Error> {
                let mut map = BTreeMap::new();
                while let Some((key, value)) = access.next_entry::<String, serde_json::Value>()? {
                    if map.contains_key(&key) {
                        return Err(serde::de::Error::custom(format!(
                            "duplicate JSON key `{key}` rejected in safetensors header"
                        )));
                    }
                    map.insert(key, value);
                }
                Ok(NoDuplicateJsonMap(map))
            }
        }

        deserializer.deserialize_map(StrictMapVisitor)
    }
}

/// Validates raw `.safetensors` bytes in Safe Rust per the Hugging Face specification:
/// bounded header size, UTF-8 `{`-prefixed JSON without duplicate keys, string-only `__metadata__`,
/// exact checked `dtype * prod(shape)` sizes, and contiguous zero-hole/zero-overlap buffer coverage.
pub fn validate_safetensors_bytes(
    bytes: &[u8],
) -> Result<ValidatedSafetensorsSummary, CheckpointError> {
    if bytes.len() < 8 {
        return Err(CheckpointError::InvalidSafetensors(
            "file shorter than 8-byte header size prefix".to_string(),
        ));
    }
    let header_len_u64 = u64::from_le_bytes(bytes[0..8].try_into().expect("8 bytes"));
    if header_len_u64 == 0 || header_len_u64 > MAX_SAFETENSORS_HEADER_BYTES as u64 {
        return Err(CheckpointError::InvalidSafetensors(format!(
            "header length {header_len_u64} out of allowed bounds (1..={MAX_SAFETENSORS_HEADER_BYTES})"
        )));
    }
    let header_len = header_len_u64 as usize;
    let data_start = 8usize.checked_add(header_len).ok_or_else(|| {
        CheckpointError::InvalidSafetensors("header offset overflow".to_string())
    })?;
    if data_start > bytes.len() {
        return Err(CheckpointError::InvalidSafetensors(format!(
            "truncated file: header claims end at byte {data_start}, file length is {}",
            bytes.len()
        )));
    }

    let header_bytes = &bytes[8..data_start];
    if header_bytes.first() != Some(&b'{') {
        return Err(CheckpointError::InvalidSafetensors(
            "JSON header must start immediately with `{` at byte offset 8".to_string(),
        ));
    }
    let header_str = std::str::from_utf8(header_bytes).map_err(|e| {
        CheckpointError::InvalidSafetensors(format!("header is not valid UTF-8: {e}"))
    })?;

    let NoDuplicateJsonMap(raw_map) = serde_json::from_str(header_str).map_err(|e| {
        CheckpointError::InvalidSafetensors(format!("malformed header JSON: {e}"))
    })?;

    let mut metadata = BTreeMap::new();
    let mut tensors = BTreeMap::new();
    let mut intervals: Vec<(usize, usize, String)> = Vec::new();

    for (key, val) in raw_map {
        if key == "__metadata__" {
            let Some(obj) = val.as_object() else {
                return Err(CheckpointError::InvalidSafetensors(
                    "`__metadata__` must be a flat string-to-string JSON object".to_string(),
                ));
            };
            for (mk, mv) in obj {
                let Some(s) = mv.as_str() else {
                    return Err(CheckpointError::InvalidSafetensors(format!(
                        "`__metadata__.{mk}` must be a string value"
                    )));
                };
                metadata.insert(mk.clone(), s.to_string());
            }
        } else {
            let entry: TensorHeaderEntry = serde_json::from_value(val).map_err(|e| {
                CheckpointError::InvalidSafetensors(format!("invalid tensor entry `{key}`: {e}"))
            })?;
            let elem_count = entry
                .shape
                .iter()
                .try_fold(1usize, |acc, &dim| acc.checked_mul(dim))
                .ok_or_else(|| {
                    CheckpointError::InvalidSafetensors(format!(
                        "shape product overflow on tensor `{key}`"
                    ))
                })?;
            let expected_byte_len = elem_count
                .checked_mul(entry.dtype.byte_width())
                .ok_or_else(|| {
                    CheckpointError::InvalidSafetensors(format!(
                        "byte size overflow on tensor `{key}`"
                    ))
                })?;

            let [begin, end] = entry.data_offsets;
            if begin > end {
                return Err(CheckpointError::InvalidSafetensors(format!(
                    "inverted data_offsets [{begin}, {end}] on tensor `{key}`"
                )));
            }
            if end - begin != expected_byte_len {
                return Err(CheckpointError::InvalidSafetensors(format!(
                    "tensor `{key}` offset span ({}) does not match dtype*shape ({expected_byte_len})",
                    end - begin
                )));
            }
            if expected_byte_len > 0 {
                intervals.push((begin, end, key.clone()));
            }
            tensors.insert(key, entry);
        }
    }

    let data_buffer_len = bytes.len() - data_start;
    intervals.sort_by_key(|(begin, end, _)| (*begin, *end));

    let mut cursor = 0usize;
    for (begin, end, name) in &intervals {
        if *begin < cursor {
            return Err(CheckpointError::InvalidSafetensors(format!(
                "overlapping tensor data_offsets detected at tensor `{name}` ([{begin}, {end}) overlaps < {cursor})"
            )));
        }
        if *begin > cursor {
            return Err(CheckpointError::InvalidSafetensors(format!(
                "unindexed byte hole (potential polyglot payload) before tensor `{name}`: [{cursor}..{begin})"
            )));
        }
        cursor = *end;
    }

    if cursor != data_buffer_len {
        return Err(CheckpointError::InvalidSafetensors(format!(
            "trailing unindexed bytes or truncated buffer: indexed {cursor} bytes, actual buffer has {data_buffer_len} bytes"
        )));
    }

    Ok(ValidatedSafetensorsSummary {
        header_byte_len: header_len,
        data_buffer_byte_len: data_buffer_len,
        metadata,
        tensors,
    })
}

/// Deterministically constructs a valid `.safetensors` binary buffer in Safe Rust.
pub fn build_safetensors_bytes(
    tensors: &[(&str, TensorDtype, &[usize], &[u8])],
    metadata: Option<&BTreeMap<String, String>>,
) -> Result<Vec<u8>, CheckpointError> {
    let mut header_map = serde_json::Map::new();
    if let Some(meta) = metadata {
        let mut m = serde_json::Map::new();
        for (k, v) in meta {
            m.insert(k.clone(), serde_json::Value::String(v.clone()));
        }
        header_map.insert("__metadata__".to_string(), serde_json::Value::Object(m));
    }

    let mut cursor = 0usize;
    let mut data_buf = Vec::new();

    for &(name, dtype, shape, raw_data) in tensors {
        let elem_count = shape
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| {
                CheckpointError::InvalidSafetensors("shape overflow during build".to_string())
            })?;
        let expected = elem_count
            .checked_mul(dtype.byte_width())
            .ok_or_else(|| {
                CheckpointError::InvalidSafetensors("byte overflow during build".to_string())
            })?;
        if raw_data.len() != expected {
            return Err(CheckpointError::InvalidSafetensors(format!(
                "provided raw buffer for `{name}` is {} bytes, expected {expected}",
                raw_data.len()
            )));
        }
        let begin = cursor;
        let end = cursor + expected;
        cursor = end;
        data_buf.extend_from_slice(raw_data);

        let entry = TensorHeaderEntry {
            dtype,
            shape: shape.to_vec(),
            data_offsets: [begin, end],
        };
        header_map.insert(
            name.to_string(),
            serde_json::to_value(entry)
                .map_err(|e| CheckpointError::InvalidSafetensors(e.to_string()))?,
        );
    }

    let header_bytes = jcs::canonical_bytes(&serde_json::Value::Object(header_map))?;
    let header_len_le = (header_bytes.len() as u64).to_le_bytes();

    let mut full = Vec::with_capacity(8 + header_bytes.len() + data_buf.len());
    full.extend_from_slice(&header_len_le);
    full.extend_from_slice(&header_bytes);
    full.extend_from_slice(&data_buf);

    // Self-verify output
    let _ = validate_safetensors_bytes(&full)?;
    Ok(full)
}

// ---------------------------------------------------------------------------
// Signed ML Checkpoint & Unsloth/NeMo LoRA Adapter Lineage Manifests
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShardDescriptor {
    pub relative_path: String,
    pub format: ArtifactFormat,
    pub byte_len: u64,
    pub sha256: Sha256Digest,
    pub expected_tensors: Vec<String>,
}

/// Cryptographic lineage binding fine-tuned LoRA/QLoRA adapters (e.g., Unsloth / NeMo)
/// to both a pinned base model and a specific Basalt canonical memory Merkle snapshot.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AdapterLineage {
    pub adapter_id: String,
    pub base_model_id: String,
    pub base_model_hash: Sha256Digest,
    pub base_model_license: String,
    pub dataset_manifest_hash: Sha256Digest,
    pub training_config_hash: Sha256Digest,
    pub runtime_container_digest: String,
    pub training_memory_merkle_root: Sha256Digest,
    pub trained_at: DateTime<Utc>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CheckpointManifest {
    pub manifest_version: u32,
    pub checkpoint_id: String,
    pub framework: MlFramework,
    pub step: u64,
    pub epoch: u32,
    pub random_seed: u64,
    pub dataset_manifest_hash: Sha256Digest,
    pub optimizer_state_hash: Option<Sha256Digest>,
    pub shards: Vec<ShardDescriptor>,
    pub adapter_lineage: Option<AdapterLineage>,
    pub completion_marker: bool,
    pub created_at: DateTime<Utc>,
    pub signer_public_key_hex: String,
    pub signature_hex: String,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct CheckpointVerifyPolicy {
    /// Default `false`: prohibits loading `ArtifactFormat::LegacyPicklePt` due to Python pickle ACE risk.
    pub allow_attested_legacy_pickle: bool,
    /// Optional allowlist of trusted Ed25519 signer public keys (`None` accepts self-consistent manifest key).
    pub trusted_signer_public_keys: Option<Vec<String>>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CheckpointVerificationReport {
    pub checkpoint_id: String,
    pub verified_shards: usize,
    pub verified_tensors: usize,
    pub manifest_hash: Sha256Digest,
}

impl CheckpointManifest {
    fn signing_view(&self) -> impl Serialize + '_ {
        #[derive(Serialize)]
        struct View<'a> {
            manifest_version: u32,
            checkpoint_id: &'a str,
            framework: MlFramework,
            step: u64,
            epoch: u32,
            random_seed: u64,
            dataset_manifest_hash: &'a Sha256Digest,
            optimizer_state_hash: &'a Option<Sha256Digest>,
            shards: &'a [ShardDescriptor],
            adapter_lineage: &'a Option<AdapterLineage>,
            completion_marker: bool,
            created_at: DateTime<Utc>,
        }

        View {
            manifest_version: self.manifest_version,
            checkpoint_id: &self.checkpoint_id,
            framework: self.framework,
            step: self.step,
            epoch: self.epoch,
            random_seed: self.random_seed,
            dataset_manifest_hash: &self.dataset_manifest_hash,
            optimizer_state_hash: &self.optimizer_state_hash,
            shards: &self.shards,
            adapter_lineage: &self.adapter_lineage,
            completion_marker: self.completion_marker,
            created_at: self.created_at,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn create_signed(
        checkpoint_id: impl Into<String>,
        framework: MlFramework,
        step: u64,
        epoch: u32,
        random_seed: u64,
        dataset_manifest_hash: Sha256Digest,
        optimizer_state_hash: Option<Sha256Digest>,
        shards: Vec<ShardDescriptor>,
        adapter_lineage: Option<AdapterLineage>,
        signer: &SigningKeyPair,
    ) -> Result<Self, CheckpointError> {
        let mut manifest = Self {
            manifest_version: 1,
            checkpoint_id: checkpoint_id.into(),
            framework,
            step,
            epoch,
            random_seed,
            dataset_manifest_hash,
            optimizer_state_hash,
            shards,
            adapter_lineage,
            completion_marker: true,
            created_at: Utc::now(),
            signer_public_key_hex: signer.public_key_hex(),
            signature_hex: String::new(),
        };
        let sig = signer.sign_jcs(&manifest.signing_view())?;
        manifest.signature_hex = sig;
        Ok(manifest)
    }

    /// Atomically writes `checkpoint_manifest.json` using temp-file + `sync_all` + `rename`.
    pub fn write_atomic(&self, checkpoint_dir: impl AsRef<Path>) -> Result<(), CheckpointError> {
        let dir = checkpoint_dir.as_ref();
        fs::create_dir_all(dir)?;
        let bytes = jcs::canonical_bytes(self)?;
        let tmp_path = dir.join("checkpoint_manifest.json.tmp");
        let final_path = dir.join("checkpoint_manifest.json");
        {
            let mut f = File::create(&tmp_path)?;
            f.write_all(&bytes)?;
            f.sync_all()?;
        }
        fs::rename(&tmp_path, &final_path)?;
        Ok(())
    }

    /// Verifies manifest completion marker, Ed25519 signature, signer allowlist, pickle policy,
    /// per-shard byte sizes, per-shard SHA-256 digests, and `.safetensors` binary invariants.
    pub fn verify_directory(
        &self,
        checkpoint_dir: impl AsRef<Path>,
        policy: &CheckpointVerifyPolicy,
    ) -> Result<CheckpointVerificationReport, CheckpointError> {
        if !self.completion_marker {
            return Err(CheckpointError::IncompleteCheckpoint);
        }

        if let Some(allowed_keys) = &policy.trusted_signer_public_keys {
            if !allowed_keys.contains(&self.signer_public_key_hex) {
                return Err(CheckpointError::Crypto(
                    CryptoError::SignatureVerificationFailed,
                ));
            }
        }

        verify_jcs_signature(
            &self.signer_public_key_hex,
            &self.signing_view(),
            &self.signature_hex,
        )?;

        let dir = checkpoint_dir.as_ref();
        let mut verified_tensors = 0usize;

        for shard in &self.shards {
            if shard.format == ArtifactFormat::LegacyPicklePt && !policy.allow_attested_legacy_pickle {
                return Err(CheckpointError::UnsafePickleFormatRejected {
                    shard: shard.relative_path.clone(),
                });
            }

            let shard_path = dir.join(&shard.relative_path);
            if !shard_path.exists() {
                return Err(CheckpointError::MissingShard(shard.relative_path.clone()));
            }
            let bytes = fs::read(&shard_path)?;
            if bytes.len() as u64 != shard.byte_len {
                return Err(CheckpointError::ShardSizeMismatch {
                    shard: shard.relative_path.clone(),
                    expected: shard.byte_len,
                    actual: bytes.len() as u64,
                });
            }
            let actual_hash = Sha256Digest::compute(&bytes);
            if actual_hash != shard.sha256 {
                return Err(CheckpointError::ShardHashMismatch {
                    shard: shard.relative_path.clone(),
                    expected: shard.sha256.to_hex(),
                    actual: actual_hash.to_hex(),
                });
            }

            if shard.format == ArtifactFormat::Safetensors {
                let parsed = validate_safetensors_bytes(&bytes)?;
                for expected_tensor in &shard.expected_tensors {
                    if !parsed.tensors.contains_key(expected_tensor) {
                        return Err(CheckpointError::InvalidSafetensors(format!(
                            "expected tensor `{expected_tensor}` missing from shard `{}`",
                            shard.relative_path
                        )));
                    }
                }
                verified_tensors += parsed.tensors.len();
            }
        }

        let manifest_hash = Sha256Digest::compute(&jcs::canonical_bytes(self)?);
        Ok(CheckpointVerificationReport {
            checkpoint_id: self.checkpoint_id.clone(),
            verified_shards: self.shards.len(),
            verified_tensors,
            manifest_hash,
        })
    }
}

/// Identifies canonical facts in `store` for `tenant_id` that were superseded or updated *after*
/// an adapter/model checkpoint was fine-tuned (`lineage.trained_at`), indicating where external
/// RAG/memory retrieval MUST override potentially stale parametric adapter weights.
pub fn detect_post_training_memory_drift(
    store: &dyn CanonicalStore,
    tenant_id: &TenantId,
    lineage: &AdapterLineage,
) -> Result<Vec<MemoryRecord>, CheckpointError> {
    let all = store.list_tenant_records(tenant_id)?;
    let drifted = all
        .into_iter()
        .filter(|r| {
            r.temporal.recorded_at > lineage.trained_at
                && matches!(r.status, MemoryStatus::Verified | MemoryStatus::Disputed)
                && (r.supersedes.is_some() || r.status == MemoryStatus::Disputed)
        })
        .collect();
    Ok(drifted)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn safetensors_validator_catches_holes_overlaps_duplicate_keys_and_pickle_policy() {
        let mut meta = BTreeMap::new();
        meta.insert("format".to_string(), "pt".to_string());

        let w_bytes = [0u8; 16]; // 4 x F32 = 16 bytes
        let b_bytes = [1u8; 8]; // 2 x F32 = 8 bytes
        let valid_st = build_safetensors_bytes(
            &[
                ("lora_a.weight", TensorDtype::F32, &[2, 2], &w_bytes),
                ("lora_a.bias", TensorDtype::F32, &[2], &b_bytes),
            ],
            Some(&meta),
        )
        .unwrap();

        let summary = validate_safetensors_bytes(&valid_st).unwrap();
        assert_eq!(summary.tensors.len(), 2);
        assert_eq!(summary.data_buffer_byte_len, 24);

        // 1. Append 4 unindexed polyglot trailing bytes -> MUST fail!
        let mut polyglot = valid_st.clone();
        polyglot.extend_from_slice(b"EVIL");
        assert!(matches!(
            validate_safetensors_bytes(&polyglot),
            Err(CheckpointError::InvalidSafetensors(_))
        ));

        // 2. Duplicate JSON key in header -> MUST fail!
        let dup_header = br#"{"w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#;
        let mut dup_file = Vec::new();
        dup_file.extend_from_slice(&(dup_header.len() as u64).to_le_bytes());
        dup_file.extend_from_slice(dup_header);
        dup_file.extend_from_slice(&[0u8; 4]);
        assert!(matches!(
            validate_safetensors_bytes(&dup_file),
            Err(CheckpointError::InvalidSafetensors(_))
        ));

        // 3. Overlapping tensor offsets -> MUST fail!
        let overlap_header = br#"{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},"b":{"dtype":"F32","shape":[2],"data_offsets":[4,12]}}"#;
        let mut overlap_file = Vec::new();
        overlap_file.extend_from_slice(&(overlap_header.len() as u64).to_le_bytes());
        overlap_file.extend_from_slice(overlap_header);
        overlap_file.extend_from_slice(&[0u8; 12]);
        assert!(matches!(
            validate_safetensors_bytes(&overlap_file),
            Err(CheckpointError::InvalidSafetensors(_))
        ));

        // 4. Signed directory verification + pickle rejection
        let dir = std::env::temp_dir().join("basalt_ckpt_test_01");
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("adapter.safetensors"), &valid_st).unwrap();

        let signer = SigningKeyPair::from_seed([21u8; 32]);
        let shard_desc = ShardDescriptor {
            relative_path: "adapter.safetensors".to_string(),
            format: ArtifactFormat::Safetensors,
            byte_len: valid_st.len() as u64,
            sha256: Sha256Digest::compute(&valid_st),
            expected_tensors: vec!["lora_a.weight".to_string(), "lora_a.bias".to_string()],
        };
        let manifest = CheckpointManifest::create_signed(
            "ckpt-unsloth-001",
            MlFramework::UnslothLoRA,
            500,
            2,
            42,
            Sha256Digest::compute(b"dataset-v1"),
            None,
            vec![shard_desc],
            None,
            &signer,
        )
        .unwrap();
        manifest.write_atomic(&dir).unwrap();

        let report = manifest
            .verify_directory(&dir, &CheckpointVerifyPolicy::default())
            .unwrap();
        assert_eq!(report.verified_shards, 1);
        assert_eq!(report.verified_tensors, 2);

        // Legacy pickle shard rejected by default policy
        let pickle_manifest = CheckpointManifest::create_signed(
            "ckpt-unsafe-pickle",
            MlFramework::PyTorchSingleNode,
            10,
            1,
            42,
            Sha256Digest::compute(b"dataset-v1"),
            None,
            vec![ShardDescriptor {
                relative_path: "model.pt".to_string(),
                format: ArtifactFormat::LegacyPicklePt,
                byte_len: 4,
                sha256: Sha256Digest::compute(b"pick"),
                expected_tensors: Vec::new(),
            }],
            None,
            &signer,
        )
        .unwrap();
        assert!(matches!(
            pickle_manifest.verify_directory(&dir, &CheckpointVerifyPolicy::default()),
            Err(CheckpointError::UnsafePickleFormatRejected { .. })
        ));

        let _ = fs::remove_dir_all(&dir);
    }
}
