#![forbid(unsafe_code)]

//! `basalt-evidence` implements an immutable, content-addressed WORM (Write-Once-Read-Many)
//! evidence store with:
//! - strict boundary validation (size limits, MIME allowlist, UTF-8 & control-byte checks),
//! - tenant-scoped content-addressed deduplication (no cross-tenant side-channels),
//! - per-subject ChaCha20-Poly1305 AEAD encryption for NIST SP 800-88 cryptographic erasure,
//! - mandatory SHA-256 verification on every read (detecting silent bit-rot or disk tampering).

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Arc, RwLock};

use basalt_core::{
    validate_text_field, CoreError, EvidenceId, EvidenceRef, PrincipalId, Sha256Digest, SubjectId,
    TenantId, DEFAULT_MAX_EVIDENCE_BYTES, MAX_FIELD_LEN,
};
use basalt_crypto::{CryptoError, EncryptedEnvelope, SubjectKeyRing};
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum EvidenceError {
    #[error("core validation error: {0}")]
    Core(#[from] CoreError),

    #[error("crypto error: {0}")]
    Crypto(#[from] CryptoError),

    #[error("payload size {actual} bytes exceeds configured maximum {max} bytes")]
    PayloadTooLarge { actual: usize, max: usize },

    #[error("payload must not be empty")]
    EmptyPayload,

    #[error("disallowed MIME type `{0}`")]
    UnsupportedMimeType(String),

    #[error("invalid UTF-8 or NUL byte in text payload: {0}")]
    InvalidTextEncoding(String),

    #[error("evidence `{0}` not found in tenant scope")]
    NotFound(String),

    #[error("evidence `{0}` has been tombstoned / erased")]
    Tombstoned(String),

    #[error("WORM integrity checksum mismatch on `{evidence_id}`: expected {expected}, actual {actual}")]
    IntegrityChecksumMismatch {
        evidence_id: String,
        expected: String,
        actual: String,
    },

    #[error("I/O error in evidence vault: {0}")]
    Io(#[from] std::io::Error),
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EvidenceVaultConfig {
    pub max_payload_bytes: usize,
    pub allowed_mime_types: BTreeSet<String>,
}

impl Default for EvidenceVaultConfig {
    fn default() -> Self {
        let allowed_mime_types = [
            "text/plain",
            "text/markdown",
            "application/json",
            "application/pdf",
            "application/octet-stream",
        ]
        .into_iter()
        .map(String::from)
        .collect();

        Self {
            max_payload_bytes: DEFAULT_MAX_EVIDENCE_BYTES,
            allowed_mime_types,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EvidenceMetadata {
    pub evidence_id: EvidenceId,
    pub tenant_id: TenantId,
    pub subject_id: Option<SubjectId>,
    pub source_uri: String,
    pub mime_type: String,
    /// SHA-256 of the original verified plaintext bytes.
    pub content_hash: Sha256Digest,
    /// SHA-256 of the stored bytes on disk (matches ciphertext hash when encrypted).
    pub stored_payload_hash: Sha256Digest,
    pub byte_len: u64,
    pub ingested_at: DateTime<Utc>,
    pub ingested_by: PrincipalId,
    pub encrypted: bool,
    pub tombstoned: bool,
}

impl EvidenceMetadata {
    pub fn to_evidence_ref(&self) -> EvidenceRef {
        EvidenceRef {
            evidence_id: self.evidence_id.clone(),
            source_uri: self.source_uri.clone(),
            content_hash: self.content_hash,
            retrieved_at: self.ingested_at,
            mime_type: self.mime_type.clone(),
            byte_len: self.byte_len,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
enum StoredPayload {
    Plain(Vec<u8>),
    Encrypted(EncryptedEnvelope),
}

impl StoredPayload {
    fn stored_hash(&self) -> Sha256Digest {
        match self {
            Self::Plain(bytes) => Sha256Digest::compute(bytes),
            Self::Encrypted(env) => env.ciphertext_hash,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct StoredEvidenceRecord {
    metadata: EvidenceMetadata,
    payload: StoredPayload,
}

#[derive(Clone, Debug)]
pub struct EvidenceIngestRequest {
    pub tenant_id: TenantId,
    pub actor_id: PrincipalId,
    pub subject_id: Option<SubjectId>,
    pub source_uri: String,
    pub mime_type: String,
    pub payload: Vec<u8>,
}

#[derive(Clone, Debug)]
pub struct RetrievedEvidence {
    pub metadata: EvidenceMetadata,
    pub plaintext: Vec<u8>,
}

impl RetrievedEvidence {
    pub fn as_utf8_str(&self) -> Option<&str> {
        std::str::from_utf8(&self.plaintext).ok()
    }
}

pub trait EvidenceVault: Send + Sync {
    fn ingest(&self, req: EvidenceIngestRequest) -> Result<EvidenceMetadata, EvidenceError>;
    fn get_verified(
        &self,
        tenant_id: &TenantId,
        evidence_id: &EvidenceId,
    ) -> Result<RetrievedEvidence, EvidenceError>;
    fn get_metadata(
        &self,
        tenant_id: &TenantId,
        evidence_id: &EvidenceId,
    ) -> Result<EvidenceMetadata, EvidenceError>;
    fn tombstone(
        &self,
        tenant_id: &TenantId,
        evidence_id: &EvidenceId,
    ) -> Result<(), EvidenceError>;
}

fn validate_ingest_boundary(
    cfg: &EvidenceVaultConfig,
    req: &EvidenceIngestRequest,
) -> Result<(), EvidenceError> {
    if req.payload.is_empty() {
        return Err(EvidenceError::EmptyPayload);
    }
    if req.payload.len() > cfg.max_payload_bytes {
        return Err(EvidenceError::PayloadTooLarge {
            actual: req.payload.len(),
            max: cfg.max_payload_bytes,
        });
    }
    validate_text_field("source_uri", &req.source_uri, MAX_FIELD_LEN)?;
    if !cfg.allowed_mime_types.contains(&req.mime_type) {
        return Err(EvidenceError::UnsupportedMimeType(req.mime_type.clone()));
    }
    if req.mime_type.starts_with("text/") || req.mime_type == "application/json" {
        let text = std::str::from_utf8(&req.payload)
            .map_err(|e| EvidenceError::InvalidTextEncoding(e.to_string()))?;
        if text.contains('\0') {
            return Err(EvidenceError::InvalidTextEncoding(
                "NUL byte prohibited in text evidence".to_string(),
            ));
        }
        if req.mime_type == "application/json" {
            let _: serde_json::Value = serde_json::from_str(text)
                .map_err(|e| EvidenceError::InvalidTextEncoding(format!("invalid JSON: {e}")))?;
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// In-Memory Content-Addressed WORM Evidence Vault
// ---------------------------------------------------------------------------

type DedupKey = (TenantId, Option<SubjectId>, Sha256Digest);

struct InMemoryState {
    records: BTreeMap<(TenantId, EvidenceId), StoredEvidenceRecord>,
    by_content_hash: BTreeMap<DedupKey, EvidenceId>,
}

pub struct InMemoryEvidenceVault {
    config: EvidenceVaultConfig,
    keyring: Arc<SubjectKeyRing>,
    state: RwLock<InMemoryState>,
}

impl InMemoryEvidenceVault {
    pub fn new(config: EvidenceVaultConfig, keyring: Arc<SubjectKeyRing>) -> Self {
        Self {
            config,
            keyring,
            state: RwLock::new(InMemoryState {
                records: BTreeMap::new(),
                by_content_hash: BTreeMap::new(),
            }),
        }
    }
}

impl EvidenceVault for InMemoryEvidenceVault {
    fn ingest(&self, req: EvidenceIngestRequest) -> Result<EvidenceMetadata, EvidenceError> {
        validate_ingest_boundary(&self.config, &req)?;
        let content_hash = Sha256Digest::compute(&req.payload);

        let mut guard = self.state.write().expect("evidence lock poisoned");
        let dedup_key = (req.tenant_id.clone(), req.subject_id.clone(), content_hash);
        if let Some(existing_id) = guard.by_content_hash.get(&dedup_key) {
            if let Some(existing_rec) = guard.records.get(&(req.tenant_id.clone(), existing_id.clone())) {
                if !existing_rec.metadata.tombstoned {
                    return Ok(existing_rec.metadata.clone());
                }
            }
        }

        let evidence_id = EvidenceId::generate();
        let (stored_payload, encrypted) = if let Some(subject_id) = &req.subject_id {
            let env = self.keyring.encrypt_for_subject(
                &req.tenant_id,
                subject_id,
                evidence_id.as_str().as_bytes(),
                &req.payload,
            )?;
            (StoredPayload::Encrypted(env), true)
        } else {
            (StoredPayload::Plain(req.payload.clone()), false)
        };

        let stored_payload_hash = stored_payload.stored_hash();
        let metadata = EvidenceMetadata {
            evidence_id: evidence_id.clone(),
            tenant_id: req.tenant_id.clone(),
            subject_id: req.subject_id.clone(),
            source_uri: req.source_uri,
            mime_type: req.mime_type,
            content_hash,
            stored_payload_hash,
            byte_len: req.payload.len() as u64,
            ingested_at: Utc::now(),
            ingested_by: req.actor_id,
            encrypted,
            tombstoned: false,
        };

        guard.by_content_hash.insert(dedup_key, evidence_id.clone());
        guard.records.insert(
            (req.tenant_id, evidence_id),
            StoredEvidenceRecord {
                metadata: metadata.clone(),
                payload: stored_payload,
            },
        );
        Ok(metadata)
    }

    fn get_verified(
        &self,
        tenant_id: &TenantId,
        evidence_id: &EvidenceId,
    ) -> Result<RetrievedEvidence, EvidenceError> {
        let rec = {
            let guard = self.state.read().expect("evidence lock poisoned");
            guard
                .records
                .get(&(tenant_id.clone(), evidence_id.clone()))
                .cloned()
                .ok_or_else(|| EvidenceError::NotFound(evidence_id.to_string()))?
        };
        if rec.metadata.tombstoned {
            return Err(EvidenceError::Tombstoned(evidence_id.to_string()));
        }
        let actual_stored = rec.payload.stored_hash();
        if actual_stored != rec.metadata.stored_payload_hash {
            return Err(EvidenceError::IntegrityChecksumMismatch {
                evidence_id: evidence_id.to_string(),
                expected: rec.metadata.stored_payload_hash.to_hex(),
                actual: actual_stored.to_hex(),
            });
        }

        let plaintext = match &rec.payload {
            StoredPayload::Plain(bytes) => bytes.clone(),
            StoredPayload::Encrypted(env) => self.keyring.decrypt_for_subject(
                tenant_id,
                env,
                evidence_id.as_str().as_bytes(),
            )?,
        };

        let actual_content = Sha256Digest::compute(&plaintext);
        if actual_content != rec.metadata.content_hash {
            return Err(EvidenceError::IntegrityChecksumMismatch {
                evidence_id: evidence_id.to_string(),
                expected: rec.metadata.content_hash.to_hex(),
                actual: actual_content.to_hex(),
            });
        }

        Ok(RetrievedEvidence {
            metadata: rec.metadata,
            plaintext,
        })
    }

    fn get_metadata(
        &self,
        tenant_id: &TenantId,
        evidence_id: &EvidenceId,
    ) -> Result<EvidenceMetadata, EvidenceError> {
        let guard = self.state.read().expect("evidence lock poisoned");
        let rec = guard
            .records
            .get(&(tenant_id.clone(), evidence_id.clone()))
            .ok_or_else(|| EvidenceError::NotFound(evidence_id.to_string()))?;
        if let Some(sub) = &rec.metadata.subject_id {
            if self.keyring.is_shredded(tenant_id, sub) {
                let mut m = rec.metadata.clone();
                m.tombstoned = true;
                return Ok(m);
            }
        }
        Ok(rec.metadata.clone())
    }

    fn tombstone(
        &self,
        tenant_id: &TenantId,
        evidence_id: &EvidenceId,
    ) -> Result<(), EvidenceError> {
        let mut guard = self.state.write().expect("evidence lock poisoned");
        let rec = guard
            .records
            .get_mut(&(tenant_id.clone(), evidence_id.clone()))
            .ok_or_else(|| EvidenceError::NotFound(evidence_id.to_string()))?;
        rec.metadata.tombstoned = true;
        rec.payload = StoredPayload::Plain(Vec::new());
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Durable Filesystem Content-Addressed WORM Evidence Vault (`sync_all` + atomic rename)
// ---------------------------------------------------------------------------

pub struct FsEvidenceVault {
    root_dir: PathBuf,
    config: EvidenceVaultConfig,
    keyring: Arc<SubjectKeyRing>,
    index: RwLock<BTreeMap<DedupKey, EvidenceId>>,
}

impl FsEvidenceVault {
    pub fn open(
        root_dir: impl AsRef<Path>,
        config: EvidenceVaultConfig,
        keyring: Arc<SubjectKeyRing>,
    ) -> Result<Self, EvidenceError> {
        let root = root_dir.as_ref().to_path_buf();
        fs::create_dir_all(&root)?;
        let mut dedup = BTreeMap::new();
        for entry in fs::read_dir(&root)? {
            let entry = entry?;
            if entry.file_type()?.is_dir() {
                for obj in fs::read_dir(entry.path())? {
                    let obj = obj?;
                    if obj.path().extension().and_then(|s| s.to_str()) == Some("json") {
                        let data = fs::read(obj.path())?;
                        if let Ok(rec) = serde_json::from_slice::<StoredEvidenceRecord>(&data) {
                            if !rec.metadata.tombstoned {
                                dedup.insert(
                                    (
                                        rec.metadata.tenant_id.clone(),
                                        rec.metadata.subject_id.clone(),
                                        rec.metadata.content_hash,
                                    ),
                                    rec.metadata.evidence_id,
                                );
                            }
                        }
                    }
                }
            }
        }
        Ok(Self {
            root_dir: root,
            config,
            keyring,
            index: RwLock::new(dedup),
        })
    }

    fn object_path(&self, tenant_id: &TenantId, evidence_id: &EvidenceId) -> PathBuf {
        let tenant_hash = Sha256Digest::compute(tenant_id.as_str().as_bytes()).to_hex();
        self.root_dir
            .join(&tenant_hash[..16])
            .join(format!("{}.json", evidence_id.as_str()))
    }

    fn write_atomic(path: &Path, bytes: &[u8]) -> Result<(), EvidenceError> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let tmp_path = path.with_extension("json.tmp");
        {
            let mut f = File::create(&tmp_path)?;
            f.write_all(bytes)?;
            f.sync_all()?;
        }
        fs::rename(&tmp_path, path)?;
        Ok(())
    }

    /// Exposes the on-disk file path for fault-injection/bit-flip verification tests.
    pub fn raw_file_path(&self, tenant_id: &TenantId, evidence_id: &EvidenceId) -> PathBuf {
        self.object_path(tenant_id, evidence_id)
    }
}

impl EvidenceVault for FsEvidenceVault {
    fn ingest(&self, req: EvidenceIngestRequest) -> Result<EvidenceMetadata, EvidenceError> {
        validate_ingest_boundary(&self.config, &req)?;
        let content_hash = Sha256Digest::compute(&req.payload);
        let dedup_key = (req.tenant_id.clone(), req.subject_id.clone(), content_hash);

        {
            let guard = self.index.read().expect("fs evidence lock poisoned");
            if let Some(existing_id) = guard.get(&dedup_key) {
                if let Ok(meta) = self.get_metadata(&req.tenant_id, existing_id) {
                    if !meta.tombstoned {
                        return Ok(meta);
                    }
                }
            }
        }

        let evidence_id = EvidenceId::generate();
        let (stored_payload, encrypted) = if let Some(subject_id) = &req.subject_id {
            let env = self.keyring.encrypt_for_subject(
                &req.tenant_id,
                subject_id,
                evidence_id.as_str().as_bytes(),
                &req.payload,
            )?;
            (StoredPayload::Encrypted(env), true)
        } else {
            (StoredPayload::Plain(req.payload.clone()), false)
        };

        let stored_payload_hash = stored_payload.stored_hash();
        let metadata = EvidenceMetadata {
            evidence_id: evidence_id.clone(),
            tenant_id: req.tenant_id.clone(),
            subject_id: req.subject_id.clone(),
            source_uri: req.source_uri,
            mime_type: req.mime_type,
            content_hash,
            stored_payload_hash,
            byte_len: req.payload.len() as u64,
            ingested_at: Utc::now(),
            ingested_by: req.actor_id,
            encrypted,
            tombstoned: false,
        };

        let record = StoredEvidenceRecord {
            metadata: metadata.clone(),
            payload: stored_payload,
        };
        let encoded = serde_json::to_vec(&record)
            .map_err(|e| EvidenceError::InvalidTextEncoding(e.to_string()))?;
        let obj_path = self.object_path(&req.tenant_id, &evidence_id);
        Self::write_atomic(&obj_path, &encoded)?;

        let mut guard = self.index.write().expect("fs evidence lock poisoned");
        guard.insert(dedup_key, evidence_id);
        Ok(metadata)
    }

    fn get_verified(
        &self,
        tenant_id: &TenantId,
        evidence_id: &EvidenceId,
    ) -> Result<RetrievedEvidence, EvidenceError> {
        let obj_path = self.object_path(tenant_id, evidence_id);
        if !obj_path.exists() {
            return Err(EvidenceError::NotFound(evidence_id.to_string()));
        }
        let raw = fs::read(&obj_path)?;
        let rec: StoredEvidenceRecord = serde_json::from_slice(&raw).map_err(|e| {
            EvidenceError::IntegrityChecksumMismatch {
                evidence_id: evidence_id.to_string(),
                expected: "valid_evidence_json".to_string(),
                actual: format!("corrupted_json: {e}"),
            }
        })?;
        if &rec.metadata.tenant_id != tenant_id {
            return Err(EvidenceError::NotFound(evidence_id.to_string()));
        }
        if rec.metadata.tombstoned {
            return Err(EvidenceError::Tombstoned(evidence_id.to_string()));
        }

        let actual_stored = rec.payload.stored_hash();
        if actual_stored != rec.metadata.stored_payload_hash {
            return Err(EvidenceError::IntegrityChecksumMismatch {
                evidence_id: evidence_id.to_string(),
                expected: rec.metadata.stored_payload_hash.to_hex(),
                actual: actual_stored.to_hex(),
            });
        }

        let plaintext = match &rec.payload {
            StoredPayload::Plain(bytes) => bytes.clone(),
            StoredPayload::Encrypted(env) => self.keyring.decrypt_for_subject(
                tenant_id,
                env,
                evidence_id.as_str().as_bytes(),
            )?,
        };

        let actual_content = Sha256Digest::compute(&plaintext);
        if actual_content != rec.metadata.content_hash {
            return Err(EvidenceError::IntegrityChecksumMismatch {
                evidence_id: evidence_id.to_string(),
                expected: rec.metadata.content_hash.to_hex(),
                actual: actual_content.to_hex(),
            });
        }

        Ok(RetrievedEvidence {
            metadata: rec.metadata,
            plaintext,
        })
    }

    fn get_metadata(
        &self,
        tenant_id: &TenantId,
        evidence_id: &EvidenceId,
    ) -> Result<EvidenceMetadata, EvidenceError> {
        let obj_path = self.object_path(tenant_id, evidence_id);
        if !obj_path.exists() {
            return Err(EvidenceError::NotFound(evidence_id.to_string()));
        }
        let raw = fs::read(&obj_path)?;
        let mut rec: StoredEvidenceRecord = serde_json::from_slice(&raw).map_err(|e| {
            EvidenceError::IntegrityChecksumMismatch {
                evidence_id: evidence_id.to_string(),
                expected: "valid_evidence_json".to_string(),
                actual: format!("corrupted_json: {e}"),
            }
        })?;
        if &rec.metadata.tenant_id != tenant_id {
            return Err(EvidenceError::NotFound(evidence_id.to_string()));
        }
        if let Some(sub) = &rec.metadata.subject_id {
            if self.keyring.is_shredded(tenant_id, sub) {
                rec.metadata.tombstoned = true;
            }
        }
        Ok(rec.metadata)
    }

    fn tombstone(
        &self,
        tenant_id: &TenantId,
        evidence_id: &EvidenceId,
    ) -> Result<(), EvidenceError> {
        let obj_path = self.object_path(tenant_id, evidence_id);
        if !obj_path.exists() {
            return Err(EvidenceError::NotFound(evidence_id.to_string()));
        }
        let raw = fs::read(&obj_path)?;
        let mut rec: StoredEvidenceRecord = serde_json::from_slice(&raw)
            .map_err(|e| EvidenceError::InvalidTextEncoding(e.to_string()))?;
        rec.metadata.tombstoned = true;
        rec.payload = StoredPayload::Plain(Vec::new());
        let encoded = serde_json::to_vec(&rec)
            .map_err(|e| EvidenceError::InvalidTextEncoding(e.to_string()))?;
        Self::write_atomic(&obj_path, &encoded)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tenant_isolated_dedup_and_disk_bitflip_detection() {
        let temp_dir = std::env::temp_dir().join(format!(
            "basalt_ev_test_{}",
            EvidenceId::generate().as_str()
        ));
        let keyring = Arc::new(SubjectKeyRing::new());
        let vault = FsEvidenceVault::open(&temp_dir, EvidenceVaultConfig::default(), keyring).unwrap();

        let t_a = TenantId::new("tenant-a").unwrap();
        let t_b = TenantId::new("tenant-b").unwrap();
        let actor = PrincipalId::new("ingestor").unwrap();

        let meta_a1 = vault
            .ingest(EvidenceIngestRequest {
                tenant_id: t_a.clone(),
                actor_id: actor.clone(),
                subject_id: None,
                source_uri: "https://docs.acme.internal/runbook.md".to_string(),
                mime_type: "text/markdown".to_string(),
                payload: b"Primary port is 8443 over mTLS.".to_vec(),
            })
            .unwrap();

        // Identical content within Tenant A deduplicates deterministically
        let meta_a2 = vault
            .ingest(EvidenceIngestRequest {
                tenant_id: t_a.clone(),
                actor_id: actor.clone(),
                subject_id: None,
                source_uri: "https://docs.acme.internal/runbook.md".to_string(),
                mime_type: "text/markdown".to_string(),
                payload: b"Primary port is 8443 over mTLS.".to_vec(),
            })
            .unwrap();
        assert_eq!(meta_a1.evidence_id, meta_a2.evidence_id);

        // Tenant B cannot read Tenant A's evidence ID
        assert!(matches!(
            vault.get_verified(&t_b, &meta_a1.evidence_id),
            Err(EvidenceError::NotFound(_))
        ));

        // Corrupt a single payload byte on disk -> must trigger IntegrityChecksumMismatch
        let disk_path = vault.raw_file_path(&t_a, &meta_a1.evidence_id);
        let mut disk_text = String::from_utf8(fs::read(&disk_path).unwrap()).unwrap();
        // Replace one integer byte inside the Plain([..]) array ("56" for '8' -> "57" for '9')
        disk_text = disk_text.replacen("56,", "57,", 1);
        fs::write(&disk_path, disk_text.as_bytes()).unwrap();

        assert!(matches!(
            vault.get_verified(&t_a, &meta_a1.evidence_id),
            Err(EvidenceError::IntegrityChecksumMismatch { .. })
        ));

        let _ = fs::remove_dir_all(&temp_dir);
    }
}
