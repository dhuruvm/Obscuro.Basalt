#![forbid(unsafe_code)]

//! `basalt-store` implements the Bi-Temporal Canonical Memory Store for Basalt.
//!
//! Key guarantees:
//! - Orthogonal Valid Time `[valid_from, valid_until)` and Transaction Time `[recorded_at, superseded_at)`
//!   supporting deterministic `AS OF (valid_at, transaction_at)` time-travel queries (SQL:2011 / Snodgrass).
//! - Non-destructive supersession and explicit `ConflictGroup` formation when concurrent `Verified`
//!   facts disagree on `(tenant_id, subject, predicate)` over overlapping valid intervals.
//! - Checksummed binary-framed Write-Ahead Log (`store.wal`) with `sync_all` durability, torn-tail
//!   crash recovery, mid-log corruption detection, and atomic `snapshot.json` compaction.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::RwLock;

use basalt_core::{
    canonical_sha256, jcs, CoreError, FactValue, MemoryRecord, MemoryStatus, RecordId,
    Sha256Digest, SubjectId, TenantId,
};
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum StoreError {
    #[error("core validation error: {0}")]
    Core(#[from] CoreError),

    #[error("record `{0}` not found in tenant scope")]
    RecordNotFound(String),

    #[error("record semantic hash mismatch on `{record_id}`: expected {expected}, computed {computed}")]
    RecordHashMismatch {
        record_id: String,
        expected: String,
        computed: String,
    },

    #[error("supersession target `{0}` does not exist or belongs to another tenant")]
    InvalidSupersessionTarget(String),

    #[error("WAL mid-log corruption detected at frame {frame_index}: {reason}")]
    WalCorruption { frame_index: usize, reason: String },

    #[error("snapshot integrity mismatch: {0}")]
    SnapshotCorruption(String),

    #[error("I/O error in canonical store: {0}")]
    Io(#[from] std::io::Error),
}

#[derive(Clone, Debug, PartialEq)]
pub enum CommitOutcome {
    /// New canonical record inserted without conflict.
    Committed(MemoryRecord),
    /// Existing active record already captured identical `(subject, predicate, object)` over an overlapping window.
    Deduplicated(MemoryRecord),
    /// Explicitly superseded `old_id` and committed `new_record`.
    Superseded {
        old_id: RecordId,
        new_record: MemoryRecord,
    },
    /// Conflicting value detected for `(tenant, subject, predicate)` without explicit supersession;
    /// records are linked under `conflict_group_id` and transitioned to `MemoryStatus::Disputed`.
    ConflictDetected {
        conflict_group_id: String,
        conflicting_ids: Vec<RecordId>,
        record: MemoryRecord,
    },
}

impl CommitOutcome {
    pub fn record(&self) -> &MemoryRecord {
        match self {
            Self::Committed(r)
            | Self::Deduplicated(r)
            | Self::Superseded { new_record: r, .. }
            | Self::ConflictDetected { record: r, .. } => r,
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecoveryReport {
    pub loaded_from_snapshot: usize,
    pub replayed_wal_frames: usize,
    pub truncated_torn_tail_bytes: u64,
}

pub trait CanonicalStore: Send + Sync {
    fn commit_record(&self, record: MemoryRecord) -> Result<CommitOutcome, StoreError>;

    fn update_status(
        &self,
        tenant_id: &TenantId,
        record_id: &RecordId,
        new_status: MemoryStatus,
        now: DateTime<Utc>,
    ) -> Result<CommitOutcome, StoreError>;

    fn tombstone_subject(
        &self,
        tenant_id: &TenantId,
        subject_id: &SubjectId,
        now: DateTime<Utc>,
    ) -> Result<usize, StoreError>;

    fn get_record(
        &self,
        tenant_id: &TenantId,
        record_id: &RecordId,
    ) -> Result<Option<MemoryRecord>, StoreError>;

    fn query_as_of(
        &self,
        tenant_id: &TenantId,
        valid_at: DateTime<Utc>,
        transaction_at: DateTime<Utc>,
        allowed_statuses: Option<&BTreeSet<MemoryStatus>>,
    ) -> Result<Vec<MemoryRecord>, StoreError>;

    fn query_entity(
        &self,
        tenant_id: &TenantId,
        subject: &str,
        predicate: Option<&str>,
        valid_at: DateTime<Utc>,
    ) -> Result<Vec<MemoryRecord>, StoreError>;

    fn list_tenant_records(&self, tenant_id: &TenantId) -> Result<Vec<MemoryRecord>, StoreError>;

    /// Computes a deterministic RFC 8785 JCS SHA-256 digest across all active records of `tenant_id`.
    fn tenant_snapshot_hash(&self, tenant_id: &TenantId) -> Result<Sha256Digest, StoreError>;
}

#[derive(Clone, Debug, Serialize, Deserialize)]
enum WalMutation {
    UpsertBatch(Vec<MemoryRecord>),
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct PersistedSnapshot {
    format_version: u32,
    records: Vec<MemoryRecord>,
    records_hash: Sha256Digest,
}

#[derive(Default)]
struct StoreMemoryState {
    /// Partitioned physically by `(TenantId, RecordId)` in deterministic order.
    records: BTreeMap<(TenantId, RecordId), MemoryRecord>,
}

impl StoreMemoryState {
    fn apply_mutation(&mut self, mutation: WalMutation) {
        match mutation {
            WalMutation::UpsertBatch(batch) => {
                for rec in batch {
                    self.records
                        .insert((rec.tenant_id.clone(), rec.record_id.clone()), rec);
                }
            }
        }
    }

    fn tenant_records(&self, tenant_id: &TenantId) -> Vec<MemoryRecord> {
        self.records
            .iter()
            .filter(|((t, _), _)| t == tenant_id)
            .map(|(_, r)| r.clone())
            .collect()
    }
}

/// Pure Safe Rust bi-temporal canonical memory store backed by a checksummed `fsync` Write-Ahead Log
/// and atomic snapshots (or pure in-memory mode when initialized via `new_in_memory`).
pub struct WalCanonicalStore {
    dir: Option<PathBuf>,
    state: RwLock<StoreMemoryState>,
}

impl WalCanonicalStore {
    pub fn new_in_memory() -> Self {
        Self {
            dir: None,
            state: RwLock::new(StoreMemoryState::default()),
        }
    }

    /// Opens or recovers a durable `WalCanonicalStore` at `dir`, verifying snapshot digests
    /// and replaying WAL frames while safely truncating any incomplete crash-torn tail frame.
    pub fn open(dir: impl AsRef<Path>) -> Result<(Self, RecoveryReport), StoreError> {
        let root = dir.as_ref().to_path_buf();
        fs::create_dir_all(&root)?;

        let mut mem = StoreMemoryState::default();
        let mut report = RecoveryReport::default();

        let snap_path = root.join("snapshot.json");
        if snap_path.exists() {
            let bytes = fs::read(&snap_path)?;
            let snap: PersistedSnapshot = serde_json::from_slice(&bytes)
                .map_err(|e| StoreError::SnapshotCorruption(e.to_string()))?;
            let computed = canonical_sha256(&snap.records)?;
            if computed != snap.records_hash {
                return Err(StoreError::SnapshotCorruption(format!(
                    "expected {}, got {}",
                    snap.records_hash, computed
                )));
            }
            report.loaded_from_snapshot = snap.records.len();
            for rec in snap.records {
                let expected_hash = rec.compute_semantic_hash()?;
                if expected_hash != rec.record_hash {
                    return Err(StoreError::RecordHashMismatch {
                        record_id: rec.record_id.to_string(),
                        expected: rec.record_hash.to_hex(),
                        computed: expected_hash.to_hex(),
                    });
                }
                mem.records
                    .insert((rec.tenant_id.clone(), rec.record_id.clone()), rec);
            }
        }

        let wal_path = root.join("store.wal");
        if wal_path.exists() {
            let wal_bytes = fs::read(&wal_path)?;
            let mut offset = 0usize;
            let mut frame_index = 0usize;
            let mut valid_end_offset = 0usize;

            while offset < wal_bytes.len() {
                if wal_bytes.len() - offset < 36 {
                    // Crash-torn frame header at EOF -> truncate safely back to last committed boundary.
                    report.truncated_torn_tail_bytes = (wal_bytes.len() - offset) as u64;
                    break;
                }
                let len_bytes: [u8; 4] = wal_bytes[offset..offset + 4]
                    .try_into()
                    .expect("slice len 4");
                let payload_len = u32::from_le_bytes(len_bytes) as usize;
                let hash_bytes: [u8; 32] = wal_bytes[offset + 4..offset + 36]
                    .try_into()
                    .expect("slice len 32");
                let expected_digest = Sha256Digest::from_bytes(hash_bytes);

                let frame_end = offset.saturating_add(36).saturating_add(payload_len);
                if frame_end > wal_bytes.len() {
                    // Torn payload write at EOF -> truncate safely back to last committed boundary.
                    report.truncated_torn_tail_bytes = (wal_bytes.len() - offset) as u64;
                    break;
                }

                let payload = &wal_bytes[offset + 36..frame_end];
                let actual_digest = Sha256Digest::compute(payload);
                if actual_digest != expected_digest {
                    return Err(StoreError::WalCorruption {
                        frame_index,
                        reason: format!(
                            "frame SHA-256 mismatch: expected {expected_digest}, got {actual_digest}"
                        ),
                    });
                }

                let mutation: WalMutation = serde_json::from_slice(payload).map_err(|e| {
                    StoreError::WalCorruption {
                        frame_index,
                        reason: format!("invalid mutation JSON: {e}"),
                    }
                })?;
                mem.apply_mutation(mutation);
                report.replayed_wal_frames += 1;
                frame_index += 1;
                offset = frame_end;
                valid_end_offset = frame_end;
            }

            if report.truncated_torn_tail_bytes > 0 {
                let file = OpenOptions::new().write(true).open(&wal_path)?;
                file.set_len(valid_end_offset as u64)?;
                file.sync_all()?;
            }
        }

        Ok((
            Self {
                dir: Some(root),
                state: RwLock::new(mem),
            },
            report,
        ))
    }

    pub fn wal_path(&self) -> Option<PathBuf> {
        self.dir.as_ref().map(|d| d.join("store.wal"))
    }

    fn append_wal_frame(&self, mutation: &WalMutation) -> Result<(), StoreError> {
        let Some(root) = &self.dir else {
            return Ok(());
        };
        let payload = jcs::canonical_bytes(mutation)?;
        let digest = Sha256Digest::compute(&payload);
        let len_le = (payload.len() as u32).to_le_bytes();

        let wal_path = root.join("store.wal");
        let mut file = OpenOptions::new().create(true).append(true).open(wal_path)?;
        file.write_all(&len_le)?;
        file.write_all(digest.as_bytes())?;
        file.write_all(&payload)?;
        file.sync_all()?;
        Ok(())
    }

    /// Atomically compacts all in-memory records into `snapshot.json` via temp-write + `sync_all` + `rename`
    /// and resets `store.wal`.
    pub fn compact_snapshot(&self) -> Result<Sha256Digest, StoreError> {
        let mut guard = self.state.write().expect("store lock poisoned");
        let records: Vec<MemoryRecord> = guard.records.values().cloned().collect();
        let records_hash = canonical_sha256(&records)?;

        if let Some(root) = &self.dir {
            let snap = PersistedSnapshot {
                format_version: 1,
                records,
                records_hash,
            };
            let bytes = jcs::canonical_bytes(&snap)?;
            let tmp_path = root.join("snapshot.json.tmp");
            let final_path = root.join("snapshot.json");
            {
                let mut f = File::create(&tmp_path)?;
                f.write_all(&bytes)?;
                f.sync_all()?;
            }
            fs::rename(&tmp_path, &final_path)?;

            let wal_path = root.join("store.wal");
            if wal_path.exists() {
                let f = OpenOptions::new().write(true).truncate(true).open(&wal_path)?;
                f.sync_all()?;
            }
        }
        // Keep guard alive through compaction so no concurrent WAL write races truncation.
        let _ = &mut *guard;
        Ok(records_hash)
    }

    fn adjudicate_and_prepare(
        mem: &StoreMemoryState,
        mut incoming: MemoryRecord,
    ) -> Result<(Vec<MemoryRecord>, CommitOutcome), StoreError> {
        incoming.temporal.validate()?;
        let computed = incoming.compute_semantic_hash()?;
        if computed != incoming.record_hash {
            return Err(StoreError::RecordHashMismatch {
                record_id: incoming.record_id.to_string(),
                expected: incoming.record_hash.to_hex(),
                computed: computed.to_hex(),
            });
        }

        let mut batch = Vec::new();

        // 1. Handle explicit supersession first
        if let Some(prev_id) = incoming.supersedes.clone() {
            let Some(mut prev_rec) = mem
                .records
                .get(&(incoming.tenant_id.clone(), prev_id.clone()))
                .cloned()
            else {
                return Err(StoreError::InvalidSupersessionTarget(prev_id.to_string()));
            };
            prev_rec.status = MemoryStatus::Superseded;
            prev_rec.temporal.superseded_at = Some(incoming.temporal.recorded_at);
            prev_rec.refresh_hash()?;
            batch.push(prev_rec);
            batch.push(incoming.clone());
            return Ok((
                batch,
                CommitOutcome::Superseded {
                    old_id: prev_id,
                    new_record: incoming,
                },
            ));
        }

        // 2. Check active records in the same tenant + subject + predicate for exact duplicate or conflict
        let normalized_subject = incoming.subject.trim().to_lowercase();
        let normalized_predicate = incoming.predicate.trim().to_lowercase();

        let mut overlapping_peers: Vec<MemoryRecord> = mem
            .records
            .values()
            .filter(|r| {
                r.tenant_id == incoming.tenant_id
                    && r.record_id != incoming.record_id
                    && r.temporal.superseded_at.is_none()
                    && matches!(r.status, MemoryStatus::Verified | MemoryStatus::Disputed)
                    && r.subject.trim().to_lowercase() == normalized_subject
                    && r.predicate.trim().to_lowercase() == normalized_predicate
                    && r.temporal.valid_overlaps(&incoming.temporal)
            })
            .cloned()
            .collect();

        if incoming.status == MemoryStatus::Verified {
            if let Some(exact_dup) = overlapping_peers
                .iter()
                .find(|r| r.object == incoming.object && r.status == MemoryStatus::Verified)
            {
                return Ok((Vec::new(), CommitOutcome::Deduplicated(exact_dup.clone())));
            }

            let conflicting: Vec<&mut MemoryRecord> = overlapping_peers
                .iter_mut()
                .filter(|r| r.object != incoming.object)
                .collect();

            if !conflicting.is_empty() {
                let group_seed = format!(
                    "{}:{}:{}",
                    incoming.tenant_id, normalized_subject, normalized_predicate
                );
                let conflict_group_id = format!(
                    "cg_{}",
                    &Sha256Digest::compute(group_seed.as_bytes()).to_hex()[..16]
                );

                let mut conflicting_ids = Vec::new();
                for peer in overlapping_peers
                    .into_iter()
                    .filter(|r| r.object != incoming.object)
                {
                    let mut updated_peer = peer;
                    conflicting_ids.push(updated_peer.record_id.clone());
                    updated_peer.status = MemoryStatus::Disputed;
                    updated_peer.conflict_group = Some(conflict_group_id.clone());
                    updated_peer.refresh_hash()?;
                    batch.push(updated_peer);
                }

                incoming.status = MemoryStatus::Disputed;
                incoming.conflict_group = Some(conflict_group_id.clone());
                incoming.refresh_hash()?;
                batch.push(incoming.clone());

                return Ok((
                    batch,
                    CommitOutcome::ConflictDetected {
                        conflict_group_id,
                        conflicting_ids,
                        record: incoming,
                    },
                ));
            }
        }

        batch.push(incoming.clone());
        Ok((batch, CommitOutcome::Committed(incoming)))
    }
}

impl CanonicalStore for WalCanonicalStore {
    fn commit_record(&self, record: MemoryRecord) -> Result<CommitOutcome, StoreError> {
        let mut guard = self.state.write().expect("store lock poisoned");
        let (batch, outcome) = Self::adjudicate_and_prepare(&guard, record)?;
        if !batch.is_empty() {
            let mutation = WalMutation::UpsertBatch(batch);
            self.append_wal_frame(&mutation)?;
            guard.apply_mutation(mutation);
        }
        Ok(outcome)
    }

    fn update_status(
        &self,
        tenant_id: &TenantId,
        record_id: &RecordId,
        new_status: MemoryStatus,
        now: DateTime<Utc>,
    ) -> Result<CommitOutcome, StoreError> {
        let mut guard = self.state.write().expect("store lock poisoned");
        let Some(mut existing) = guard
            .records
            .get(&(tenant_id.clone(), record_id.clone()))
            .cloned()
        else {
            return Err(StoreError::RecordNotFound(record_id.to_string()));
        };

        existing.status = new_status;
        if matches!(
            new_status,
            MemoryStatus::Superseded | MemoryStatus::Rejected | MemoryStatus::Expired
        ) {
            existing.temporal.superseded_at = Some(now);
        }
        if new_status == MemoryStatus::Verified {
            existing.conflict_group = None;
        }
        existing.refresh_hash()?;

        if new_status == MemoryStatus::Verified {
            let (batch, outcome) = Self::adjudicate_and_prepare(&guard, existing)?;
            if !batch.is_empty() {
                let mutation = WalMutation::UpsertBatch(batch);
                self.append_wal_frame(&mutation)?;
                guard.apply_mutation(mutation);
            }
            Ok(outcome)
        } else {
            let mutation = WalMutation::UpsertBatch(vec![existing.clone()]);
            self.append_wal_frame(&mutation)?;
            guard.apply_mutation(mutation);
            Ok(CommitOutcome::Committed(existing))
        }
    }

    fn tombstone_subject(
        &self,
        tenant_id: &TenantId,
        subject_id: &SubjectId,
        now: DateTime<Utc>,
    ) -> Result<usize, StoreError> {
        let mut guard = self.state.write().expect("store lock poisoned");
        let mut scrubbed = Vec::new();
        for ((t, _), rec) in &guard.records {
            if t == tenant_id && rec.subject_id.as_ref() == Some(subject_id) && rec.status != MemoryStatus::Tombstoned {
                let mut r = rec.clone();
                r.status = MemoryStatus::Tombstoned;
                r.temporal.superseded_at = Some(now);
                r.object = FactValue::Text("[REDACTED_CRYPTO_SHREDDED]".to_string());
                r.text_summary = "[REDACTED_CRYPTO_SHREDDED]".to_string();
                r.embedding = None;
                r.refresh_hash()?;
                scrubbed.push(r);
            }
        }
        let count = scrubbed.len();
        if count > 0 {
            let mutation = WalMutation::UpsertBatch(scrubbed);
            self.append_wal_frame(&mutation)?;
            guard.apply_mutation(mutation);
        }
        Ok(count)
    }

    fn get_record(
        &self,
        tenant_id: &TenantId,
        record_id: &RecordId,
    ) -> Result<Option<MemoryRecord>, StoreError> {
        let guard = self.state.read().expect("store lock poisoned");
        Ok(guard
            .records
            .get(&(tenant_id.clone(), record_id.clone()))
            .cloned())
    }

    fn query_as_of(
        &self,
        tenant_id: &TenantId,
        valid_at: DateTime<Utc>,
        transaction_at: DateTime<Utc>,
        allowed_statuses: Option<&BTreeSet<MemoryStatus>>,
    ) -> Result<Vec<MemoryRecord>, StoreError> {
        let guard = self.state.read().expect("store lock poisoned");
        let out = guard
            .records
            .iter()
            .filter(|((t, _), r)| {
                t == tenant_id
                    && r.status != MemoryStatus::Tombstoned
                    && r.temporal.is_active_as_of(valid_at, transaction_at)
                    && allowed_statuses.is_none_or(|set| set.contains(&r.status))
            })
            .map(|(_, r)| r.clone())
            .collect();
        Ok(out)
    }

    fn query_entity(
        &self,
        tenant_id: &TenantId,
        subject: &str,
        predicate: Option<&str>,
        valid_at: DateTime<Utc>,
    ) -> Result<Vec<MemoryRecord>, StoreError> {
        let subj_norm = subject.trim().to_lowercase();
        let pred_norm = predicate.map(|p| p.trim().to_lowercase());
        let guard = self.state.read().expect("store lock poisoned");
        let out = guard
            .records
            .iter()
            .filter(|((t, _), r)| {
                t == tenant_id
                    && r.temporal.superseded_at.is_none()
                    && r.temporal.is_valid_at(valid_at)
                    && matches!(r.status, MemoryStatus::Verified | MemoryStatus::Disputed)
                    && r.subject.trim().to_lowercase() == subj_norm
                    && pred_norm
                        .as_ref()
                        .is_none_or(|p| r.predicate.trim().to_lowercase() == *p)
            })
            .map(|(_, r)| r.clone())
            .collect();
        Ok(out)
    }

    fn list_tenant_records(&self, tenant_id: &TenantId) -> Result<Vec<MemoryRecord>, StoreError> {
        let guard = self.state.read().expect("store lock poisoned");
        Ok(guard.tenant_records(tenant_id))
    }

    fn tenant_snapshot_hash(&self, tenant_id: &TenantId) -> Result<Sha256Digest, StoreError> {
        let guard = self.state.read().expect("store lock poisoned");
        let hashes: Vec<Sha256Digest> = guard
            .records
            .iter()
            .filter(|((t, _), r)| {
                t == tenant_id
                    && r.temporal.superseded_at.is_none()
                    && r.status == MemoryStatus::Verified
            })
            .map(|(_, r)| r.record_hash)
            .collect();
        Ok(canonical_sha256(&hashes)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use basalt_core::{BiTemporalInterval, MemoryClass, PrincipalId, TrustTier};
    use chrono::TimeZone;

    fn make_record(
        tenant: &TenantId,
        subject: &str,
        predicate: &str,
        val: &str,
        t: DateTime<Utc>,
        supersedes: Option<RecordId>,
    ) -> MemoryRecord {
        let mut rec = MemoryRecord {
            record_id: RecordId::generate(),
            tenant_id: tenant.clone(),
            memory_class: MemoryClass::SemanticFact,
            subject_id: None,
            subject: subject.to_string(),
            predicate: predicate.to_string(),
            object: FactValue::Text(val.to_string()),
            text_summary: format!("{subject} {predicate} is {val}"),
            evidence: Vec::new(),
            status: MemoryStatus::Verified,
            temporal: BiTemporalInterval::new(t, None, t).unwrap(),
            supersedes,
            conflict_group: None,
            trust_tier: TrustTier::Tier2AuthenticatedSource,
            initial_confidence: 0.95,
            policy_tags: BTreeSet::new(),
            embedding: None,
            author_principal: PrincipalId::new("ingestor").unwrap(),
            record_hash: Sha256Digest::ZERO,
        };
        rec.refresh_hash().unwrap();
        rec
    }

    #[test]
    fn conflict_detection_and_torn_wal_crash_recovery() {
        let dir = std::env::temp_dir().join(format!(
            "basalt_store_test_{}",
            RecordId::generate().as_str()
        ));
        let tenant = TenantId::new("acme").unwrap();
        let t0 = Utc.with_ymd_and_hms(2026, 5, 1, 0, 0, 0).unwrap();

        let r1_id = {
            let (store, _) = WalCanonicalStore::open(&dir).unwrap();
            let r1 = make_record(&tenant, "api-gateway", "tls_port", "8443", t0, None);
            let id = r1.record_id.clone();
            assert!(matches!(
                store.commit_record(r1).unwrap(),
                CommitOutcome::Committed(_)
            ));

            // Conflicting write without supersession -> must transition both to Disputed
            let r2 = make_record(&tenant, "api-gateway", "tls_port", "8080", t0, None);
            let outcome = store.commit_record(r2).unwrap();
            assert!(matches!(outcome, CommitOutcome::ConflictDetected { .. }));
            id
        };

        // Simulate a power-loss torn write at the tail of store.wal (append 19 garbage partial bytes)
        let wal_file = dir.join("store.wal");
        {
            let mut f = OpenOptions::new().append(true).open(&wal_file).unwrap();
            f.write_all(&[0xAA; 19]).unwrap();
            f.sync_all().unwrap();
        }

        // Re-open store -> must recover cleanly, report 19 truncated torn bytes, and preserve Disputed state!
        let (recovered, report) = WalCanonicalStore::open(&dir).unwrap();
        assert_eq!(report.replayed_wal_frames, 2);
        assert_eq!(report.truncated_torn_tail_bytes, 19);

        let loaded_r1 = recovered.get_record(&tenant, &r1_id).unwrap().unwrap();
        assert_eq!(loaded_r1.status, MemoryStatus::Disputed);
        assert!(loaded_r1.conflict_group.is_some());

        let _ = fs::remove_dir_all(&dir);
    }
}
