#![forbid(unsafe_code)]

//! # Basalt
//!
//! **Basalt** is an evidence-validated Rust memory integrity plane for long-lived AI assistants,
//! autonomous agents, RAG pipelines, and ML fine-tuning workflows.
//!
//! Every crate in the Basalt workspace enforces `#![forbid(unsafe_code)]`.
//!
//! ## Architectural Guarantees
//! 1. **Immutable Provenance (`basalt-evidence`):** Raw source artifacts are SHA-256 content-addressed
//!    in a WORM vault and re-verified on every read.
//! 2. **Zero-Trust Write Adjudication (`basalt-policy`):** Model outputs (`PrincipalRole::ModelRuntime`)
//!    are prohibited from directly entering `Verified` canonical memory (mitigating MINJA query-only
//!    self-poisoning), and prompt-injection directives are quarantined automatically.
//! 3. **Bi-Temporal Canonical Truth (`basalt-store`):** Facts track orthogonal *Valid Time* and
//!    *Transaction Time* (`AS OF` queries), forming explicit `ConflictGroup`s instead of silently
//!    overwriting disagreed truths.
//! 4. **Zero-Leakage Multi-Tenant Hybrid Retrieval (`basalt-index` + `basalt-retrieval`):** Physical
//!    per-tenant BM25 + vector shards fuse via Reciprocal Rank Fusion (`k = 60`) with pre-search ACL
//!    enforcement and exponential confidence decay.
//! 5. **Three-Valued Grounding Verification (`basalt-verifier`):** Claims are deterministically checked
//!    as `Supported`, `Contradicted` (intrinsic hallucination), or `Unsupported` (extrinsic confabulation).
//! 6. **GDPR Crypto-Shredding + Tamper-Evident Merkle Audits (`basalt-crypto`):** Per-subject
//!    ChaCha20-Poly1305 key destruction purges PII per NIST SP 800-88 without invalidating RFC 6962
//!    Merkle inclusion or consistency proofs.
//! 7. **ML Checkpoint & Safetensors Authentication (`basalt-checkpoint`):** Verifies Ed25519 manifests,
//!    LoRA adapter-to-memory lineage, and `.safetensors` binary zero-hole/zero-overlap invariants.

use std::path::Path;
use std::sync::Arc;

pub use basalt_checkpoint as checkpoint;
pub use basalt_core as core;
pub use basalt_crypto as crypto;
pub use basalt_evidence as evidence;
pub use basalt_index as index;
pub use basalt_policy as policy;
pub use basalt_retrieval as retrieval;
pub use basalt_store as store;
pub use basalt_verifier as verifier;

/// Semantic version of the `basalt` workspace crate.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// Geological release codename for the `0.1.x` series (*Columnar Basalt* — interlocking hexagonal pillars).
pub const RELEASE_CODENAME: &str = "Columnar";

use basalt_core::{
    BiTemporalInterval, CandidateWrite, CoreError, EvidenceId, MemoryRecord, MemoryStatus,
    Principal, RecordId, SubjectId, TenantId,
};
use basalt_crypto::{
    AuditAction, AuditLedger, CryptoError, ShredReceipt, SignedTreeHead, SigningKeyPair,
    SubjectKeyRing,
};
use basalt_evidence::{
    EvidenceError, EvidenceIngestRequest, EvidenceMetadata, EvidenceVault, EvidenceVaultConfig,
    FsEvidenceVault, InMemoryEvidenceVault,
};
use basalt_index::{DeterministicEmbedder, HybridIndexManager, IndexError, IndexManifest};
use basalt_policy::{PolicyConfig, PolicyEngine, PolicyError, WriteDecision};
use basalt_retrieval::{RetrievalError, RetrievalGateway, RetrievalQuery, RetrievalResponse};
use basalt_store::{CanonicalStore, CommitOutcome, RecoveryReport, StoreError, WalCanonicalStore};
use basalt_verifier::{
    ClaimVerifier, DraftClaim, VerificationReport, VerifierConfig, VerifierError,
};
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use thiserror::Error;

pub mod prelude {
    pub use crate::{BasaltEngine, BasaltError, ErasureReport, WriteSubmissionOutcome};
    pub use basalt_checkpoint::{
        build_safetensors_bytes, detect_post_training_memory_drift, validate_safetensors_bytes,
        AdapterLineage, ArtifactFormat, CheckpointManifest, CheckpointVerifyPolicy, MlFramework,
        ShardDescriptor, TensorDtype,
    };
    pub use basalt_core::{
        BiTemporalInterval, CandidateWrite, EvidenceId, EvidenceRef, FactValue, MemoryClass,
        MemoryRecord, MemoryStatus, Principal, PrincipalId, PrincipalRole, RecordId, Sha256Digest,
        SubjectId, TenantId, TrustTier,
    };
    pub use basalt_crypto::{AuditAction, SignedTreeHead, SigningKeyPair};
    pub use basalt_policy::{PolicyConfig, WriteDecision};
    pub use basalt_retrieval::{RetrievalQuery, RetrievalResponse};
    pub use basalt_store::CommitOutcome;
    pub use basalt_verifier::{
        ClaimVerdict, DraftClaim, GatewayRecommendation, VerificationReport, VerifierConfig,
    };
}

#[derive(Debug, Error)]
pub enum BasaltError {
    #[error("core error: {0}")]
    Core(#[from] CoreError),

    #[error("crypto error: {0}")]
    Crypto(#[from] CryptoError),

    #[error("evidence vault error: {0}")]
    Evidence(#[from] EvidenceError),

    #[error("canonical store error: {0}")]
    Store(#[from] StoreError),

    #[error("index error: {0}")]
    Index(#[from] IndexError),

    #[error("policy violation: {0}")]
    Policy(#[from] PolicyError),

    #[error("retrieval error: {0}")]
    Retrieval(#[from] RetrievalError),

    #[error("verifier error: {0}")]
    Verifier(#[from] VerifierError),

    #[error("checkpoint error: {0}")]
    Checkpoint(#[from] basalt_checkpoint::CheckpointError),
}

#[derive(Clone, Debug, PartialEq)]
pub enum WriteSubmissionOutcome {
    Stored {
        decision: WriteDecision,
        commit: Box<CommitOutcome>,
    },
    Rejected {
        reason: String,
    },
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ErasureReport {
    pub receipt: ShredReceipt,
    pub tombstoned_canonical_records: usize,
    pub post_erasure_audit_sth: SignedTreeHead,
}

/// Unified, thread-safe Memory Integrity Plane coordinating evidence storage, policy adjudication,
/// bi-temporal canonical transactions, Blue/Green hybrid indexing, retrieval, citation verification,
/// crypto-shredding, and Merkle audit logging.
pub struct BasaltEngine {
    keyring: Arc<SubjectKeyRing>,
    audit: AuditLedger,
    vault: Box<dyn EvidenceVault>,
    store: WalCanonicalStore,
    index: HybridIndexManager,
    embedder: DeterministicEmbedder,
    policy: PolicyEngine,
    verifier_config: VerifierConfig,
}

impl BasaltEngine {
    /// Creates a fast, self-contained in-memory `BasaltEngine`.
    pub fn new_in_memory(audit_signer: SigningKeyPair) -> Self {
        let keyring = Arc::new(SubjectKeyRing::new());
        let embedder = DeterministicEmbedder::new(64);
        let index = HybridIndexManager::new(embedder.model_version());
        Self {
            vault: Box::new(InMemoryEvidenceVault::new(
                EvidenceVaultConfig::default(),
                Arc::clone(&keyring),
            )),
            keyring,
            audit: AuditLedger::new_in_memory(audit_signer),
            store: WalCanonicalStore::new_in_memory(),
            index,
            embedder,
            policy: PolicyEngine::new(PolicyConfig::default()),
            verifier_config: VerifierConfig::default(),
        }
    }

    /// Opens or recovers an `fsync`-durable `BasaltEngine` rooted at `root_dir`, replaying
    /// the canonical WAL, verifying the hash-chained Merkle audit ledger, and rebuilding
    /// derived per-tenant indexes from verified canonical state.
    pub fn open_durable(
        root_dir: impl AsRef<Path>,
        audit_signer: SigningKeyPair,
    ) -> Result<(Self, RecoveryReport), BasaltError> {
        let root = root_dir.as_ref();
        let keyring = Arc::new(SubjectKeyRing::new());
        let vault = FsEvidenceVault::open(
            root.join("evidence"),
            EvidenceVaultConfig::default(),
            Arc::clone(&keyring),
        )?;
        let (store, recovery) = WalCanonicalStore::open(root.join("store"))?;
        let audit = AuditLedger::open_durable(root.join("audit").join("audit.jsonl"), audit_signer)?;
        let embedder = DeterministicEmbedder::new(64);
        let index = HybridIndexManager::new(embedder.model_version());

        Ok((
            Self {
                keyring,
                audit,
                vault: Box::new(vault),
                store,
                index,
                embedder,
                policy: PolicyEngine::new(PolicyConfig::default()),
                verifier_config: VerifierConfig::default(),
            },
            recovery,
        ))
    }

    pub fn with_policy_config(mut self, config: PolicyConfig) -> Self {
        self.policy = PolicyEngine::new(config);
        self
    }

    pub fn with_verifier_config(mut self, config: VerifierConfig) -> Self {
        self.verifier_config = config;
        self
    }

    pub fn audit_ledger(&self) -> &AuditLedger {
        &self.audit
    }

    pub fn canonical_store(&self) -> &WalCanonicalStore {
        &self.store
    }

    pub fn evidence_vault(&self) -> &dyn EvidenceVault {
        &*self.vault
    }

    pub fn index_manager(&self) -> &HybridIndexManager {
        &self.index
    }

    /// Ingests raw source bytes into the tenant's content-addressed WORM vault (encrypting under a
    /// dedicated ChaCha20-Poly1305 DEK when `subject_id` is supplied) and commits a Merkle audit leaf.
    pub fn ingest_evidence(
        &self,
        principal: &Principal,
        source_uri: impl Into<String>,
        mime_type: impl Into<String>,
        payload: Vec<u8>,
        subject_id: Option<SubjectId>,
    ) -> Result<EvidenceMetadata, BasaltError> {
        let meta = self.vault.ingest(EvidenceIngestRequest {
            tenant_id: principal.tenant_id.clone(),
            actor_id: principal.id.clone(),
            subject_id,
            source_uri: source_uri.into(),
            mime_type: mime_type.into(),
            payload,
        })?;

        self.audit.append(
            principal.tenant_id.clone(),
            principal.id.clone(),
            AuditAction::EvidenceIngested,
            meta.evidence_id.as_str(),
            if meta.encrypted {
                "ingested_encrypted_worm"
            } else {
                "ingested_plain_worm"
            },
            Some(meta.stored_payload_hash),
        )?;

        Ok(meta)
    }

    /// Adjudicates a `CandidateWrite` through `basalt-policy`, resolves and verifies all referenced
    /// `EvidenceId`s in the tenant's WORM vault, commits to `basalt-store`, refreshes the tenant's
    /// Blue/Green hybrid index generation if `Verified` state changed, and appends audit events.
    pub fn submit_write(
        &self,
        principal: &Principal,
        candidate: CandidateWrite,
    ) -> Result<WriteSubmissionOutcome, BasaltError> {
        let now = Utc::now();
        let decision = self.policy.evaluate_write(principal, &candidate, now)?;

        let Some(target_status) = decision.target_status() else {
            let reason = match &decision {
                WriteDecision::Reject { reason } => reason.clone(),
                _ => "rejected".to_string(),
            };
            self.audit.append(
                principal.tenant_id.clone(),
                principal.id.clone(),
                AuditAction::MemoryWriteEvaluated,
                format!("{}:{}", candidate.subject, candidate.predicate),
                format!("rejected: {reason}"),
                None,
            )?;
            return Ok(WriteSubmissionOutcome::Rejected { reason });
        };

        // Resolve and verify every referenced EvidenceId within the caller's tenant scope
        let mut evidence_refs = Vec::with_capacity(candidate.evidence_ids.len());
        for ev_id in &candidate.evidence_ids {
            let verified_ev = self.vault.get_verified(&principal.tenant_id, ev_id)?;
            evidence_refs.push(verified_ev.metadata.to_evidence_ref());
        }

        let temporal = BiTemporalInterval::new(candidate.valid_from, candidate.valid_until, now)?;
        let mut record = MemoryRecord {
            record_id: RecordId::generate(),
            tenant_id: candidate.tenant_id.clone(),
            memory_class: candidate.memory_class,
            subject_id: candidate.subject_id,
            subject: candidate.subject,
            predicate: candidate.predicate,
            object: candidate.object,
            text_summary: candidate.text_summary,
            evidence: evidence_refs,
            status: target_status,
            temporal,
            supersedes: candidate.supersedes,
            conflict_group: None,
            trust_tier: principal.role.default_trust_tier(),
            initial_confidence: candidate.initial_confidence,
            policy_tags: candidate.policy_tags,
            embedding: candidate.embedding,
            author_principal: principal.id.clone(),
            record_hash: basalt_core::Sha256Digest::ZERO,
        };
        record.refresh_hash()?;

        let commit = self.store.commit_record(record)?;
        let committed_rec = commit.record();

        let (audit_action, decision_label) = match &commit {
            CommitOutcome::ConflictDetected {
                conflict_group_id, ..
            } => (
                AuditAction::MemoryConflictDetected,
                format!("disputed:{conflict_group_id}"),
            ),
            CommitOutcome::Superseded { old_id, .. } => (
                AuditAction::MemoryRecordCommitted,
                format!("superseded:{old_id}"),
            ),
            CommitOutcome::Deduplicated(_) => (
                AuditAction::MemoryRecordCommitted,
                "deduplicated".to_string(),
            ),
            CommitOutcome::Committed(r) => (
                AuditAction::MemoryRecordCommitted,
                format!("committed:{:?}", r.status),
            ),
        };

        self.audit.append(
            principal.tenant_id.clone(),
            principal.id.clone(),
            audit_action,
            committed_rec.record_id.as_str(),
            decision_label,
            Some(committed_rec.record_hash),
        )?;

        // Rebuild derived Blue/Green index shard whenever Verified or Disputed state mutates
        if matches!(
            committed_rec.status,
            MemoryStatus::Verified | MemoryStatus::Disputed
        ) {
            self.rebuild_tenant_index(&principal.tenant_id, &principal.id)?;
        }

        Ok(WriteSubmissionOutcome::Stored {
            decision,
            commit: Box::new(commit),
        })
    }

    /// Allows an authorized `HumanReviewer` or `SystemAdmin` to approve (`Verified`) or reject
    /// (`Rejected`) a held `Candidate` or `Disputed` record.
    pub fn review_record(
        &self,
        reviewer: &Principal,
        record_id: &RecordId,
        approve: bool,
    ) -> Result<CommitOutcome, BasaltError> {
        self.policy
            .authorize_review_action(reviewer, &reviewer.tenant_id)?;
        let target_status = if approve {
            MemoryStatus::Verified
        } else {
            MemoryStatus::Rejected
        };
        let outcome =
            self.store
                .update_status(&reviewer.tenant_id, record_id, target_status, Utc::now())?;
        self.audit.append(
            reviewer.tenant_id.clone(),
            reviewer.id.clone(),
            AuditAction::MemoryRecordPromoted,
            record_id.as_str(),
            format!("review_outcome:{target_status:?}"),
            Some(outcome.record().record_hash),
        )?;
        self.rebuild_tenant_index(&reviewer.tenant_id, &reviewer.id)?;
        Ok(outcome)
    }

    /// Rebuilds the derived Blue/Green hybrid index shard for `tenant_id` from `basalt-store`.
    pub fn repair_and_rebuild_index(
        &self,
        principal: &Principal,
    ) -> Result<IndexManifest, BasaltError> {
        self.rebuild_tenant_index(&principal.tenant_id, &principal.id)
    }

    fn rebuild_tenant_index(
        &self,
        tenant_id: &TenantId,
        actor_id: &basalt_core::PrincipalId,
    ) -> Result<IndexManifest, BasaltError> {
        let records = self.store.list_tenant_records(tenant_id)?;
        let manifest = self.index.rebuild_tenant_generation(
            tenant_id,
            &records,
            Some(&self.embedder),
        )?;
        self.audit.append(
            tenant_id.clone(),
            actor_id.clone(),
            AuditAction::IndexGenerationSwapped,
            format!("gen_{}", manifest.generation_id),
            format!("ready_count:{}", manifest.record_count),
            Some(manifest.source_snapshot_hash),
        )?;
        Ok(manifest)
    }

    /// Executes authorized pre-filtered hybrid BM25 + Vector RRF retrieval and logs an audit event.
    pub fn retrieve(&self, query: &RetrievalQuery) -> Result<RetrievalResponse, BasaltError> {
        // Ensure index shard is synchronized if canonical records already exist after recovery
        let store_snap = self.store.tenant_snapshot_hash(&query.tenant_id)?;
        if !self.index.is_in_sync(&query.tenant_id, &store_snap) {
            self.rebuild_tenant_index(&query.tenant_id, &query.principal.id)?;
        }

        let gateway = RetrievalGateway::new(
            &self.store,
            &*self.vault,
            &self.index,
            &self.policy,
            Some(&self.embedder),
        );
        let resp = gateway.retrieve(query)?;
        self.audit.append(
            query.tenant_id.clone(),
            query.principal.id.clone(),
            AuditAction::MemoryRetrieved,
            format!("hits:{}", resp.items.len()),
            format!("conflicts:{}", resp.conflict_alerts.len()),
            None,
        )?;
        Ok(resp)
    }

    /// Verifies model-generated claims and citations against `basalt-store` and `basalt-evidence`.
    pub fn verify_output(
        &self,
        principal: &Principal,
        claims: &[DraftClaim],
        valid_at: DateTime<Utc>,
    ) -> Result<VerificationReport, BasaltError> {
        let verifier =
            ClaimVerifier::new(&self.store, &*self.vault, self.verifier_config.clone());
        let report = verifier.verify_claims(&principal.tenant_id, claims, valid_at)?;
        self.audit.append(
            principal.tenant_id.clone(),
            principal.id.clone(),
            AuditAction::OutputVerified,
            format!("claims:{}", claims.len()),
            format!("recommendation:{:?}", report.recommendation),
            None,
        )?;
        Ok(report)
    }

    /// Executes NIST SP 800-88 cryptographic erasure for `subject_id` within `admin.tenant_id`:
    /// 1. Destroys and zeroizes the subject's ChaCha20-Poly1305 DEK in `SubjectKeyRing`.
    /// 2. Tombstones and scrubs canonical records tied to `subject_id` in `basalt-store`.
    /// 3. Atomically rebuilds the tenant's derived BM25/vector index so erased tokens vanish.
    /// 4. Commits a signed Merkle audit receipt without breaking any prior audit root.
    pub fn crypto_shred_subject(
        &self,
        admin: &Principal,
        subject_id: &SubjectId,
    ) -> Result<ErasureReport, BasaltError> {
        self.policy
            .authorize_review_action(admin, &admin.tenant_id)?;
        let receipt = self.keyring.shred_subject(&admin.tenant_id, subject_id);
        let tombstoned_canonical_records =
            self.store
                .tombstone_subject(&admin.tenant_id, subject_id, receipt.shredded_at)?;
        self.rebuild_tenant_index(&admin.tenant_id, &admin.id)?;
        self.audit.append(
            admin.tenant_id.clone(),
            admin.id.clone(),
            AuditAction::SubjectCryptoShredded,
            subject_id.as_str(),
            format!("tombstoned_records:{tombstoned_canonical_records}"),
            None,
        )?;
        let post_erasure_audit_sth = self.audit.signed_tree_head()?;
        Ok(ErasureReport {
            receipt,
            tombstoned_canonical_records,
            post_erasure_audit_sth,
        })
    }

    /// Re-verifies the entire hash-chained RFC 6962 Merkle audit log and returns a fresh Ed25519 Signed Tree Head.
    pub fn verify_audit_integrity(&self) -> Result<SignedTreeHead, BasaltError> {
        let _ = self.audit.verify_full_chain()?;
        let sth = self.audit.signed_tree_head()?;
        sth.verify()?;
        Ok(sth)
    }

    pub fn lookup_evidence(
        &self,
        principal: &Principal,
        evidence_id: &EvidenceId,
    ) -> Result<basalt_evidence::RetrievedEvidence, BasaltError> {
        Ok(self.vault.get_verified(&principal.tenant_id, evidence_id)?)
    }
}

#[cfg(test)]
mod tests {
    use super::prelude::*;
    use chrono::Duration;

    #[test]
    fn end_to_end_candidate_review_promotion_and_adapter_lineage_drift() {
        let engine = BasaltEngine::new_in_memory(SigningKeyPair::from_seed([55u8; 32]));
        let tenant = TenantId::new("ml-ops-lab").unwrap();

        let ingestor = Principal::new(
            PrincipalId::new("doc-ingestor").unwrap(),
            tenant.clone(),
            PrincipalRole::TrustedIngestor,
            ["model_docs".to_string()],
            None,
        );
        let llm = Principal::new(
            PrincipalId::new("agent-runtime").unwrap(),
            tenant.clone(),
            PrincipalRole::ModelRuntime,
            ["model_docs".to_string()],
            None,
        );
        let reviewer_kp = SigningKeyPair::from_seed([56u8; 32]);
        let reviewer = Principal::new(
            PrincipalId::new("lead-reviewer").unwrap(),
            tenant.clone(),
            PrincipalRole::HumanReviewer,
            ["model_docs".to_string()],
            Some(reviewer_kp.public_key_hex()),
        );

        let ev1 = engine
            .ingest_evidence(
                &ingestor,
                "https://lab.internal/spec-v1.md",
                "text/markdown",
                b"Serving cluster max_batch_size is 32.".to_vec(),
                None,
            )
            .unwrap();

        // 1. ModelRuntime submits cited candidate -> held as Candidate, NOT retrievable yet!
        let now = chrono::Utc::now();
        let WriteSubmissionOutcome::Stored {
            decision,
            commit: cand_commit,
        } = engine
            .submit_write(
                &llm,
                CandidateWrite {
                    tenant_id: tenant.clone(),
                    memory_class: MemoryClass::SemanticFact,
                    subject_id: None,
                    subject: "serving_cluster".to_string(),
                    predicate: "max_batch_size".to_string(),
                    object: FactValue::Integer(32),
                    text_summary: "Serving cluster max_batch_size is 32".to_string(),
                    evidence_ids: vec![ev1.evidence_id.clone()],
                    valid_from: now,
                    valid_until: None,
                    supersedes: None,
                    initial_confidence: 0.90,
                    policy_tags: ["model_docs".to_string()].into_iter().collect(),
                    embedding: None,
                    signature_hex: None,
                },
            )
            .unwrap()
        else {
            panic!("expected stored candidate");
        };
        assert!(matches!(decision, WriteDecision::HoldAsCandidate { .. }));
        let cand_id = cand_commit.record().record_id.clone();

        let pre_review_hits = engine
            .retrieve(&RetrievalQuery::new(
                ingestor.clone(),
                "serving_cluster max_batch_size",
                3,
            ))
            .unwrap();
        assert!(pre_review_hits.items.is_empty());

        // 2. HumanReviewer promotes candidate -> now Verified and retrievable!
        engine.review_record(&reviewer, &cand_id, true).unwrap();
        let post_review_hits = engine
            .retrieve(&RetrievalQuery::new(
                ingestor.clone(),
                "serving_cluster max_batch_size",
                3,
            ))
            .unwrap();
        assert_eq!(post_review_hits.items.len(), 1);
        assert_eq!(post_review_hits.items[0].object, FactValue::Integer(32));

        // 3. Pin an Unsloth LoRA adapter lineage manifest to this canonical memory Merkle root
        let sth_at_train = engine.verify_audit_integrity().unwrap();
        let trained_at = chrono::Utc::now();
        let lineage = AdapterLineage {
            adapter_id: "lora-serving-v1".to_string(),
            base_model_id: "llama-3-8b".to_string(),
            base_model_hash: Sha256Digest::compute(b"base-weights"),
            base_model_license: "Apache-2.0".to_string(),
            dataset_manifest_hash: Sha256Digest::compute(b"sft-data"),
            training_config_hash: Sha256Digest::compute(b"lr=2e-4"),
            runtime_container_digest: "sha256:unsloth-2026.12".to_string(),
            training_memory_merkle_root: sth_at_train.root_hash,
            trained_at: trained_at - Duration::seconds(5),
        };

        // 4. Supersede `max_batch_size` from 32 -> 64 after training -> drift detector flags it!
        let ev2 = engine
            .ingest_evidence(
                &ingestor,
                "https://lab.internal/spec-v2.md",
                "text/markdown",
                b"Serving cluster max_batch_size upgraded to 64.".to_vec(),
                None,
            )
            .unwrap();
        engine
            .submit_write(
                &ingestor,
                CandidateWrite {
                    tenant_id: tenant.clone(),
                    memory_class: MemoryClass::SemanticFact,
                    subject_id: None,
                    subject: "serving_cluster".to_string(),
                    predicate: "max_batch_size".to_string(),
                    object: FactValue::Integer(64),
                    text_summary: "Serving cluster max_batch_size upgraded to 64".to_string(),
                    evidence_ids: vec![ev2.evidence_id],
                    valid_from: chrono::Utc::now(),
                    valid_until: None,
                    supersedes: Some(cand_id),
                    initial_confidence: 0.99,
                    policy_tags: ["model_docs".to_string()].into_iter().collect(),
                    embedding: None,
                    signature_hex: None,
                },
            )
            .unwrap();

        let drifted =
            detect_post_training_memory_drift(engine.canonical_store(), &tenant, &lineage).unwrap();
        assert_eq!(drifted.len(), 1);
        assert_eq!(drifted[0].object, FactValue::Integer(64));
    }
}
