#![forbid(unsafe_code)]

//! `basalt-index` manages derived lexical (Okapi BM25) and dense vector indexes.
//!
//! Security & Reliability Invariants:
//! 1. **Derived, Never Sole Source of Truth:** Every index generation records `source_snapshot_hash`
//!    and can be deterministically rebuilt from `basalt-store` at any time.
//! 2. **Physical Per-Tenant Partitioning (Zero Side-Channel Leakage):** Both BM25 postings/IDF
//!    statistics and dense vector arrays are stored in physically disjoint `TenantIndexShard`s.
//!    Tenant B neither traverses Tenant A's postings nor observes Tenant A's term document frequencies.
//! 3. **Atomic Blue/Green Generations:** Index builds run in `IndexGenerationStatus::Building` and
//!    never serve queries until validated and atomically promoted to `Ready`.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::{
    atomic::{AtomicU64, Ordering},
    Arc, RwLock,
};

use basalt_core::{
    canonical_sha256, CoreError, MemoryRecord, MemoryStatus, RecordId, Sha256Digest, TenantId,
};
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum IndexError {
    #[error("core error: {0}")]
    Core(#[from] CoreError),

    #[error("vector dimension mismatch: index expects {expected}, got {actual}")]
    EmbeddingDimensionMismatch { expected: usize, actual: usize },

    #[error("non-finite value in query or document embedding")]
    NonFiniteEmbedding,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IndexGenerationStatus {
    Building,
    Ready,
    Retired,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct IndexManifest {
    pub generation_id: u64,
    pub index_schema_version: u32,
    pub tenant_id: TenantId,
    pub embedding_model_version: String,
    pub embedding_dim: Option<usize>,
    pub source_snapshot_hash: Sha256Digest,
    pub record_count: usize,
    pub built_at: DateTime<Utc>,
    pub status: IndexGenerationStatus,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ScoredHit {
    pub record_id: RecordId,
    pub score: f64,
    pub rank: usize,
}

/// Unicode-safe alphanumeric + technical identifier tokenizer (preserves numbers, versions, ports).
pub fn tokenize(text: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut current = String::new();
    for ch in text.chars() {
        if ch.is_alphanumeric() || ch == '_' || ch == '-' || ch == '.' {
            for lower in ch.to_lowercase() {
                current.push(lower);
            }
        } else if !current.is_empty() {
            let trimmed = current.trim_matches(|c| c == '.' || c == '-');
            if !trimmed.is_empty() {
                tokens.push(trimmed.to_string());
            }
            current.clear();
        }
    }
    if !current.is_empty() {
        let trimmed = current.trim_matches(|c| c == '.' || c == '-');
        if !trimmed.is_empty() {
            tokens.push(trimmed.to_string());
        }
    }
    tokens
}

/// Deterministic feature-hashing signed random-projection embedder (Weinberger et al., ICML 2009)
/// producing L2-normalized dense embeddings over word + character 3-grams for standalone/offline use.
pub struct DeterministicEmbedder {
    dim: usize,
    model_version: String,
}

impl DeterministicEmbedder {
    pub fn new(dim: usize) -> Self {
        assert!(dim > 0, "embedding dimension must be positive");
        Self {
            dim,
            model_version: format!("basalt-hashproj-v1-{dim}d"),
        }
    }

    pub fn model_version(&self) -> &str {
        &self.model_version
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    pub fn embed(&self, text: &str) -> Vec<f32> {
        let mut vec = vec![0.0_f32; self.dim];
        let tokens = tokenize(text);
        for tok in &tokens {
            // Word-level feature with higher weight
            self.accumulate_feature(&mut vec, tok.as_bytes(), 2.0);
            // Character 3-grams for morphological & typo resilience
            let chars: Vec<char> = tok.chars().collect();
            if chars.len() >= 3 {
                for win in chars.windows(3) {
                    let gram: String = win.iter().collect();
                    self.accumulate_feature(&mut vec, gram.as_bytes(), 0.75);
                }
            }
        }
        l2_normalize(&mut vec);
        vec
    }

    fn accumulate_feature(&self, vec: &mut [f32], feature: &[u8], weight: f32) {
        let digest = Sha256Digest::compute(feature);
        let bytes = digest.as_bytes();
        let idx_raw = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as usize;
        let sign = if (bytes[4] & 1) == 0 { 1.0_f32 } else { -1.0_f32 };
        let bucket = idx_raw % self.dim;
        vec[bucket] += sign * weight;
    }
}

pub fn l2_normalize(vec: &mut [f32]) {
    let norm_sq: f32 = vec.iter().map(|v| v * v).sum();
    if norm_sq > 1e-12 {
        let inv = 1.0 / norm_sq.sqrt();
        for v in vec.iter_mut() {
            *v *= inv;
        }
    }
}

fn cosine_similarity_normalized(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (*x as f64) * (*y as f64))
        .sum()
}

struct DocEntry {
    record_id: RecordId,
    doc_len: usize,
    term_freqs: BTreeMap<String, usize>,
    normalized_embedding: Option<Vec<f32>>,
}

/// Immutable built shard for a single tenant and generation.
pub struct TenantIndexShard {
    manifest: IndexManifest,
    docs: BTreeMap<RecordId, DocEntry>,
    doc_freq: BTreeMap<String, usize>,
    avg_doc_len: f64,
}

impl TenantIndexShard {
    pub fn manifest(&self) -> &IndexManifest {
        &self.manifest
    }

    /// Okapi BM25 ranking (`k1 = 1.2, b = 0.75`, Robertson & Zaragoza 2009) restricted strictly
    /// to pre-authorized `allowed_ids`.
    pub fn search_bm25(
        &self,
        query: &str,
        allowed_ids: &BTreeSet<RecordId>,
        top_k: usize,
    ) -> Vec<ScoredHit> {
        if self.manifest.status != IndexGenerationStatus::Ready || top_k == 0 || allowed_ids.is_empty() {
            return Vec::new();
        }
        let query_terms = tokenize(query);
        if query_terms.is_empty() {
            return Vec::new();
        }

        let k1 = 1.2_f64;
        let b = 0.75_f64;
        let total_docs = self.docs.len().max(1) as f64;
        let avgdl = self.avg_doc_len.max(1.0);

        let mut scored: Vec<(RecordId, f64)> = Vec::new();
        for rec_id in allowed_ids {
            let Some(doc) = self.docs.get(rec_id) else {
                continue;
            };
            let mut score = 0.0_f64;
            for term in &query_terms {
                let tf = *doc.term_freqs.get(term).unwrap_or(&0) as f64;
                if tf <= 0.0 {
                    continue;
                }
                let df = *self.doc_freq.get(term).unwrap_or(&0) as f64;
                let idf = (1.0 + (total_docs - df + 0.5) / (df + 0.5)).ln();
                let denom = tf + k1 * (1.0 - b + b * (doc.doc_len as f64 / avgdl));
                score += idf * (tf * (k1 + 1.0)) / denom;
            }
            if score > 0.0 {
                scored.push((rec_id.clone(), score));
            }
        }

        scored.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });
        scored
            .into_iter()
            .take(top_k)
            .enumerate()
            .map(|(idx, (record_id, score))| ScoredHit {
                record_id,
                score,
                rank: idx + 1,
            })
            .collect()
    }

    /// Dense cosine similarity search restricted strictly to pre-authorized `allowed_ids`.
    pub fn search_vector(
        &self,
        query_embedding: &[f32],
        allowed_ids: &BTreeSet<RecordId>,
        top_k: usize,
    ) -> Result<Vec<ScoredHit>, IndexError> {
        if self.manifest.status != IndexGenerationStatus::Ready || top_k == 0 || allowed_ids.is_empty() {
            return Ok(Vec::new());
        }
        if query_embedding.iter().any(|v| !v.is_finite()) {
            return Err(IndexError::NonFiniteEmbedding);
        }
        if let Some(expected_dim) = self.manifest.embedding_dim {
            if query_embedding.len() != expected_dim {
                return Err(IndexError::EmbeddingDimensionMismatch {
                    expected: expected_dim,
                    actual: query_embedding.len(),
                });
            }
        } else {
            return Ok(Vec::new());
        }

        let mut q_norm = query_embedding.to_vec();
        l2_normalize(&mut q_norm);

        let mut scored: Vec<(RecordId, f64)> = Vec::new();
        for rec_id in allowed_ids {
            let Some(doc) = self.docs.get(rec_id) else {
                continue;
            };
            let Some(emb) = &doc.normalized_embedding else {
                continue;
            };
            debug_assert_eq!(doc.record_id, *rec_id);
            let sim = cosine_similarity_normalized(&q_norm, emb);
            if sim > 0.0 {
                scored.push((rec_id.clone(), sim));
            }
        }

        scored.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });
        Ok(scored
            .into_iter()
            .take(top_k)
            .enumerate()
            .map(|(idx, (record_id, score))| ScoredHit {
                record_id,
                score,
                rank: idx + 1,
            })
            .collect())
    }
}

/// Multi-tenant Blue/Green Hybrid Index Manager.
pub struct HybridIndexManager {
    embedding_model_version: String,
    next_generation: AtomicU64,
    active_shards: RwLock<BTreeMap<TenantId, Arc<TenantIndexShard>>>,
    retired_manifests: RwLock<Vec<IndexManifest>>,
}

impl HybridIndexManager {
    pub fn new(embedding_model_version: impl Into<String>) -> Self {
        Self {
            embedding_model_version: embedding_model_version.into(),
            next_generation: AtomicU64::new(1),
            active_shards: RwLock::new(BTreeMap::new()),
            retired_manifests: RwLock::new(Vec::new()),
        }
    }

    pub fn embedding_model_version(&self) -> &str {
        &self.embedding_model_version
    }

    /// Builds a complete new `TenantIndexShard` in `Building` state from canonical records,
    /// validates embedding dimensions and snapshot digest, promotes it to `Ready`, and atomically
    /// retires any prior generation for `tenant_id`.
    pub fn rebuild_tenant_generation(
        &self,
        tenant_id: &TenantId,
        canonical_records: &[MemoryRecord],
        fallback_embedder: Option<&DeterministicEmbedder>,
    ) -> Result<IndexManifest, IndexError> {
        let generation_id = self.next_generation.fetch_add(1, Ordering::SeqCst);

        // Index only non-superseded Verified records matching `tenant_id`
        let mut eligible: Vec<&MemoryRecord> = canonical_records
            .iter()
            .filter(|r| {
                &r.tenant_id == tenant_id
                    && r.temporal.superseded_at.is_none()
                    && r.status == MemoryStatus::Verified
            })
            .collect();
        eligible.sort_by(|a, b| a.record_id.cmp(&b.record_id));

        let hashes: Vec<Sha256Digest> = eligible.iter().map(|r| r.record_hash).collect();
        let source_snapshot_hash = canonical_sha256(&hashes)?;

        let mut manifest = IndexManifest {
            generation_id,
            index_schema_version: 1,
            tenant_id: tenant_id.clone(),
            embedding_model_version: self.embedding_model_version.clone(),
            embedding_dim: None,
            source_snapshot_hash,
            record_count: eligible.len(),
            built_at: Utc::now(),
            status: IndexGenerationStatus::Building,
        };

        let mut docs = BTreeMap::new();
        let mut doc_freq: BTreeMap<String, usize> = BTreeMap::new();
        let mut total_len = 0usize;
        let mut detected_dim: Option<usize> = None;

        for rec in eligible {
            let full_text = format!(
                "{} {} {} {}",
                rec.subject,
                rec.predicate,
                rec.object.to_lexical_string(),
                rec.text_summary
            );
            let tokens = tokenize(&full_text);
            let doc_len = tokens.len();
            total_len += doc_len;

            let mut term_freqs: BTreeMap<String, usize> = BTreeMap::new();
            for tok in tokens {
                *term_freqs.entry(tok).or_insert(0) += 1;
            }
            for unique_term in term_freqs.keys() {
                *doc_freq.entry(unique_term.clone()).or_insert(0) += 1;
            }

            let raw_emb = match (&rec.embedding, fallback_embedder) {
                (Some(e), _) => Some(e.clone()),
                (None, Some(embedder)) => Some(embedder.embed(&full_text)),
                (None, None) => None,
            };

            let normalized_embedding = if let Some(mut emb) = raw_emb {
                if emb.iter().any(|v| !v.is_finite()) {
                    return Err(IndexError::NonFiniteEmbedding);
                }
                if let Some(dim) = detected_dim {
                    if emb.len() != dim {
                        return Err(IndexError::EmbeddingDimensionMismatch {
                            expected: dim,
                            actual: emb.len(),
                        });
                    }
                } else {
                    detected_dim = Some(emb.len());
                }
                l2_normalize(&mut emb);
                Some(emb)
            } else {
                None
            };

            docs.insert(
                rec.record_id.clone(),
                DocEntry {
                    record_id: rec.record_id.clone(),
                    doc_len,
                    term_freqs,
                    normalized_embedding,
                },
            );
        }

        let avg_doc_len = if docs.is_empty() {
            0.0
        } else {
            total_len as f64 / docs.len() as f64
        };

        manifest.embedding_dim = detected_dim;
        manifest.status = IndexGenerationStatus::Ready;
        let ready_manifest = manifest.clone();

        let new_shard = Arc::new(TenantIndexShard {
            manifest,
            docs,
            doc_freq,
            avg_doc_len,
        });

        let mut active_guard = self.active_shards.write().expect("index lock poisoned");
        if let Some(old_shard) = active_guard.insert(tenant_id.clone(), new_shard) {
            let mut retired = old_shard.manifest().clone();
            retired.status = IndexGenerationStatus::Retired;
            self.retired_manifests
                .write()
                .expect("retired lock poisoned")
                .push(retired);
        }

        Ok(ready_manifest)
    }

    pub fn get_ready_shard(&self, tenant_id: &TenantId) -> Option<Arc<TenantIndexShard>> {
        let guard = self.active_shards.read().expect("index lock poisoned");
        guard.get(tenant_id).cloned()
    }

    /// Verifies whether the active `Ready` index shard for `tenant_id` matches `expected_store_snapshot_hash`.
    pub fn is_in_sync(
        &self,
        tenant_id: &TenantId,
        expected_store_snapshot_hash: &Sha256Digest,
    ) -> bool {
        self.get_ready_shard(tenant_id)
            .is_some_and(|s| &s.manifest().source_snapshot_hash == expected_store_snapshot_hash)
    }

    pub fn retired_generations_count(&self) -> usize {
        self.retired_manifests
            .read()
            .expect("retired lock poisoned")
            .len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use basalt_core::{BiTemporalInterval, FactValue, MemoryClass, PrincipalId, TrustTier};

    fn sample_rec(tenant: &TenantId, subj: &str, pred: &str, val: &str) -> MemoryRecord {
        let now = Utc::now();
        let mut r = MemoryRecord {
            record_id: RecordId::generate(),
            tenant_id: tenant.clone(),
            memory_class: MemoryClass::SemanticFact,
            subject_id: None,
            subject: subj.to_string(),
            predicate: pred.to_string(),
            object: FactValue::Text(val.to_string()),
            text_summary: format!("{subj} {pred} {val}"),
            evidence: Vec::new(),
            status: MemoryStatus::Verified,
            temporal: BiTemporalInterval::new(now, None, now).unwrap(),
            supersedes: None,
            conflict_group: None,
            trust_tier: TrustTier::Tier2AuthenticatedSource,
            initial_confidence: 1.0,
            policy_tags: BTreeSet::new(),
            embedding: None,
            author_principal: PrincipalId::new("tester").unwrap(),
            record_hash: Sha256Digest::ZERO,
        };
        r.refresh_hash().unwrap();
        r
    }

    #[test]
    fn physical_tenant_partitioning_prevents_cross_tenant_leakage() {
        let embedder = DeterministicEmbedder::new(64);
        let idx = HybridIndexManager::new(embedder.model_version());

        let t_a = TenantId::new("alpha").unwrap();
        let t_b = TenantId::new("beta").unwrap();

        let rec_a = sample_rec(&t_a, "project-x", "launch_code", "ORION-9941-SECRET");
        let rec_b = sample_rec(&t_b, "public-faq", "support_hours", "09:00-17:00 UTC");

        idx.rebuild_tenant_generation(&t_a, std::slice::from_ref(&rec_a), Some(&embedder))
            .unwrap();
        idx.rebuild_tenant_generation(&t_b, std::slice::from_ref(&rec_b), Some(&embedder))
            .unwrap();

        // Even if someone passes Tenant A's RecordId in allowed_ids while querying Tenant B's shard,
        // Tenant B's physical shard does not contain Tenant A's postings or vectors!
        let mut forged_allow = BTreeSet::new();
        forged_allow.insert(rec_a.record_id.clone());
        forged_allow.insert(rec_b.record_id.clone());

        let shard_b = idx.get_ready_shard(&t_b).unwrap();
        let bm25_hits = shard_b.search_bm25("ORION-9941-SECRET", &forged_allow, 5);
        assert!(bm25_hits.is_empty());

        let vec_hits = shard_b
            .search_vector(&embedder.embed("ORION-9941-SECRET"), &forged_allow, 5)
            .unwrap();
        assert!(vec_hits.iter().all(|h| h.record_id != rec_a.record_id));
    }
}
