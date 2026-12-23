#![forbid(unsafe_code)]

//! `basalt-verifier` implements deterministic post-generation citation and claim verification
//! grounded in Ji et al. (ACM Computing Surveys 2023) and Gao et al. (ALCE, EMNLP 2023).
//!
//! Each atomic `DraftClaim` emitted by a model is adjudicated into a three-valued epistemic verdict:
//! - `ClaimVerdict::Supported` — backed by >= 1 valid, checksum-verified, tenant-owned cited
//!   evidence object whose span entails the subject & value without conflicting with canonical memory.
//! - `ClaimVerdict::Contradicted` (*Intrinsic Hallucination*) — contradicts an active `Verified`
//!   canonical fact, touches an unresolved `Disputed` conflict group, or is explicitly negated in
//!   the cited evidence text.
//! - `ClaimVerdict::Unsupported` (*Extrinsic Confabulation*) — uncited, cites non-existent /
//!   cross-tenant / tombstoned evidence IDs, or lacks textual grounding in the cited spans.

use basalt_core::{EvidenceId, FactValue, MemoryStatus, TenantId};
use basalt_evidence::EvidenceVault;
use basalt_index::tokenize;
use basalt_store::{CanonicalStore, StoreError};
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum VerifierError {
    #[error("store error during verification: {0}")]
    Store(#[from] StoreError),
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct VerifierConfig {
    /// Maximum fraction of `Unsupported` claims permitted before forcing abstention (`0.0` = strict).
    pub max_unsupported_claim_rate: f64,
    /// Minimum fraction of value tokens that must appear in a cited evidence span to count as entailed.
    pub min_value_token_coverage: f64,
}

impl Default for VerifierConfig {
    fn default() -> Self {
        Self {
            max_unsupported_claim_rate: 0.0,
            min_value_token_coverage: 1.0,
        }
    }
}

/// Atomic claim extracted or structured from a model's candidate response.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DraftClaim {
    pub claim_id: String,
    pub subject: String,
    pub predicate: String,
    pub claimed_value: FactValue,
    pub statement_text: String,
    pub cited_evidence_ids: Vec<EvidenceId>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "status", content = "reason", rename_all = "snake_case")]
pub enum ClaimVerdict {
    Supported,
    Contradicted(String),
    Unsupported(String),
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VerifiedClaimResult {
    pub claim_id: String,
    pub verdict: ClaimVerdict,
    pub valid_supporting_citations: Vec<EvidenceId>,
    pub invalid_or_irrelevant_citations: Vec<EvidenceId>,
    /// ALCE citation precision for this claim: `|supporting| / |cited|`.
    pub citation_precision: f64,
    /// ALCE citation recall for this claim: `1.0` if supported by >= 1 cited source, else `0.0`.
    pub citation_recall: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GatewayRecommendation {
    /// All claims verified within policy thresholds; response may be delivered with citations.
    DeliverVerified,
    /// One or more claims contradicted canonical memory or hit an active `Disputed` conflict group.
    AbstainConflictOrContradiction,
    /// Unsupported / uncited claims exceeded `max_unsupported_claim_rate`.
    AbstainInsufficientEvidence,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VerificationReport {
    pub claim_results: Vec<VerifiedClaimResult>,
    pub supported_count: usize,
    pub contradicted_count: usize,
    pub unsupported_count: usize,
    pub mean_citation_precision: f64,
    pub mean_citation_recall: f64,
    pub unsupported_claim_rate: f64,
    pub recommendation: GatewayRecommendation,
}

pub struct ClaimVerifier<'a> {
    store: &'a dyn CanonicalStore,
    vault: &'a dyn EvidenceVault,
    config: VerifierConfig,
}

impl<'a> ClaimVerifier<'a> {
    pub fn new(
        store: &'a dyn CanonicalStore,
        vault: &'a dyn EvidenceVault,
        config: VerifierConfig,
    ) -> Self {
        Self {
            store,
            vault,
            config,
        }
    }

    pub fn verify_claims(
        &self,
        tenant_id: &TenantId,
        claims: &[DraftClaim],
        valid_at: DateTime<Utc>,
    ) -> Result<VerificationReport, VerifierError> {
        if claims.is_empty() {
            return Ok(VerificationReport {
                claim_results: Vec::new(),
                supported_count: 0,
                contradicted_count: 0,
                unsupported_count: 0,
                mean_citation_precision: 1.0,
                mean_citation_recall: 1.0,
                unsupported_claim_rate: 0.0,
                recommendation: GatewayRecommendation::AbstainInsufficientEvidence,
            });
        }

        let mut claim_results = Vec::with_capacity(claims.len());
        let mut supported_count = 0usize;
        let mut contradicted_count = 0usize;
        let mut unsupported_count = 0usize;
        let mut sum_precision = 0.0_f64;
        let mut sum_recall = 0.0_f64;

        for claim in claims {
            let res = self.verify_single_claim(tenant_id, claim, valid_at)?;
            match &res.verdict {
                ClaimVerdict::Supported => supported_count += 1,
                ClaimVerdict::Contradicted(_) => contradicted_count += 1,
                ClaimVerdict::Unsupported(_) => unsupported_count += 1,
            }
            sum_precision += res.citation_precision;
            sum_recall += res.citation_recall;
            claim_results.push(res);
        }

        let total = claims.len() as f64;
        let mean_citation_precision = sum_precision / total;
        let mean_citation_recall = sum_recall / total;
        let unsupported_claim_rate = (unsupported_count as f64) / total;

        let recommendation = if contradicted_count > 0 {
            GatewayRecommendation::AbstainConflictOrContradiction
        } else if unsupported_claim_rate > self.config.max_unsupported_claim_rate {
            GatewayRecommendation::AbstainInsufficientEvidence
        } else {
            GatewayRecommendation::DeliverVerified
        };

        Ok(VerificationReport {
            claim_results,
            supported_count,
            contradicted_count,
            unsupported_count,
            mean_citation_precision,
            mean_citation_recall,
            unsupported_claim_rate,
            recommendation,
        })
    }

    fn verify_single_claim(
        &self,
        tenant_id: &TenantId,
        claim: &DraftClaim,
        valid_at: DateTime<Utc>,
    ) -> Result<VerifiedClaimResult, VerifierError> {
        // 1. Check canonical store for entity-predicate contradictions or active disputes
        let canonical_matches = self.store.query_entity(
            tenant_id,
            &claim.subject,
            Some(&claim.predicate),
            valid_at,
        )?;

        if canonical_matches
            .iter()
            .any(|r| r.status == MemoryStatus::Disputed)
        {
            return Ok(VerifiedClaimResult {
                claim_id: claim.claim_id.clone(),
                verdict: ClaimVerdict::Contradicted(format!(
                    "canonical memory for ({}, {}) is currently Disputed across conflicting sources",
                    claim.subject, claim.predicate
                )),
                valid_supporting_citations: Vec::new(),
                invalid_or_irrelevant_citations: claim.cited_evidence_ids.clone(),
                citation_precision: 0.0,
                citation_recall: 0.0,
            });
        }

        for canon in &canonical_matches {
            if canon.status == MemoryStatus::Verified && canon.object != claim.claimed_value {
                return Ok(VerifiedClaimResult {
                    claim_id: claim.claim_id.clone(),
                    verdict: ClaimVerdict::Contradicted(format!(
                        "claimed value `{}` contradicts verified canonical value `{}` (record `{}`)",
                        claim.claimed_value.to_lexical_string(),
                        canon.object.to_lexical_string(),
                        canon.record_id
                    )),
                    valid_supporting_citations: Vec::new(),
                    invalid_or_irrelevant_citations: claim.cited_evidence_ids.clone(),
                    citation_precision: 0.0,
                    citation_recall: 0.0,
                });
            }
        }

        // 2. Require at least one citation
        if claim.cited_evidence_ids.is_empty() {
            return Ok(VerifiedClaimResult {
                claim_id: claim.claim_id.clone(),
                verdict: ClaimVerdict::Unsupported("missing evidence citation".to_string()),
                valid_supporting_citations: Vec::new(),
                invalid_or_irrelevant_citations: Vec::new(),
                citation_precision: 0.0,
                citation_recall: 0.0,
            });
        }

        // 3. Verify each cited EvidenceId in the WORM vault (tenant ownership, tombstone, SHA-256, span support)
        let subject_tokens = tokenize(&claim.subject);
        let value_tokens = tokenize(&claim.claimed_value.to_lexical_string());

        let mut supporting = Vec::new();
        let mut non_supporting = Vec::new();
        let mut negated_in_evidence = false;

        for ev_id in &claim.cited_evidence_ids {
            let Ok(retrieved) = self.vault.get_verified(tenant_id, ev_id) else {
                non_supporting.push(ev_id.clone());
                continue;
            };
            let Some(ev_text) = retrieved.as_utf8_str() else {
                non_supporting.push(ev_id.clone());
                continue;
            };

            // Also check if an active Verified canonical record matching `(subject, predicate, claimed_value)`
            // explicitly links this `ev_id`.
            let linked_by_canonical = canonical_matches.iter().any(|r| {
                r.status == MemoryStatus::Verified
                    && r.object == claim.claimed_value
                    && r.evidence.iter().any(|e| &e.evidence_id == ev_id)
            });

            let ev_tokens = tokenize(ev_text);
            let subject_present = subject_tokens.is_empty()
                || subject_tokens.iter().any(|st| ev_tokens.contains(st));
            let matched_val_tokens = value_tokens
                .iter()
                .filter(|vt| ev_tokens.contains(vt))
                .count();
            let coverage = if value_tokens.is_empty() {
                0.0
            } else {
                (matched_val_tokens as f64) / (value_tokens.len() as f64)
            };

            // Check explicit negation immediately preceding the value string in evidence text
            let val_lower = claim.claimed_value.to_lexical_string().to_lowercase();
            let ev_lower = ev_text.to_lowercase();
            if !val_lower.is_empty() {
                for neg_prefix in [
                    format!("not {val_lower}"),
                    format!("never {val_lower}"),
                    format!("no longer {val_lower}"),
                    format!("deprecated {val_lower}"),
                ] {
                    if ev_lower.contains(&neg_prefix)
                        && !claim.statement_text.to_lowercase().contains("not ")
                    {
                        negated_in_evidence = true;
                    }
                }
            }

            if !negated_in_evidence
                && (linked_by_canonical
                    || (subject_present && coverage >= self.config.min_value_token_coverage))
            {
                supporting.push(ev_id.clone());
            } else {
                non_supporting.push(ev_id.clone());
            }
        }

        if negated_in_evidence {
            return Ok(VerifiedClaimResult {
                claim_id: claim.claim_id.clone(),
                verdict: ClaimVerdict::Contradicted(
                    "cited evidence explicitly negates the claimed value".to_string(),
                ),
                valid_supporting_citations: Vec::new(),
                invalid_or_irrelevant_citations: claim.cited_evidence_ids.clone(),
                citation_precision: 0.0,
                citation_recall: 0.0,
            });
        }

        if supporting.is_empty() {
            return Ok(VerifiedClaimResult {
                claim_id: claim.claim_id.clone(),
                verdict: ClaimVerdict::Unsupported(
                    "none of the cited evidence spans entail the claimed subject and value"
                        .to_string(),
                ),
                valid_supporting_citations: Vec::new(),
                invalid_or_irrelevant_citations: non_supporting,
                citation_precision: 0.0,
                citation_recall: 0.0,
            });
        }

        let precision = (supporting.len() as f64) / (claim.cited_evidence_ids.len() as f64);
        Ok(VerifiedClaimResult {
            claim_id: claim.claim_id.clone(),
            verdict: ClaimVerdict::Supported,
            valid_supporting_citations: supporting,
            invalid_or_irrelevant_citations: non_supporting,
            citation_precision: precision,
            citation_recall: 1.0,
        })
    }
}
