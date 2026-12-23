# Basalt (`v0.1.0 — "Columnar"`)

**Evidence-Validated Rust Memory Integrity Plane for Long-Lived AI Assistants, Autonomous Agents, RAG Systems, and ML Training Pipelines.**

- **Current Version:** `0.1.0` — Codename **"Columnar"** ([CHANGELOG.md](CHANGELOG.md))
- **Safety Profile:** `#![forbid(unsafe_code)]` across all 11 workspace crates

> **Safety Boundary:** Every crate in the Basalt workspace enforces `#![forbid(unsafe_code)]` and `[workspace.lints.rust] unsafe_code = "forbid"`, with zero C/C++ FFI dependencies in its core control plane.

---

## Why Basalt?

Long-term memory in AI systems is frequently conflated with appending unlimited conversational logs into prompts or letting an LLM autonomously overwrite a vector database. Peer-reviewed security and NLP research proves that approach fails under:
- **Confabulation & Citation Hallucination:** Ji et al. (*ACM Computing Surveys*, 2023), Gao et al. (*ALCE, EMNLP*, 2023), NIST AI 600-1 (2024).
- **Memory & Corpus Poisoning:** Greshake et al. (*Indirect Prompt Injection*, 2023), Zou et al. (*PoisonedRAG, USENIX Security*, 2025), Chen et al. (*AgentPoison, NeurIPS*, 2024), Dong et al. (*MINJA Query-Only Memory Injection*, 2025).
- **Temporal Drift & Contradiction:** Rasmussen et al. (*Zep/Graphiti*, 2025), Snodgrass & ISO/IEC 9075-2:2011 (*SQL:2011 Bi-Temporal Modeling*).
- **Checkpoint Serialization Attacks:** Arbitrary Code Execution (ACE) via Python `pickle` (`.pt`/`.bin`) vs. Hugging Face `safetensors`.

**Basalt** does not claim that Rust makes stochastic language models omniscient. Instead, Basalt implements the **governed memory integrity plane** around models and training stacks—separating immutable raw evidence, bi-temporal canonical facts, physically tenant-isolated derived indexes, zero-trust write gates, deterministic three-valued citation verification, GDPR cryptographic erasure, and ML checkpoint authentication.

---

## Workspace Architecture (11 Crates)

| Crate | Purpose |
|---|---|
| `basalt-core` | Strongly-typed identifiers, boundary validation, SQL:2011 bi-temporal interval algebra, and **IETF RFC 8785 (JCS)** canonical JSON hashing |
| `basalt-crypto` | **RFC 8032 Ed25519** signatures, **NIST SP 800-88** per-subject ChaCha20-Poly1305 crypto-shredding keyring, and **IETF RFC 6962** Merkle Tree + Signed Audit Ledger |
| `basalt-evidence` | Content-addressed WORM evidence vault (`InMemory` + `fsync`-durable `FsEvidenceVault`) with per-read SHA-256 tamper verification |
| `basalt-store` | Bi-temporal canonical memory store (`WalCanonicalStore`) with `AS OF` time-travel queries, non-destructive supersession, `ConflictGroup` detection, and torn-WAL crash recovery |
| `basalt-index` | Physically per-tenant partitioned **Okapi BM25** + dense cosine vector index with atomic Blue/Green (`Building` -> `Ready` -> `Retired`) generations |
| `basalt-policy` | Zero-trust role write matrix (`ModelRuntime` blocked from `Verified`), row-level tag ACLs, rate limiting, and prompt/memory-injection quarantine |
| `basalt-retrieval` | Pre-filtered hybrid retrieval gateway with **Reciprocal Rank Fusion (`RRF, k = 60`)**, exponential confidence decay, conflict alerts, and data-only context framing |
| `basalt-verifier` | Three-valued epistemic claim & citation verifier (`Supported`, `Contradicted` [intrinsic], `Unsupported` [extrinsic]) with abstention enforcement |
| `basalt-checkpoint` | Ed25519-signed ML checkpoint & Unsloth/NeMo LoRA adapter lineage manifests + native `.safetensors` binary zero-hole/zero-overlap validator |
| `basalt-eval` | Reproducible empirical benchmark and fault-injection chaos suite (`Recall@k`, `MRR`, `nDCG@k`, tenant leakage, poisoning defense, bit-flip & crash recovery) |
| `basalt` | Unified ergonomic `BasaltEngine` library facade |

---

## Documentation & Research Proofs

- [Validated Technical Research Report](rust_long_term_memory_ai_research.md)
- [Evidence Validation & Citation Audit Report](docs/EVIDENCE_VALIDATION_REPORT.md)
- [Phase 0 Threat Model & Governance Matrix](docs/THREAT_MODEL.md)
- [Formal Architecture & Invariants Specification](docs/ARCHITECTURE.md)
- [Continuous Landscape Research (2025–2026) & v0.2.0 Roadmap](docs/CONTINUOUS_LANDSCAPE_RESEARCH_2026.md)
- [Release Changelog](CHANGELOG.md)

---

## Quickstart

### Run All Unit, Integration, & Chaos Tests
```powershell
cargo test --workspace
```

### Run Strict Clippy Static Analysis
```powershell
cargo clippy --workspace --all-targets -- -D warnings
```

### Run the Empirical Evaluation & Fault-Injection Suite
```powershell
cargo run -p basalt-eval
```

### Rust API Usage Example

```rust
use basalt::prelude::*;
use chrono::Utc;

fn main() -> Result<(), BasaltError> {
    let engine = BasaltEngine::new_in_memory(SigningKeyPair::generate());
    let tenant = TenantId::new("acme-ai")?;
    let ingestor = Principal::new(
        PrincipalId::new("kb-ingestor")?,
        tenant.clone(),
        PrincipalRole::TrustedIngestor,
        ["infra".to_string()],
        None,
    );

    // 1. Ingest immutable SHA-256 content-addressed source evidence
    let ev = engine.ingest_evidence(
        &ingestor,
        "https://docs.acme.internal/gateway.md",
        "text/markdown",
        b"Production mTLS gateway listens on port 8443 using TLSv1.3.".to_vec(),
        None,
    )?;

    // 2. Submit a canonical bi-temporal fact through the zero-trust policy gate
    engine.submit_write(
        &ingestor,
        CandidateWrite {
            tenant_id: tenant.clone(),
            memory_class: MemoryClass::SemanticFact,
            subject_id: None,
            subject: "mtls_gateway".to_string(),
            predicate: "port".to_string(),
            object: FactValue::Integer(8443),
            text_summary: "Production mTLS gateway listens on port 8443".to_string(),
            evidence_ids: vec![ev.evidence_id.clone()],
            valid_from: Utc::now(),
            valid_until: None,
            supersedes: None,
            initial_confidence: 0.99,
            policy_tags: ["infra".to_string()].into_iter().collect(),
            embedding: None,
            signature_hex: None,
        },
    )?;

    // 3. Authorized pre-filtered Hybrid BM25 + Vector RRF (k=60) retrieval
    let query = RetrievalQuery::new(ingestor.clone(), "What port is the mTLS gateway on?", 3);
    let context = engine.retrieve(&query)?;
    assert_eq!(context.items.len(), 1);

    // 4. Deterministic three-valued citation & contradiction verification
    let report = engine.verify_output(
        &ingestor,
        &[DraftClaim {
            claim_id: "claim-1".to_string(),
            subject: "mtls_gateway".to_string(),
            predicate: "port".to_string(),
            claimed_value: FactValue::Integer(8443),
            statement_text: "The mTLS gateway listens on port 8443.".to_string(),
            cited_evidence_ids: vec![ev.evidence_id],
        }],
        Utc::now(),
    )?;
    assert_eq!(report.recommendation, GatewayRecommendation::DeliverVerified);

    // 5. Verify full RFC 6962 Merkle audit chain and Ed25519 Signed Tree Head
    let sth = engine.verify_audit_integrity()?;
    assert!(sth.tree_size >= 4);
    Ok(())
}
```
