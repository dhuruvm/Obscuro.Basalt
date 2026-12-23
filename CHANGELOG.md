# Changelog

All notable changes to **Basalt** are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [0.1.0] - "Columnar" - 2026-12-23

*Codename **Columnar** — named after columnar basalt formations whose interlocking geometric fractures give volcanic stone long-term structural stability under thermal and mechanical stress.*

### Added
- **`basalt-core` (`0.1.0`):** Strongly-typed identifiers (`TenantId`, `EvidenceId`, `RecordId`, `SubjectId`, `PrincipalId`), strict ASCII/Unicode boundary validation, **IETF RFC 8785 (JCS)** canonical JSON serializer, SHA-256 digest primitives, and **SQL:2011 / Snodgrass** `BiTemporalInterval` (`Valid Time` + `Transaction Time`).
- **`basalt-crypto` (`0.1.0`):** **RFC 8032 Ed25519** signing and verification, per-subject **ChaCha20-Poly1305** `SubjectKeyRing` implementing **NIST SP 800-88** cryptographic erasure (`crypto-shredding`), and **IETF RFC 6962** domain-separated Merkle Hash Trees with inclusion proofs, consistency proofs, and `fsync`-durable Signed Tree Heads (`AuditLedger`).
- **`basalt-evidence` (`0.1.0`):** Content-addressed WORM evidence vault (`InMemoryEvidenceVault` and atomic `FsEvidenceVault`) with MIME/UTF-8 boundary checks, tenant-scoped deduplication, subject encryption, and mandatory SHA-256 verification on every read.
- **`basalt-store` (`0.1.0`):** Bi-temporal canonical memory store (`WalCanonicalStore`) with `AS OF (valid_at, transaction_at)` time-travel queries, explicit supersession, non-destructive `ConflictGroup` (`Disputed`) detection, atomic snapshots, and crash-torn WAL tail recovery.
- **`basalt-index` (`0.1.0`):** Physically per-tenant partitioned **Okapi BM25** + dense cosine vector index with atomic Blue/Green (`Building` -> `Ready` -> `Retired`) generations and zero cross-tenant IDF side-channel leakage.
- **`basalt-policy` (`0.1.0`):** Zero-trust role write adjudication blocking `PrincipalRole::ModelRuntime` from directly entering `Verified` memory (MINJA defense), indirect prompt-injection quarantine scanner, tag clearance enforcement, and sliding-window write rate limiting.
- **`basalt-retrieval` (`0.1.0`):** Authorized pre-filtered hybrid retrieval gateway fusing BM25 and vector ranks via **Reciprocal Rank Fusion (`RRF, k = 60`)** modulated by query-time exponential confidence decay, conflict alerts, byte/token budgets, and data-only prompt envelopes.
- **`basalt-verifier` (`0.1.0`):** Deterministic three-valued epistemic claim & citation verifier (`Supported`, `Contradicted` [intrinsic hallucination], `Unsupported` [extrinsic confabulation]) with ALCE citation precision/recall and abstention gates.
- **`basalt-checkpoint` (`0.1.0`):** Ed25519-signed `CheckpointManifest`, Unsloth/NeMo LoRA `AdapterLineage` with post-training canonical memory drift detection, default Python `pickle` ACE rejection, and native Safe Rust `.safetensors` binary header/offset/hole/overlap validation.
- **`basalt` (`0.1.0`):** Unified `BasaltEngine` facade and `basalt::prelude` (`VERSION = "0.1.0"`, `RELEASE_CODENAME = "Columnar"`).
- **`basalt-eval` (`0.1.0`):** Reproducible empirical benchmark and fault-injection chaos runner (`Recall@1 = 1.0000`, `MRR = 1.0000`, `Cross-Tenant Leakage = 0`, `Poisoning Block Rate = 100.0%`, `Abstention Accuracy = 100.0%`).
- **Research & Security Documentation:** Validated research specification (`22` primary sources), Phase 0 Threat Model (`THREAT_MODEL.md`), Architecture Invariants (`ARCHITECTURE.md`), and Primary-Source Citation Audit (`EVIDENCE_VALIDATION_REPORT.md`).
