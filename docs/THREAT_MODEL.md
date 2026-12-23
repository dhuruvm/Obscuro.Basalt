# Basalt — Phase 0 Threat Model & Governance Specification

**Document Status:** Phase 0 Prerequisite Deliverable (Completed prior to crate implementation)  
**Framework Alignment:** NIST AI 600-1 (`DOI: 10.6028/NIST.AI.600-1`), STRIDE, PoisonedRAG `[12]`, AgentPoison `[13]`, MINJA `[14]`

---

## 1. System Scope & Trust Boundaries

**Basalt** is a Rust memory integrity plane sitting between untrusted external inputs / stochastic ML model runtimes and durable canonical knowledge / checkpoint artifacts.

```mermaid
flowchart TD
    subgraph Untrusted["Untrusted & Semi-Trusted Zone"]
        ExtDoc["External Documents / Web / RAG Feeds"]
        UserPrompt["End-User Queries (MINJA Vector)"]
        LLM["Model Runtime (PyTorch / Unsloth / NeMo / TF)"]
    end

    subgraph BasaltBoundary["Basalt Memory Integrity Boundary (#![forbid(unsafe_code)])"]
        Gate["basalt-policy: Auth, Tenant ACL, Injection & Write-Back Gate"]
        Vault["basalt-evidence: Content-Addressed WORM + ChaCha20-Poly1305 Vault"]
        Store["basalt-store: Bi-Temporal ACID WAL Canonical Store"]
        Idx["basalt-index: Per-Tenant Partitioned BM25 + Vector Blue/Green Index"]
        Ret["basalt-retrieval: Pre-Filtered RRF (k=60) + Decay + Token Budgeter"]
        Ver["basalt-verifier: 3-Valued Citation & Contradiction Verifier"]
        Audit["basalt-crypto: RFC 8785 JCS + RFC 6962 Merkle + Ed25519 Audit Log"]
        Ckpt["basalt-checkpoint: Signed Manifest + Native Safetensors Verifier"]
    end

    ExtDoc --> Gate
    UserPrompt --> Gate
    LLM -->|"Candidate Write-Back (Never Trusted)"| Gate
    Gate --> Vault
    Gate --> Store
    Store --> Idx
    Idx --> Ret
    Vault --> Ret
    Ret -->|"Authorized Snippets + Evidence IDs"| LLM
    LLM -->|"Draft Response + Inline Citations"| Ver
    Vault --> Ver
    Store --> Ver
    Gate --> Audit
    Store --> Audit
    Ckpt --> Audit
```

### Trust Principles
1. **Model Outputs Are Untrusted Data:** Every string emitted by an LLM is treated as untrusted candidate text subject to confabulation `[4][5]` and indirect prompt injection `[11][14]`.
2. **Derived Indexes Are Never Source of Truth:** Lexical (BM25) and vector indexes are disposable projections rebuildable deterministically from `basalt-store` and `basalt-evidence`.
3. **Cryptographic Non-Repudiation:** High-trust writes, audit tree heads, and ML checkpoint manifests require Ed25519 cryptographic signatures (`RFC 8032`) over RFC 8785 canonical JSON bytes.

---

## 2. Tenant, Identity, and Write Authorization Matrix

### 2.1 Principals & Source Trust Tiers

| Principal Role | Default Trust Tier | Allowed Canonical Target States | Cryptographic Requirement |
|---|---|---|---|
| `SystemAdmin` | `Tier4SystemAttested` | `Verified`, `Superseded`, `Expired`, Policy updates | Mandatory Ed25519 signature |
| `HumanReviewer` | `Tier3HumanVerified` | Promote `Candidate`/`Disputed` -> `Verified` or `Rejected` | Mandatory Ed25519 signature |
| `TrustedIngestor` | `Tier2AuthenticatedSource` | `Verified` (standard tags), `Candidate` (high-impact tags) | Authenticated principal + SHA-256 evidence |
| `ExternalConnector` | `Tier1UnverifiedExternal` | `Candidate` only (or `Quarantined` if injection score > 0) | SHA-256 evidence + rate limit |
| `ModelRuntime` | `Tier0ModelGenerated` | **`Candidate` ONLY** (direct `Verified` write **PROHIBITED**) | Must attach supporting `EvidenceRef` IDs |

### 2.2 Memory Classes, Retention, and Confidence Half-Lives

| Memory Class | Purpose | Default TTL | Confidence Half-Life ($t_{1/2}$) | Erasure Mechanism |
|---|---|---|---|---|
| `WorkingSession` | Short-lived session context | 24 hours | 12 hours | Automatic expiration + purge |
| `EpisodicInteraction` | User/agent task history | 90 days | 30 days | Crypto-shredding via `SubjectId` key |
| `SemanticFact` | Canonical domain/entity facts | Explicit `valid_until` or indefinite | 180 days | Bi-temporal supersession or crypto-shred |
| `DocumentChunk` | Non-parametric RAG passages | Tied to source document lifecycle | 365 days | Vault tombstoning + index rebuild |
| `SafetyPolicy` | Consent, redaction, operational rules | Indefinite (versioned) | No decay ($\infty$) | SystemAdmin signed supersession only |

---

## 3. STRIDE & GenAI Adversary Threat Matrix

| Threat ID | Category | Attack Scenario | Concrete Basalt Mitigation | Verification Test |
|---|---|---|---|---|
| `T-01` | **Memory Poisoning (MINJA / AgentPoison)** | Adversary coaxes LLM via queries to save malicious rule into persistent memory `[13][14]`. | `ModelRuntime` role hard-blocked from writing `Verified` records; prompt-injection scanner quarantines instruction-like payloads (`IGNORE PREVIOUS`, role-override markers, tool-call spoofing). | `basalt-policy` & `basalt-eval` poisoning suite |
| `T-02` | **Cross-Tenant Data Leakage** | Tenant B retrieves Tenant A's vector neighbors due to ANN post-filtering bugs. | Physical `BTreeMap<TenantId, TenantIndexShard>` isolation in `basalt-index` + mandatory pre-retrieval tenant match in `basalt-retrieval`. | Cross-tenant fuzz & eval suite (`leakage == 0`) |
| `T-03` | **Silent Fact Corruption / Stale Authority** | Outdated or conflicting fact overwrites historical truth or continues serving expired state. | Bi-temporal `WalCanonicalStore` (`[valid_from, valid_until)` + `[recorded_at, superseded_at)`). Conflicting concurrent facts create a `ConflictGroup` and mark status `Disputed`. | Temporal `AS OF` & conflict adjudication tests |
| `T-04` | **Audit Log or Evidence Tampering** | Disk corruption or attacker alters stored evidence bytes or deletes an audit event. | Content-addressed SHA-256 verification on every `EvidenceVault::get` + RFC 6962 Merkle Tree inclusion/consistency proof + Ed25519 Signed Tree Heads. | Bit-flip & record-deletion tamper tests |
| `T-05` | **Intrinsic & Extrinsic Hallucination** | Model fabricates uncited claim or cites valid evidence ID while contradicting its value `[4][20]`. | `basalt-verifier` decomposes claims, validates cited `EvidenceId` existence/hash/tenant, checks predicate-object conflict (`Contradicted`) and span entailment (`Supported` vs `Unsupported`), triggering abstention. | `basalt-verifier` & `basalt-eval` hallucination suite |
| `T-06` | **GDPR Erasure vs. Audit Integrity Conflict** | Subject invokes Right-to-Erasure, threatening to break immutable cryptographic audit hashes. | NIST SP 800-88 cryptographic erasure: subject bytes encrypted with per-`SubjectId` ChaCha20-Poly1305 AEAD key; shredding key renders ciphertext permanently unrecoverable while Merkle hashes remain valid. | Crypto-shredding + post-erasure Merkle verification test |
| `T-07` | **Malicious ML Checkpoint / Pickle ACE** | Compromised `.pt`/`.bin` pickle file or malformed polyglot `.safetensors` shard loaded during recovery `[22]`. | `basalt-checkpoint` rejects unverified pickle formats by default, validates Ed25519 manifest signatures, verifies shard SHA-256 digests, and natively parses `.safetensors` headers for zero holes, zero overlaps, and exact `dtype * shape` byte bounds. | Malformed/polyglot `.safetensors` & pickle rejection tests |
| `T-08` | **Crash / Torn Write During Commit** | Power loss mid-write leaves canonical store or derived index half-written. | WAL frame SHA-256 checksums (truncating incomplete tail frames on recovery), atomic temp-file + `sync_all` + `rename` snapshots, and Blue/Green index generations (`Building` never serves traffic). | Torn-write truncation & crash-recovery simulation tests |

---

## 4. Recovery Objectives & Operational Limits

- **Recovery Point Objective (RPO):** `0` committed transactions on local `fsync`-enabled storage (`WalCanonicalStore` syncs frame bytes + SHA-256 trailer before returning `Ok`).
- **Recovery Time Objective (RTO):** Deterministic startup replay of WAL + rebuild of derived in-memory/snapshot `basalt-index` shards directly from `Verified` canonical state.
- **Boundary Input Caps (DoS Prevention):**
  - Maximum single evidence payload: configurable (default `16 MiB`), strict UTF-8 / declared MIME verification.
  - Maximum string field length (identifiers, predicates, tags): `512 bytes`, rejecting ASCII control characters (`0x00..=0x1F` except `\n`, `\r`, `\t` in text bodies).
  - Maximum `.safetensors` JSON header length: `100 MiB` (matching Hugging Face specification DoS guard `[22]`).
