# Basalt — Architecture & Formal Invariants Specification

**Version:** 0.1.0  
**Safety Profile:** `#![forbid(unsafe_code)]` enforced across all 11 workspace crates

---

## 1. Crate Topology & Dependency DAG

Basalt is structured as a strict directed acyclic graph (DAG) of single-responsibility Rust crates:

```mermaid
graph TD
    Facade["basalt (Unified Engine & Facade)"]
    Eval["basalt-eval (Benchmarks & Chaos Suite)"]
    Ret["basalt-retrieval (RRF Gateway & Budgeter)"]
    Ver["basalt-verifier (3-Valued Claim & Citation Verifier)"]
    Ckpt["basalt-checkpoint (Safetensors & ML Lineage Verifier)"]
    Pol["basalt-policy (ACL, Write Gate & Poisoning Detector)"]
    Idx["basalt-index (Per-Tenant BM25 + Vector Blue/Green)"]
    Store["basalt-store (Bi-Temporal WAL Canonical Store)"]
    Ev["basalt-evidence (Content-Addressed WORM + Crypto-Shred Vault)"]
    Cry["basalt-crypto (Ed25519, ChaCha20-Poly1305, RFC 6962 Merkle)"]
    Core["basalt-core (Schemas, Bi-Temporal Algebra, RFC 8785 JCS)"]

    Eval --> Facade
    Facade --> Ret
    Facade --> Ver
    Facade --> Ckpt
    Facade --> Pol
    Facade --> Idx
    Facade --> Store
    Facade --> Ev
    Facade --> Cry
    Facade --> Core

    Ret --> Idx
    Ret --> Store
    Ret --> Ev
    Ret --> Pol
    Ver --> Store
    Ver --> Ev
    Ckpt --> Cry
    Ckpt --> Core
    Pol --> Core
    Pol --> Cry
    Idx --> Core
    Store --> Core
    Store --> Cry
    Ev --> Core
    Ev --> Cry
    Cry --> Core
```

---

## 2. Core Formalisms & Algorithms

### 2.1 Deterministic Canonical Serialization (`basalt-core`)
Following **IETF RFC 8785 (JSON Canonicalization Scheme)** `[21]`, every structured record, audit event, and checkpoint manifest is canonicalized prior to hashing or Ed25519 signing:
- Object keys are sorted lexicographically by UTF-16/Unicode code order.
- All insignificant whitespace is omitted.
- Strings follow minimal RFC 8259 / RFC 8785 escaping; floating-point `NaN`/`Infinity` are rejected at schema boundaries.

### 2.2 Tamper-Evident Merkle Audit Ledger (`basalt-crypto`)
Following **IETF RFC 6962** `[21]`, audit events are committed as leaves in a domain-separated binary Merkle hash tree using SHA-256:
$$\text{LeafHash}(e_i) = \text{SHA256}(\texttt{0x00} \parallel \text{JCS}(e_i))$$
$$\text{NodeHash}(L, R) = \text{SHA256}(\texttt{0x01} \parallel L \parallel R)$$
- **Inclusion Proof:** $O(\log_2 N)$ sibling path proving event $e_i$ is committed under a signed root.
- **Consistency Proof:** Proves tree size $M \ge N$ is an append-only extension of historical tree size $N$.
- **Signed Tree Head (STH):** Ed25519 signature over `(tree_size, timestamp, root_hash)`.

### 2.3 NIST SP 800-88 Cryptographic Erasure (`basalt-crypto` + `basalt-evidence`)
When an evidence object carries `subject_id: Some(S)`:
1. `SubjectKeyRing` derives or holds a dedicated 256-bit ChaCha20-Poly1305 key $K_S$ stored in `Zeroizing<[u8; 32]>`.
2. Raw evidence bytes $P$ are hashed ($\text{content\_hash} = \text{SHA256}(P)$) and encrypted with a random 96-bit nonce $N$: $C = \text{AEAD\_Enc}(K_S, N, \text{AAD}=\text{evidence\_id}, P)$.
3. Upon `crypto_shred_subject(S)`, $K_S$ is zeroized in memory, purged from the keyring store, and the subject is recorded in the `ShreddedSubjects` tombstone set, emitting an audit event without modifying any historical Merkle leaf.

### 2.4 Bi-Temporal Canonical Memory Model (`basalt-store`)
Following **Snodgrass & SQL:2011** `[17]` and **Zep/Graphiti** `[16]`, every `MemoryRecord` carries two orthogonal intervals:
- **Valid Time:** $[t_{\text{valid\_from}}, t_{\text{valid\_until}})$ — when the fact holds in the modeled domain.
- **Transaction Time:** $[t_{\text{recorded\_at}}, t_{\text{superseded\_at}})$ — when the record version was authoritative in Basalt.

**Invariants:**
1. **Point-in-Time Reproducibility (`query_as_of`):** Querying with `(valid_at = V, transaction_at = T)` returns exact records where $t_{\text{valid\_from}} \le V < t_{\text{valid\_until}}$ AND $t_{\text{recorded\_at}} \le T < t_{\text{superseded\_at}}$.
2. **Explicit Supersession vs. Conflict Detection:**
   - If a write explicitly specifies `supersedes: Some(prev_id)` with proper authorization, `prev_id` transitions to `MemoryStatus::Superseded` with $t_{\text{superseded\_at}} = \text{now}$.
   - If an authorized write introduces a *different* `object` value for an existing `Verified` `(tenant_id, subject, predicate)` with overlapping valid time *without* explicit supersession, Basalt refuses silent overwrite: it creates/updates a `ConflictGroup` and marks conflicting records `Disputed` until adjudicated.

### 2.5 Physically Partitioned Hybrid Retrieval (`basalt-index` + `basalt-retrieval`)
1. **Physical Tenant Isolation:** `HybridIndex` stores shards inside `BTreeMap<TenantId, Arc<TenantGeneration>>`. A query for `tenant_a` only ever resolves `shards.get(&tenant_a)`—cross-tenant data structures are never even traversed.
2. **Blue/Green Atomic Generations:** Rebuilding an index constructs a new `IndexGeneration` in `IndexState::Building`, verifies record counts and manifest digest, and atomically swaps the `Ready` pointer.
3. **Okapi BM25 + Cosine Vector + RRF (`k = 60`):**
   - Lexical ranker computes BM25 ($k_1 = 1.2, b = 0.75$) `[19]` over pre-filtered authorized records.
   - Vector ranker computes L2-normalized cosine similarity over pre-filtered authorized embeddings matching the active `embedding_model_version`.
   - Scores fuse via **Reciprocal Rank Fusion** `[18]` weighted by query-time exponential confidence decay:
     $$\text{FinalScore}(d) = \left(\sum_{r \in \{\text{BM25}, \text{Vec}\}} \frac{1}{60 + \text{rank}_r(d)}\right) \cdot 2^{-\Delta t(d) / t_{1/2}(d)}$$

### 2.6 Three-Valued Epistemic Claim Verifier (`basalt-verifier`)
Given a model draft containing structured or inline-cited claims (`ClaimStatement { subject, predicate, object, text, cited_evidence_ids }`):
1. Verify every `cited_evidence_id` exists in `basalt-evidence`, belongs to the requesting `TenantId`, passes SHA-256 integrity, and is not `Tombstoned`/`Shredded`.
2. Cross-check against active canonical records for `(tenant_id, subject, predicate)`:
   - If canonical state is `Disputed` or object value contradicts active `Verified` memory / cited evidence -> **`ClaimVerdict::Contradicted`** (intrinsic hallucination `[4]`).
   - If citations are empty, invalid, cross-tenant, or fail lexical/value grounding against cited evidence text -> **`ClaimVerdict::Unsupported`** (extrinsic confabulation `[4][20]`).
   - Otherwise -> **`ClaimVerdict::Supported`**.
3. If `contradicted > 0` or `unsupported_ratio > max_unsupported_ratio`, `VerificationReport` mandates **`GatewayAction::Abstain`**.

### 2.7 Native Safetensors & ML Checkpoint Verifier (`basalt-checkpoint`)
`basalt-checkpoint` implements the binary **Safetensors** specification `[22]` directly in Safe Rust:
1. Reads 8-byte little-endian `u64` header length $N$, enforcing $0 < N \le 100\text{ MiB}$.
2. Validates byte `8` begins with `{` (`0x7B`), rejects duplicate JSON keys via custom streaming/token inspection, validates `__metadata__` is strictly `Map<String, String>`, and parses every tensor descriptor (`dtype`, `shape`, `data_offsets: [begin, end]`).
3. Computes exact expected byte length $\text{elem\_bytes}(\text{dtype}) \times \prod \text{shape}$ using checked arithmetic (`checked_mul`) to prevent integer-overflow attacks.
4. Sorts all `[begin, end)` intervals and verifies **contiguous full coverage** (`first.begin == 0`, `prev.end == next.begin`, `last.end == data_buffer_len`)—guaranteeing **zero unindexed holes (anti-polyglot) and zero overlapping tensors**.
5. Verifies per-shard SHA-256 digests and Ed25519 signature over the `CheckpointManifest` (and `AdapterLineageManifest` for Unsloth/NeMo LoRA runs).
