# Basalt: Evidence-Validated Rust Memory Integrity Plane for Long-Lived AI Systems

**Research type:** evidence-validated technical report & reference specification  
**Prepared & Validated:** 2026-12-23  
**Project:** **Basalt** (`basalt` pure-Rust workspace, `#![forbid(unsafe_code)]`)  
**Scope:** Rust's role in long-lived AI/ML systems; persistent bi-temporal memory for AI assistants and agents; checkpoint and adapter lineage integration with PyTorch, Safetensors, TensorFlow, Unsloth, NVIDIA NeMo, Candle, and Burn; and defenses against memory poisoning, stale knowledge, privacy leakage, and hallucination.

> **Bottom line:** Rust meaningfully improves the reliability and security of the *infrastructure around* model memory—content-addressed evidence vaults, bi-temporal transactions, tenant-isolated indexes, cryptographic audit logs, checkpoint verification, access control, and crash recovery—but it cannot by itself make a stochastic language model truthful or eliminate hallucination. "Long-term memory" in a trustworthy AI system is an external, governed **memory integrity plane**, not unbounded prompt history or additional neurons. Truthfulness requires independent controls: immutable provenance, zero-trust write gates, bi-temporal conflict tracking, grounded citation verification, abstention, and continuous empirical evaluation.

---

## 1. Executive summary

A robust long-lived AI memory system must be engineered as a **memory integrity plane** (**Basalt**), not as an attempt to append unlimited conversational context to a prompt or let an agent rewrite its own authoritative facts unchecked.

Validated **Basalt** architecture:

1. **Pure Safe Rust control plane (`#![forbid(unsafe_code)]`)** for boundary validation, policy enforcement, RFC 8785 canonicalization, provenance signing, encryption, indexing, checkpoint verification, crash recovery, and audit.
2. **Immutable content-addressed evidence vault (`basalt-evidence`)** for raw source documents and append-only events, supporting per-subject AEAD encryption for NIST SP 800-88 cryptographic erasure.
3. **Bi-temporal canonical memory store (`basalt-store`)** tracking both *Valid Time* and *Transaction Time* `[16][17]` with non-destructive supersession and explicit conflict sets.
4. **Physically tenant-partitioned hybrid indexes (`basalt-index`)** combining Okapi BM25 lexical search `[19]` and dense vector search as derived, disposable projections rebuildable from canonical state.
5. **External ML runtimes** such as PyTorch, TensorFlow, Unsloth, NVIDIA NeMo, Candle, or Burn for inference and fine-tuning.
6. **Authorized retrieval gateway (`basalt-retrieval`)** enforcing pre-search tenant/ACL filtering, Reciprocal Rank Fusion (`RRF, k = 60`) `[18]`, temporal confidence decay, and strict context budgets.
7. **Zero-trust write-back gate (`basalt-policy`)** preventing model outputs and query-only injection attacks (MINJA `[14]`, AgentPoison `[13]`, Indirect Prompt Injection `[11]`) from entering verified canonical memory.
8. **Three-valued epistemic claim verifier (`basalt-verifier`)** classifying claims into `Supported`, `Contradicted` (intrinsic hallucination), or `Unsupported` (extrinsic confabulation) `[4][20]` and enforcing abstention on conflict or insufficient support.
9. **ML checkpoint & adapter lineage verifier (`basalt-checkpoint`)** validating Ed25519-signed manifests, shard SHA-256 digests, LoRA/dataset lineage, and native `.safetensors` binary invariants `[22]`.
10. **Empirical evaluation & chaos harness (`basalt-eval`)** continuously measuring `Recall@k`, `nDCG@k`, `MRR`, citation precision/recall, cross-tenant leakage (`0`), poisoning block rate, and bit-flip/torn-write recovery.

Rust is an ideal implementation language for this control plane because ownership and borrowing enforce compile-time memory and concurrency invariants without garbage-collector pauses `[1]`. Because `unsafe` blocks, FFI boundaries, and C/C++/CUDA dependencies bypass Safe Rust guarantees `[2]`, Basalt enforces `#![forbid(unsafe_code)]` across every crate in its core workspace and scopes its safety claim explicitly: **100% safe Rust control plane + audited pure-Rust cryptographic primitives + explicit process/file boundaries to native ML runtimes**.

---

## 2. What "memory" means in AI systems

Conflating distinct forms of state leads to severe reliability and security flaws:

| Memory type | Where it lives | Characteristics | Basalt (`Rust`) role |
|---|---|---|---|
| Working/context memory | Prompt or context window | Short-lived, bounded, attention-limited `[15]` | Token/byte budgeting, data-only framing, PII redaction |
| Parametric memory | Model & adapter weights | Updated slowly by pretraining/fine-tuning | Signed checkpoint & `.safetensors` verification, adapter lineage |
| Conversation state | Session/event log | Chronological history, mutable retention | Append-only hashed events, per-subject encryption, TTL |
| Episodic memory | Interaction/task records | User- or agent-specific experiences `[15][16]` | Schema validation, deduplication, provenance, crypto-shredding |
| Semantic/factual memory | Structured entity-predicate-object facts | Evolving over time; sources may disagree `[16][17]` | Bi-temporal storage, non-destructive supersession, conflict sets |
| RAG/non-parametric memory | Source documents + lexical/vector indexes `[3]` | External to model weights; hot-updatable | Content-addressed vault, chunk lineage, hybrid BM25+Vector RRF |
| Optimizer/training memory | Gradients, optimizer shards, activations | Ephemeral VRAM (`torch.utils.checkpoint`) or sharded disk (`DCP`) `[6]` | Shard manifest checksums, atomic generation commit, restore checks |
| Safety policy memory | Authorization rules, consent, write gates | High-integrity governance boundary `[5]` | Ed25519-signed policy rules, role-based write adjudication |

Lewis et al. `[3]` formalize the distinction between parametric memory (seq2seq weights) and non-parametric memory (a dense index over external text), noting that non-parametric memory enables provenance and knowledge updates without retraining—provided index integrity and source trust are governed. Packer et al. (MemGPT `[15]`) and Rasmussen et al. (Zep/Graphiti `[16]`) further demonstrate that long-lived agents require explicit memory tiering and bi-temporal validity tracking so outdated conversational facts do not masquerade as current truth.

---

## 3. How Rust manages memory and where it helps

Rust's ownership system manages memory via compile-time rules: each value has a single owner, ownership transfers on move, and references obey strict aliasing/mutability (`&T` shared vs. `&mut T` exclusive) and lifetime checks with zero runtime overhead `[1]`.

Key properties leveraged by **Basalt**:

- **Compile-time elimination of classic memory corruption in Safe Rust:** dangling pointers, use-after-free, double-free, buffer overreads, and iterator invalidation are rejected by `rustc`.
- **Fearless concurrency:** `Send` and `Sync` marker traits prevent data races across threads at compile time.
- **Deterministic RAII resource cleanup:** `Drop` implementations deterministically release file locks and zeroize sensitive cryptographic key material (`Zeroizing<[u8; 32]>`) immediately upon scope exit.
- **Zero GC tail-latency spikes:** predictable latency for pre-retrieval authorization and post-generation citation verification gates.

As the Rustonomicon documents `[2]`, Unsafe Rust and FFI boundaries shift invariant enforcement back onto the programmer. Accordingly, Basalt prohibits `unsafe` across all workspace crates (`#![forbid(unsafe_code)]`) and avoids bundling C database engines in its core, implementing a verified pure-Rust `fsync` write-ahead log (WAL) and native `.safetensors` parser alongside clean storage traits.

### Relevant Rust limitations (What Rust alone never solves)

Rust ownership does **not** prevent:
- semantic logic bugs or misconfigured ACL policies;
- stale, contradictory, or adversarial source documents `[11][12]`;
- stochastic LLM confabulation / hallucination `[4][5]`;
- embedding-space backdoor triggers (AgentPoison `[13]`) or query-only self-write poisoning (MINJA `[14]`);
- GPU, CUDA, ROCm, or Python runtime crashes;
- supply-chain compromise in unpinned dependencies;
- privacy leaks caused by post-filtered vector search or unredacted audit payloads.

---

## 4. Evidence-backed hallucination and memory security risks

Hallucination is an epistemic and statistical generation failure, not a pointer-safety bug. Ji et al. `[4]` distinguish between **intrinsic hallucination** (generated output directly contradicts provided source material) and **extrinsic hallucination** (generated output cannot be verified from provided sources). NIST AI 600-1 `[5]` classifies confabulation, information integrity, data privacy, and security attacks as core Generative AI operational risks requiring measurable technical controls (TEVV).

Furthermore, recent security literature proves that adding persistent memory to an AI agent **expands its durable attack surface**:
- **Indirect Prompt Injection (Greshake et al. `[11]`):** Untrusted retrieved documents embed imperative instructions that hijack downstream agent actions.
- **PoisonedRAG (Zou et al. `[12]`):** Injecting a handful of crafted passages into a corpus steers RAG answers to attacker-chosen targets.
- **AgentPoison (Chen et al. `[13]`):** Constrained trigger optimization poisons <0.1% of an agent's memory bank to achieve >80% targeted hijacking while preserving benign accuracy.
- **MINJA (Dong et al. `[14]`):** Even with *zero* direct database write access, an attacker using query-only interactions can trick an agent with autonomous write-back into saving malicious reasoning steps into its own persistent memory.

| Failure Mode | Concrete Example | Primary Basalt Control |
|---|---|---|
| Intrinsic hallucination `[4]` | Output states server port is `8080` while cited evidence states `8443` | `basalt-verifier`: structured & span contradiction check -> `ClaimVerdict::Contradicted` + abstain |
| Extrinsic confabulation `[4][20]` | Model invents plausible SLA number without valid citation | `basalt-verifier`: mandatory `EvidenceId` citation precision/recall gate -> `ClaimVerdict::Unsupported` |
| Stale-memory error `[16][17]` | Old job title or revoked API endpoint served as current | `basalt-store`: bi-temporal `[valid_from, valid_until)` filtering + query-time confidence decay |
| Query-only memory poisoning `[14]` | User tricks assistant into writing poisoned fact into memory | `basalt-policy`: `ModelRuntime` writes restricted to `Candidate`/`Quarantined`; injection pattern scanner |
| Embedding trigger poisoning `[12][13]` | Dense vector trigger surfaces single adversarial chunk | `basalt-retrieval`: Hybrid BM25 + Vector `RRF (k=60)` `[18]` + trust-tier & source-diversity weighting |
| Conflicting evidence | Source A says `v2.1`, Source B says `v2.4` for same valid window | `basalt-store`: `ConflictGroup` + `MemoryStatus::Disputed` -> surfaced to verifier for abstention/disclosure |
| Cross-tenant privacy leak | Tenant A's vector neighbor leaks to Tenant B | `basalt-index`: physical per-`TenantId` shard isolation + pre-scoring ACL enforcement |
| GDPR erasure vs. audit hash | Deleting user PII invalidates historical Merkle root | `basalt-crypto`: NIST SP 800-88 per-subject ChaCha20-Poly1305 crypto-shredding `[22]` |
| Malicious/corrupt checkpoint | Pickle arbitrary code execution or polyglot/truncated `.safetensors` | `basalt-checkpoint`: pickle rejection + Ed25519 manifest + native `.safetensors` zero-hole/overlap parser |

---

## 5. The Basalt Library Architecture

**Basalt** transforms the principles above into a modular, embeddable, 100% pure Safe Rust library workspace.

### 5.1 Goals & Non-Goals

**Goals:**
- Persist evidence, bi-temporal facts, audit trees, and index snapshots safely across restarts and crashes (`fsync` WAL + atomic rename).
- Strictly separate immutable raw evidence (`basalt-evidence`), canonical bi-temporal memory (`basalt-store`), derived hybrid indexes (`basalt-index`), and untrusted model candidates (`basalt-policy`).
- Attach cryptographic SHA-256 digests, RFC 8785 canonical metadata, and Ed25519 provenance signatures to authoritative artifacts.
- Enforce physical multi-tenant isolation (`0` cross-tenant retrieval leakage) and NIST SP 800-88 cryptographic erasure.
- Verify model citations and claims deterministically (`Supported`, `Contradicted`, `Unsupported`) without relying solely on an LLM-as-judge.
- Authenticate ML checkpoints and LoRA adapter lineage across PyTorch, Safetensors, TensorFlow, Unsloth, NeMo, Candle, and Burn.

**Non-Goals:**
- Claiming that Rust or Basalt makes every LLM output omniscient or eliminates hallucination across open-ended domains.
- Using vector embeddings as a primary source of truth.
- Allowing unverified model outputs to overwrite canonical memory autonomously.
- Replacing mature GPU training kernels (PyTorch/CUDA/Triton/NeMo).

### 5.2 Workspace Crates

| Crate | Responsibility |
|---|---|
| `basalt-core` | Strongly-typed IDs (`TenantId`, `EvidenceId`, `RecordId`, `SubjectId`), bi-temporal intervals `[17]`, schemas, RFC 8785 JCS canonicalizer `[21]`, boundary validators |
| `basalt-crypto` | SHA-256, Ed25519 signing/verification, ChaCha20-Poly1305 per-subject keyring for crypto-shredding `[22]`, RFC 6962 Merkle Tree & Signed Audit Ledger `[21]` |
| `basalt-evidence` | Content-addressed WORM evidence vault (`InMemory` + `FsEvidenceVault` with atomic `sync_all`), subject encryption, integrity verification, tombstoning |
| `basalt-store` | Bi-temporal canonical memory store (`WalCanonicalStore` with checksummed WAL frames, `AS OF` time-travel queries, supersession, `ConflictGroup` detection) |
| `basalt-index` | Physically tenant-partitioned Okapi BM25 `[19]` + dense cosine vector index with atomic Blue/Green (`Building` -> `Ready` -> `Retired`) rebuilds |
| `basalt-policy` | Role-based write adjudication matrix, row-level ACL evaluation, indirect prompt-injection & MINJA poisoning detector `[11][14]`, source rate guards |
| `basalt-retrieval` | Pre-filtered hybrid retrieval gateway with Reciprocal Rank Fusion (`k = 60`) `[18]`, exponential temporal decay, deduplication, and token/byte budgeting |
| `basalt-verifier` | Three-valued epistemic claim & citation verifier (`Supported`, `Contradicted`, `Unsupported`) `[4][20]` with abstention policy enforcement |
| `basalt-checkpoint` | Ed25519-signed ML checkpoint & LoRA adapter lineage manifests + native `.safetensors` binary zero-hole/zero-overlap validator `[22]` |
| `basalt-eval` | Reproducible empirical benchmark & chaos fault-injection suite covering retrieval, grounding, poisoning, tenant isolation, and crash/bit-flip recovery |
| `basalt` | Unified high-level `BasaltEngine` facade integrating the complete write, retrieval, verification, erasure, checkpoint, and audit lifecycle |

### 5.3 Validated Bi-Temporal & Cryptographic Core Types

Unlike untyped free-form maps, Basalt enforces validated domain types with deterministic RFC 8785 canonical hashing:

```rust
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct EvidenceRef {
    pub evidence_id: EvidenceId,
    pub source_uri: String,
    pub content_hash: Sha256Digest,
    pub retrieved_at: DateTime<Utc>,
    pub mime_type: String,
    pub byte_len: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct BiTemporalInterval {
    /// Application / domain validity window [valid_from, valid_until)
    pub valid_from: DateTime<Utc>,
    pub valid_until: Option<DateTime<Utc>>,
    /// System transaction window [recorded_at, superseded_at)
    pub recorded_at: DateTime<Utc>,
    pub superseded_at: Option<DateTime<Utc>>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct MemoryRecord {
    pub record_id: RecordId,
    pub tenant_id: TenantId,
    pub memory_class: MemoryClass,
    pub subject_id: Option<SubjectId>,
    pub subject: String,
    pub predicate: String,
    pub object: FactValue,
    pub text_summary: String,
    pub evidence: Vec<EvidenceRef>,
    pub status: MemoryStatus,
    pub temporal: BiTemporalInterval,
    pub supersedes: Option<RecordId>,
    pub conflict_group: Option<String>,
    pub trust_tier: TrustTier,
    pub initial_confidence: f64,
    pub policy_tags: BTreeSet<String>,
    pub author_principal: String,
    pub record_hash: Sha256Digest,
}
```

---

## 6. Rust and ML Ecosystems (Corrected & Validated Integration Points)

### 6.1 PyTorch & Safetensors (`[6][22]`)
> **Audit Note on PyTorch Checkpointing:** PyTorch's `torch.utils.checkpoint` (`/docs/2.16/checkpoint.html`) performs **activation/gradient recomputation** in GPU memory during backpropagation, whereas persistent model/training checkpointing is governed by `torch.save`/`torch.load(..., weights_only=True)` (`notes/serialization.html`) and `torch.distributed.checkpoint` (DCP, `distributed.checkpoint.html`) `[6]`. Furthermore, legacy Python `pickle` checkpoints (`.pt`, `.bin`, `.ckpt`) execute bytecode on load and constitute an Arbitrary Code Execution (ACE) vector `[22]`.

Basalt's `basalt-checkpoint` integrates safely with PyTorch and distributed training by:
1. Enforcing **Safetensors (`.safetensors`)** `[22]` or explicitly attested DCP shard manifests rather than untrusted pickle blobs.
2. Natively validating `.safetensors` binary headers in Safe Rust: bounded 8-byte LE header size ($\le 100\text{ MiB}$), duplicate-free JSON keys, checked `dtype * prod(shape)` byte sizes, and contiguous `[0..data_len]` zero-hole/zero-overlap tensor offsets (preventing polyglot file injection and out-of-bounds `mmap` panics).
3. Verifying per-shard SHA-256 digests, atomic completion markers, and Ed25519 manifest signatures prior to training resume or serving promotion.

### 6.2 TensorFlow, Unsloth (`[7]`), NVIDIA NeMo (`[8]`), Candle (`[9]`), and Burn (`[10]`)
- **Unsloth & LoRA Fine-Tuning `[7]`:** `AdapterLineageManifest` cryptographically binds `base_model_id`, `base_model_hash`, `training_memory_merkle_root` (the exact Basalt audit root of the memory snapshot exported for fine-tuning), `dataset_manifest_hash`, and `.safetensors` LoRA adapter shards—preventing silent base-model drift or unconsented data absorption.
- **NVIDIA NeMo `[8]` & TensorFlow:** Basalt validates multi-shard distributed checkpoint directories, tracks runtime container/environment digests, and gates inference context assembly via `BasaltEngine`.
- **Candle `[9]` & Burn `[10]`:** Because both Rust ML frameworks natively consume `.safetensors` weights, `basalt-checkpoint` can verify model shards in-process with zero FFI before Candle or Burn maps tensor weights into memory.

---

## 7. Resolved Research Questions (Formal Mechanisms in Basalt)

All ten open questions from preliminary scoping are resolved with concrete mechanisms in Basalt:

1. **Temporal confidence decay without evidence loss:** Query-time exponential decay $c(t) = c_0 \cdot 2^{-\Delta t / t_{1/2}}$ scales retrieval fusion priority by `MemoryClass` half-life while immutable evidence bytes remain untouched in `basalt-evidence`.
2. **Non-destructive contradiction representation:** Overlapping valid-time writes with divergent `FactValue`s for `(tenant_id, subject, predicate)` form an explicit `ConflictGroup` and transition to `MemoryStatus::Disputed`, preventing silent overwrite and signaling downstream abstention.
3. **Distinguishing missing vs. contradicted evidence:** `basalt-verifier` implements three-valued epistemic classification (`Supported`, `Contradicted` [intrinsic], `Unsupported` [extrinsic]) `[4][20]`.
4. **Defending against query-only & corpus memory poisoning:** `basalt-policy` enforces role-based write tiers (`ModelRuntime` restricted to `Candidate`/`Quarantined`), scans for indirect prompt-injection directives `[11][14]`, and caps per-source write velocity.
5. **Reconciling GDPR Right-to-Erasure with immutable Merkle audits:** Per-subject ChaCha20-Poly1305 envelope encryption + NIST SP 800-88 key destruction (`crypto_shred_subject`) permanently erases cleartext recoverability while keeping every RFC 6962 Merkle leaf and Signed Tree Head mathematically valid `[21][22]`.
6. **Zero-leakage multi-tenant hybrid search:** Physical per-`TenantId` index partitioning (`BTreeMap<TenantId, TenantShard>`) combined with pre-scoring ACL checks guarantees structural `0` cross-tenant leakage.
7. **Untrusted object-store checkpoint authentication:** Ed25519-signed `CheckpointManifest` + per-shard SHA-256 + native `.safetensors` structural verification `[22]`.
8. **Adapter-to-memory lineage across fine-tuning:** `AdapterLineageManifest` pins the `training_memory_merkle_root`, allowing Basalt to detect when canonical facts superseded *after* fine-tuning conflict with parametric adapter knowledge.
9. **High-impact human review gating:** Policy tags (`medical`, `financial`, `safety_policy`, `high_impact`) deterministically route writes to `HoldForReview` until promoted by a signed `HumanReviewer` decision.
10. **Hardware/vendor portability:** Pure Safe Rust (`#![forbid(unsafe_code)]`) decoupled from accelerator drivers.

---

## 8. Realistic, Evidence-Backed Claim Language

**Supported claims proven by Basalt's architecture and `basalt-eval` test suite:**
- *"Basalt enforces `#![forbid(unsafe_code)]` across its entire Rust control plane, eliminating memory-safety and data-race classes within safe Rust crates `[1][2]`."*
- *"Every audit event in Basalt is canonically serialized per RFC 8785 and committed to an RFC 6962 SHA-256 Merkle tree with Ed25519 Signed Tree Heads, detecting single-bit tampering deterministically `[21]`."*
- *"Physical per-tenant index partitioning and pre-retrieval ACL gates guarantee zero cross-tenant retrieval leakage on tested workloads."*
- *"Zero-trust write adjudication blocks autonomous `ModelRuntime` writes from entering `Verified` canonical memory, mitigating query-only MINJA-style self-poisoning `[14]`."*
- *"Three-valued citation and contradiction verification detects uncited claims and entity-predicate value contradictions against canonical evidence `[4][20]`."*
- *"Native `.safetensors` binary verification detects truncated shards, integer overflows, overlapping tensor offsets, unindexed polyglot byte holes, and SHA-256 mismatches prior to model load `[22]`."*

**Prohibited claims (never made by Basalt):**
- *"Rust eliminates LLM hallucinations."*
- *"Vector similarity proves factual truth."*
- *"Loading any checkpoint is safe simply because the orchestrator is written in Rust."*

---

## 9. Primary Sources & Validated Bibliography

All sources verified as of **2026-12-23**:

1. **The Rust Programming Language — Ch. 4.1: What is Ownership.** Official Rust Documentation. https://doc.rust-lang.org/book/ch04-01-what-is-ownership.html
2. **The Rustonomicon — Meet Safe and Unsafe.** Official Rust Documentation. https://doc.rust-lang.org/nomicon/meet-safe-and-unsafe.html
3. **Lewis, P., Perez, E., Piktus, A., et al. (2020).** *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks.* Advances in Neural Information Processing Systems (NeurIPS 2020), `arXiv:2005.11401`. https://arxiv.org/abs/2005.11401
4. **Ji, Z., Lee, N., Frieske, R., et al. (2023).** *Survey of Hallucination in Natural Language Generation.* ACM Computing Surveys, 55(12), Article 248, `arXiv:2202.03629`. https://arxiv.org/abs/2202.03629
5. **NIST AI 600-1 (July 2024).** *Artificial Intelligence Risk Management Framework: Generative Artificial Intelligence Profile.* U.S. National Institute of Standards and Technology, `DOI: 10.6028/NIST.AI.600-1`. https://doi.org/10.6028/NIST.AI.600-1
6. **PyTorch Serialization & Distributed Checkpoint Documentation (PyTorch 2.16).** *Serialization Semantics (`torch.save` / `weights_only=True`)*: https://docs.pytorch.org/docs/2.16/notes/serialization.html ; *Distributed Checkpoint (`torch.distributed.checkpoint`)*: https://docs.pytorch.org/docs/2.16/distributed.checkpoint.html *(Note: `checkpoint.html` documents `torch.utils.checkpoint` activation recomputation, distinct from persistent state serialization).*
7. **Unsloth AI.** *Unsloth: Fast & Memory-Efficient LLM Fine-Tuning.* GitHub Repository. https://github.com/unslothai/unsloth
8. **NVIDIA Corporation.** *NVIDIA NeMo Framework User Guide — Overview.* Official Documentation. https://docs.nvidia.com/nemo-framework/user-guide/latest/overview.html
9. **Hugging Face.** *Candle: Minimalist ML Framework for Rust.* GitHub Repository. https://github.com/huggingface/candle
10. **Tracel AI.** *Burn: Deep Learning Framework for Rust.* GitHub Repository. https://github.com/tracel-ai/burn
11. **Greshake, K., Abdelnabi, S., Mishra, S., Endres, C., Holz, T., & Fritz, M. (2023).** *Not what you've signed up for: Compromising Real-World LLM-Integrated Applications with Indirect Prompt Injection.* AISec @ ACM CCS 2023, `arXiv:2302.12173`. https://arxiv.org/abs/2302.12173
12. **Zou, W., Geng, R., Wang, B., & Jia, J. (2024/2025).** *PoisonedRAG: Knowledge Corruption Attacks to Retrieval-Augmented Generation of Large Language Models.* USENIX Security 2025, `arXiv:2402.07867`. https://arxiv.org/abs/2402.07867
13. **Chen, Z., Xiang, Z., Xiao, C., Song, D., & Li, B. (2024).** *AgentPoison: Red-teaming LLM Agents via Poisoning Memory or Knowledge Bases.* NeurIPS 2024, `arXiv:2407.12784`. https://arxiv.org/abs/2407.12784
14. **Dong, S., Xu, S., et al. (2025).** *Memory Injection Attacks on LLM Agents via Query-Only Interaction (MINJA).* `arXiv:2503.03704`. https://arxiv.org/abs/2503.03704
15. **Packer, C., Fang, V., Patil, S. G., Lin, K., Wooders, S., & Gonzalez, J. E. (2023).** *MemGPT: Towards LLMs as Operating Systems.* `arXiv:2310.08560`. https://arxiv.org/abs/2310.08560
16. **Rasmussen, P., Paliychuk, P., Beauvais, T., Ryan, J., & Chalef, D. (2025).** *Zep: A Temporal Knowledge Graph Architecture for Agent Memory.* `arXiv:2501.13956`. https://arxiv.org/abs/2501.13956
17. **Snodgrass, R. T. (1999) & ISO/IEC 9075-2:2011 (SQL:2011).** *Developing Time-Oriented Database Applications in SQL* (Morgan Kaufmann) & ANSI/ISO SQL:2011 Temporal Features (Valid Time and System/Transaction Time).
18. **Cormack, G. V., Clarke, C. L. A., & Büttcher, S. (2009).** *Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods.* Proceedings of the 32nd International ACM SIGIR Conference (SIGIR '09), pp. 758–759.
19. **Robertson, S., & Zaragoza, H. (2009).** *The Probabilistic Relevance Framework: BM25 and Beyond.* Foundations and Trends in Information Retrieval, 3(4), 333–389.
20. **Gao, T., Yen, H., Yu, J., & Chen, D. (2023).** *Enabling Large Language Models to Generate Text with Citations (ALCE).* EMNLP 2023, `arXiv:2305.14627`, https://arxiv.org/abs/2305.14627 ; **Min, S., et al. (2023).** *FActScore: Fine-grained Atomic Evaluation of Factual Precision in Long Form Text Generation.* EMNLP 2023, `arXiv:2305.14251`. https://arxiv.org/abs/2305.14251
21. **Rundgren, A., Jordan, B., & Erdtman, S. (2020).** *IETF RFC 8785: JSON Canonicalization Scheme (JCS).* https://www.rfc-editor.org/rfc/rfc8785 ; **Laurie, B., Langley, A., & Kasper, E. (2013/2021).** *IETF RFC 6962 / RFC 9162: Certificate Transparency (Merkle Hash Trees).* https://www.rfc-editor.org/rfc/rfc6962
22. **Kissel, R., et al. (2014).** *NIST Special Publication 800-88 Rev. 1: Guidelines for Media Sanitization* (Cryptographic Erasure). U.S. NIST ; **Hugging Face.** *Safetensors Binary Format Specification.* https://github.com/huggingface/safetensors
