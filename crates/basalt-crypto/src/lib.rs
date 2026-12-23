#![forbid(unsafe_code)]

//! `basalt-crypto` provides:
//! 1. RFC 8032 Ed25519 signing and verification over RFC 8785 canonical JSON.
//! 2. Per-subject ChaCha20-Poly1305 envelope encryption and NIST SP 800-88 cryptographic erasure.
//! 3. RFC 6962 domain-separated Merkle Hash Trees with cryptographic inclusion and consistency proofs,
//!    backing an append-only, fsync-durable Signed Audit Ledger.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::sync::RwLock;

use basalt_core::{jcs, CoreError, PrincipalId, Sha256Digest, SubjectId, TenantId};
use chacha20poly1305::aead::{Aead, KeyInit, Payload};
use chacha20poly1305::{ChaCha20Poly1305, Key, Nonce};
use chrono::{DateTime, Utc};
use ed25519_dalek::{Signature, Signer, SigningKey, Verifier, VerifyingKey};
use rand_core::{OsRng, RngCore};
use serde::{Deserialize, Serialize};
use thiserror::Error;
use uuid::Uuid;
use zeroize::{Zeroize, Zeroizing};

#[derive(Debug, Error)]
pub enum CryptoError {
    #[error("core serialization error: {0}")]
    Core(#[from] CoreError),

    #[error("invalid public key or signature encoding: {0}")]
    InvalidKeyEncoding(String),

    #[error("Ed25519 signature verification failed")]
    SignatureVerificationFailed,

    #[error("subject `{subject_id}` in tenant `{tenant_id}` has been cryptographically shredded (NIST SP 800-88)")]
    SubjectCryptoShredded {
        tenant_id: String,
        subject_id: String,
    },

    #[error("AEAD encryption/decryption failure (authentication tag mismatch)")]
    AeadFailure,

    #[error("audit ledger integrity violation: {0}")]
    AuditIntegrityViolation(String),

    #[error("I/O error in durable audit log: {0}")]
    Io(#[from] std::io::Error),
}

/// Ed25519 signing keypair whose secret bytes are deterministically zeroized on drop.
pub struct SigningKeyPair {
    signing_key: SigningKey,
}

impl SigningKeyPair {
    /// Generates a fresh Ed25519 keypair from OS cryptographic randomness.
    pub fn generate() -> Self {
        let mut secret = Zeroizing::new([0u8; 32]);
        OsRng.fill_bytes(&mut *secret);
        let signing_key = SigningKey::from_bytes(&secret);
        Self { signing_key }
    }

    /// Creates a deterministic keypair from a 32-byte seed (for reproducible evaluation tests).
    pub fn from_seed(seed: [u8; 32]) -> Self {
        let secret = Zeroizing::new(seed);
        let signing_key = SigningKey::from_bytes(&secret);
        Self { signing_key }
    }

    pub fn public_key_hex(&self) -> String {
        hex::encode(self.signing_key.verifying_key().to_bytes())
    }

    pub fn sign_bytes(&self, msg: &[u8]) -> String {
        let sig: Signature = self.signing_key.sign(msg);
        hex::encode(sig.to_bytes())
    }

    pub fn sign_jcs<T: Serialize>(&self, payload: &T) -> Result<String, CryptoError> {
        let canonical = jcs::canonical_bytes(payload)?;
        Ok(self.sign_bytes(&canonical))
    }
}

/// Verifies a hex-encoded Ed25519 signature against `msg` using `public_key_hex`.
pub fn verify_signature(
    public_key_hex: &str,
    msg: &[u8],
    signature_hex: &str,
) -> Result<(), CryptoError> {
    let pk_bytes =
        hex::decode(public_key_hex).map_err(|e| CryptoError::InvalidKeyEncoding(e.to_string()))?;
    let pk_arr: [u8; 32] = pk_bytes
        .try_into()
        .map_err(|_| CryptoError::InvalidKeyEncoding("public key must be 32 bytes".to_string()))?;
    let verifying_key = VerifyingKey::from_bytes(&pk_arr)
        .map_err(|e| CryptoError::InvalidKeyEncoding(e.to_string()))?;

    let sig_bytes =
        hex::decode(signature_hex).map_err(|e| CryptoError::InvalidKeyEncoding(e.to_string()))?;
    let sig_arr: [u8; 64] = sig_bytes
        .try_into()
        .map_err(|_| CryptoError::InvalidKeyEncoding("signature must be 64 bytes".to_string()))?;
    let signature = Signature::from_bytes(&sig_arr);

    verifying_key
        .verify(msg, &signature)
        .map_err(|_| CryptoError::SignatureVerificationFailed)
}

/// Verifies a hex-encoded Ed25519 signature over the RFC 8785 canonical JSON bytes of `payload`.
pub fn verify_jcs_signature<T: Serialize>(
    public_key_hex: &str,
    payload: &T,
    signature_hex: &str,
) -> Result<(), CryptoError> {
    let canonical = jcs::canonical_bytes(payload)?;
    verify_signature(public_key_hex, &canonical, signature_hex)
}

// ---------------------------------------------------------------------------
// NIST SP 800-88 Cryptographic Erasure (Per-Subject ChaCha20-Poly1305 Keyring)
// ---------------------------------------------------------------------------

/// Authenticated ciphertext envelope bound to a specific `(TenantId, SubjectId)`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EncryptedEnvelope {
    pub subject_id: SubjectId,
    pub nonce_hex: String,
    pub ciphertext: Vec<u8>,
    pub ciphertext_hash: Sha256Digest,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShredReceipt {
    pub tenant_id: TenantId,
    pub subject_id: SubjectId,
    pub shredded_at: DateTime<Utc>,
    pub key_was_present: bool,
}

struct KeyRingInner {
    keys: BTreeMap<(TenantId, SubjectId), Zeroizing<[u8; 32]>>,
    shredded: BTreeSet<(TenantId, SubjectId)>,
}

/// Thread-safe per-subject Data Encryption Key (DEK) manager supporting NIST SP 800-88 Purge
/// via permanent key zeroization and tombstoning.
pub struct SubjectKeyRing {
    inner: RwLock<KeyRingInner>,
}

impl Default for SubjectKeyRing {
    fn default() -> Self {
        Self::new()
    }
}

impl SubjectKeyRing {
    pub fn new() -> Self {
        Self {
            inner: RwLock::new(KeyRingInner {
                keys: BTreeMap::new(),
                shredded: BTreeSet::new(),
            }),
        }
    }

    pub fn is_shredded(&self, tenant_id: &TenantId, subject_id: &SubjectId) -> bool {
        let guard = self.inner.read().expect("keyring lock poisoned");
        guard
            .shredded
            .contains(&(tenant_id.clone(), subject_id.clone()))
    }

    fn get_or_create_dek(
        &self,
        tenant_id: &TenantId,
        subject_id: &SubjectId,
    ) -> Result<Zeroizing<[u8; 32]>, CryptoError> {
        let mut guard = self.inner.write().expect("keyring lock poisoned");
        let scope = (tenant_id.clone(), subject_id.clone());
        if guard.shredded.contains(&scope) {
            return Err(CryptoError::SubjectCryptoShredded {
                tenant_id: tenant_id.to_string(),
                subject_id: subject_id.to_string(),
            });
        }
        if let Some(existing) = guard.keys.get(&scope) {
            return Ok(existing.clone());
        }
        let mut fresh = Zeroizing::new([0u8; 32]);
        OsRng.fill_bytes(&mut *fresh);
        guard.keys.insert(scope, fresh.clone());
        Ok(fresh)
    }

    pub fn encrypt_for_subject(
        &self,
        tenant_id: &TenantId,
        subject_id: &SubjectId,
        aad: &[u8],
        plaintext: &[u8],
    ) -> Result<EncryptedEnvelope, CryptoError> {
        let dek = self.get_or_create_dek(tenant_id, subject_id)?;
        let cipher = ChaCha20Poly1305::new(Key::from_slice(&*dek));
        let mut nonce_bytes = [0u8; 12];
        OsRng.fill_bytes(&mut nonce_bytes);
        let nonce = Nonce::from_slice(&nonce_bytes);
        let ciphertext = cipher
            .encrypt(
                nonce,
                Payload {
                    msg: plaintext,
                    aad,
                },
            )
            .map_err(|_| CryptoError::AeadFailure)?;
        let ciphertext_hash = Sha256Digest::compute(&ciphertext);
        Ok(EncryptedEnvelope {
            subject_id: subject_id.clone(),
            nonce_hex: hex::encode(nonce_bytes),
            ciphertext,
            ciphertext_hash,
        })
    }

    pub fn decrypt_for_subject(
        &self,
        tenant_id: &TenantId,
        envelope: &EncryptedEnvelope,
        aad: &[u8],
    ) -> Result<Vec<u8>, CryptoError> {
        if Sha256Digest::compute(&envelope.ciphertext) != envelope.ciphertext_hash {
            return Err(CryptoError::AeadFailure);
        }
        let dek = {
            let guard = self.inner.read().expect("keyring lock poisoned");
            let scope = (tenant_id.clone(), envelope.subject_id.clone());
            if guard.shredded.contains(&scope) {
                return Err(CryptoError::SubjectCryptoShredded {
                    tenant_id: tenant_id.to_string(),
                    subject_id: envelope.subject_id.to_string(),
                });
            }
            guard.keys.get(&scope).cloned().ok_or_else(|| {
                CryptoError::SubjectCryptoShredded {
                    tenant_id: tenant_id.to_string(),
                    subject_id: envelope.subject_id.to_string(),
                }
            })?
        };

        let nonce_vec = hex::decode(&envelope.nonce_hex)
            .map_err(|_| CryptoError::AeadFailure)?;
        if nonce_vec.len() != 12 {
            return Err(CryptoError::AeadFailure);
        }
        let cipher = ChaCha20Poly1305::new(Key::from_slice(&*dek));
        let nonce = Nonce::from_slice(&nonce_vec);
        cipher
            .decrypt(
                nonce,
                Payload {
                    msg: &envelope.ciphertext,
                    aad,
                },
            )
            .map_err(|_| CryptoError::AeadFailure)
    }

    /// Permanently destroys and zeroizes the DEK for `(tenant_id, subject_id)`.
    pub fn shred_subject(&self, tenant_id: &TenantId, subject_id: &SubjectId) -> ShredReceipt {
        let mut guard = self.inner.write().expect("keyring lock poisoned");
        let scope = (tenant_id.clone(), subject_id.clone());
        let key_was_present = if let Some(mut key) = guard.keys.remove(&scope) {
            key.zeroize();
            true
        } else {
            false
        };
        guard.shredded.insert(scope);
        ShredReceipt {
            tenant_id: tenant_id.clone(),
            subject_id: subject_id.clone(),
            shredded_at: Utc::now(),
            key_was_present,
        }
    }
}

// ---------------------------------------------------------------------------
// IETF RFC 6962 Domain-Separated Merkle Hash Tree
// ---------------------------------------------------------------------------

pub mod merkle {
    use basalt_core::Sha256Digest;
    use serde::{Deserialize, Serialize};

    pub const LEAF_DOMAIN_PREFIX: u8 = 0x00;
    pub const NODE_DOMAIN_PREFIX: u8 = 0x01;

    pub fn hash_leaf(canonical_bytes: &[u8]) -> Sha256Digest {
        Sha256Digest::compute_domain_separated(LEAF_DOMAIN_PREFIX, &[canonical_bytes])
    }

    pub fn hash_children(left: &Sha256Digest, right: &Sha256Digest) -> Sha256Digest {
        Sha256Digest::compute_domain_separated(
            NODE_DOMAIN_PREFIX,
            &[left.as_bytes(), right.as_bytes()],
        )
    }

    /// Largest power of two strictly less than `n` (for `n >= 2`), per RFC 6962 Section 2.1.
    fn largest_power_of_two_less_than(n: usize) -> usize {
        debug_assert!(n >= 2);
        let mut k = 1usize;
        while (k << 1) < n {
            k <<= 1;
        }
        k
    }

    /// Computes the RFC 6962 Merkle Tree Head (MTH) over a slice of leaf hashes.
    pub fn compute_root(leaves: &[Sha256Digest]) -> Sha256Digest {
        match leaves.len() {
            0 => Sha256Digest::compute(b""),
            1 => leaves[0],
            n => {
                let k = largest_power_of_two_less_than(n);
                let left = compute_root(&leaves[..k]);
                let right = compute_root(&leaves[k..]);
                hash_children(&left, &right)
            }
        }
    }

    #[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
    pub struct MerkleInclusionProof {
        pub leaf_index: usize,
        pub tree_size: usize,
        pub audit_path: Vec<Sha256Digest>,
    }

    /// Generates an RFC 6962 `PATH(m, D[n])` inclusion proof for `leaf_index` in `leaves`.
    pub fn generate_inclusion_proof(
        leaves: &[Sha256Digest],
        leaf_index: usize,
    ) -> Option<MerkleInclusionProof> {
        if leaf_index >= leaves.len() {
            return None;
        }
        fn build_path(m: usize, slice: &[Sha256Digest], out: &mut Vec<Sha256Digest>) {
            let n = slice.len();
            if n <= 1 {
                return;
            }
            let k = largest_power_of_two_less_than(n);
            if m < k {
                build_path(m, &slice[..k], out);
                out.push(compute_root(&slice[k..]));
            } else {
                build_path(m - k, &slice[k..], out);
                out.push(compute_root(&slice[..k]));
            }
        }

        let mut audit_path = Vec::new();
        build_path(leaf_index, leaves, &mut audit_path);
        Some(MerkleInclusionProof {
            leaf_index,
            tree_size: leaves.len(),
            audit_path,
        })
    }

    /// Verifies an RFC 6962 inclusion proof per RFC 9162 Section 2.1.3.2 exact algorithm.
    pub fn verify_inclusion_proof(
        leaf_hash: &Sha256Digest,
        expected_root: &Sha256Digest,
        proof: &MerkleInclusionProof,
    ) -> bool {
        if proof.leaf_index >= proof.tree_size || proof.tree_size == 0 {
            return false;
        }
        let mut fn_idx = proof.leaf_index;
        let mut sn = proof.tree_size - 1;
        let mut r = *leaf_hash;

        for sibling in &proof.audit_path {
            if sn == 0 {
                return false;
            }
            if (fn_idx & 1) == 1 || fn_idx == sn {
                r = hash_children(sibling, &r);
                while (fn_idx & 1) == 0 && fn_idx != 0 {
                    fn_idx >>= 1;
                    sn >>= 1;
                }
            } else {
                r = hash_children(&r, sibling);
            }
            fn_idx >>= 1;
            sn >>= 1;
        }
        sn == 0 && &r == expected_root
    }

    #[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
    pub struct MerkleConsistencyProof {
        pub first_size: usize,
        pub second_size: usize,
        pub proof_nodes: Vec<Sha256Digest>,
    }

    /// Generates an RFC 6962 `PROOF(m, D[n])` consistency proof showing `leaves[..first_size]`
    /// is an unmodified prefix of `leaves[..second_size]`.
    pub fn generate_consistency_proof(
        leaves: &[Sha256Digest],
        first_size: usize,
    ) -> Option<MerkleConsistencyProof> {
        let second_size = leaves.len();
        if first_size == 0 || first_size > second_size {
            return None;
        }
        fn subproof(
            m: usize,
            slice: &[Sha256Digest],
            b: bool,
            out: &mut Vec<Sha256Digest>,
        ) {
            let n = slice.len();
            if m == n {
                if !b {
                    out.push(compute_root(slice));
                }
                return;
            }
            let k = largest_power_of_two_less_than(n);
            if m <= k {
                subproof(m, &slice[..k], b, out);
                out.push(compute_root(&slice[k..]));
            } else {
                subproof(m - k, &slice[k..], false, out);
                out.push(compute_root(&slice[..k]));
            }
        }

        let mut proof_nodes = Vec::new();
        subproof(first_size, leaves, true, &mut proof_nodes);
        Some(MerkleConsistencyProof {
            first_size,
            second_size,
            proof_nodes,
        })
    }

    /// Verifies an RFC 6962 / RFC 9162 Section 2.1.4.2 consistency proof.
    pub fn verify_consistency_proof(
        first_root: &Sha256Digest,
        second_root: &Sha256Digest,
        proof: &MerkleConsistencyProof,
    ) -> bool {
        if proof.first_size == 0 || proof.first_size > proof.second_size {
            return false;
        }
        if proof.first_size == proof.second_size {
            return proof.proof_nodes.is_empty() && first_root == second_root;
        }
        if proof.proof_nodes.is_empty() {
            return false;
        }

        let mut fn_idx = proof.first_size - 1;
        let mut sn = proof.second_size - 1;
        while (fn_idx & 1) == 1 {
            fn_idx >>= 1;
            sn >>= 1;
        }

        let mut iter = proof.proof_nodes.iter();
        let (mut fr, mut sr) = if fn_idx != 0 {
            let Some(first_node) = iter.next() else {
                return false;
            };
            (*first_node, *first_node)
        } else {
            (*first_root, *first_root)
        };

        for c in iter {
            if sn == 0 {
                return false;
            }
            if (fn_idx & 1) == 1 || fn_idx == sn {
                fr = hash_children(c, &fr);
                sr = hash_children(c, &sr);
                while (fn_idx & 1) == 0 && fn_idx != 0 {
                    fn_idx >>= 1;
                    sn >>= 1;
                }
            } else {
                sr = hash_children(&sr, c);
            }
            fn_idx >>= 1;
            sn >>= 1;
        }

        sn == 0 && &fr == first_root && &sr == second_root
    }
}

// ---------------------------------------------------------------------------
// Tamper-Evident Append-Only Signed Audit Ledger
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AuditAction {
    EvidenceIngested,
    EvidenceTombstoned,
    MemoryWriteEvaluated,
    MemoryRecordCommitted,
    MemoryRecordPromoted,
    MemoryConflictDetected,
    MemoryRetrieved,
    OutputVerified,
    SubjectCryptoShredded,
    IndexGenerationSwapped,
    CheckpointVerified,
}

/// PII-free structured audit event committed as a Merkle leaf.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AuditEvent {
    pub event_id: String,
    pub sequence: u64,
    pub timestamp: DateTime<Utc>,
    pub tenant_id: TenantId,
    pub actor_id: PrincipalId,
    pub action: AuditAction,
    pub target_id: String,
    pub decision: String,
    pub artifact_hash: Option<Sha256Digest>,
    pub prev_leaf_hash: Sha256Digest,
}

impl AuditEvent {
    pub fn compute_leaf_hash(&self) -> Result<Sha256Digest, CryptoError> {
        let jcs_bytes = jcs::canonical_bytes(self)?;
        Ok(merkle::hash_leaf(&jcs_bytes))
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SignedTreeHead {
    pub tree_size: usize,
    pub timestamp: DateTime<Utc>,
    pub root_hash: Sha256Digest,
    pub signer_public_key_hex: String,
    pub signature_hex: String,
}

impl SignedTreeHead {
    fn signing_view(&self) -> impl Serialize + '_ {
        #[derive(Serialize)]
        struct View<'a> {
            tree_size: usize,
            timestamp: DateTime<Utc>,
            root_hash: &'a Sha256Digest,
        }
        View {
            tree_size: self.tree_size,
            timestamp: self.timestamp,
            root_hash: &self.root_hash,
        }
    }

    pub fn verify(&self) -> Result<(), CryptoError> {
        verify_jcs_signature(
            &self.signer_public_key_hex,
            &self.signing_view(),
            &self.signature_hex,
        )
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct PersistedAuditLine {
    event: AuditEvent,
    leaf_hash: Sha256Digest,
}

struct LedgerState {
    events: Vec<AuditEvent>,
    leaf_hashes: Vec<Sha256Digest>,
    log_path: Option<PathBuf>,
}

/// Thread-safe append-only Merkle + hash-chained Audit Ledger with optional `fsync` file persistence.
pub struct AuditLedger {
    signer: SigningKeyPair,
    state: RwLock<LedgerState>,
}

impl AuditLedger {
    pub fn new_in_memory(signer: SigningKeyPair) -> Self {
        Self {
            signer,
            state: RwLock::new(LedgerState {
                events: Vec::new(),
                leaf_hashes: Vec::new(),
                log_path: None,
            }),
        }
    }

    /// Opens or creates an `fsync`-durable append-only audit log file, verifying every hash-chained
    /// event and Merkle leaf on load.
    pub fn open_durable(path: impl AsRef<Path>, signer: SigningKeyPair) -> Result<Self, CryptoError> {
        let log_path = path.as_ref().to_path_buf();
        if let Some(parent) = log_path.parent() {
            fs::create_dir_all(parent)?;
        }

        let mut events = Vec::new();
        let mut leaf_hashes = Vec::new();
        let mut expected_prev = Sha256Digest::ZERO;

        if log_path.exists() {
            let file = File::open(&log_path)?;
            let reader = BufReader::new(file);
            for (idx, line_res) in reader.lines().enumerate() {
                let line = line_res?;
                if line.trim().is_empty() {
                    continue;
                }
                let parsed: PersistedAuditLine = serde_json::from_str(&line).map_err(|e| {
                    CryptoError::AuditIntegrityViolation(format!(
                        "corrupted JSON at line {}: {e}",
                        idx + 1
                    ))
                })?;
                if parsed.event.sequence != idx as u64 {
                    return Err(CryptoError::AuditIntegrityViolation(format!(
                        "sequence gap or reorder at line {}: expected {}, got {}",
                        idx + 1,
                        idx,
                        parsed.event.sequence
                    )));
                }
                if parsed.event.prev_leaf_hash != expected_prev {
                    return Err(CryptoError::AuditIntegrityViolation(format!(
                        "broken hash chain at sequence {}",
                        parsed.event.sequence
                    )));
                }
                let recomputed = parsed.event.compute_leaf_hash()?;
                if recomputed != parsed.leaf_hash {
                    return Err(CryptoError::AuditIntegrityViolation(format!(
                        "leaf hash tamper detected at sequence {}",
                        parsed.event.sequence
                    )));
                }
                expected_prev = recomputed;
                events.push(parsed.event);
                leaf_hashes.push(recomputed);
            }
        }

        Ok(Self {
            signer,
            state: RwLock::new(LedgerState {
                events,
                leaf_hashes,
                log_path: Some(log_path),
            }),
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn append(
        &self,
        tenant_id: TenantId,
        actor_id: PrincipalId,
        action: AuditAction,
        target_id: impl Into<String>,
        decision: impl Into<String>,
        artifact_hash: Option<Sha256Digest>,
    ) -> Result<(AuditEvent, Sha256Digest), CryptoError> {
        let mut guard = self.state.write().expect("audit lock poisoned");
        let sequence = guard.events.len() as u64;
        let prev_leaf_hash = guard
            .leaf_hashes
            .last()
            .copied()
            .unwrap_or(Sha256Digest::ZERO);

        let event = AuditEvent {
            event_id: format!("aud_{}", Uuid::new_v4().simple()),
            sequence,
            timestamp: Utc::now(),
            tenant_id,
            actor_id,
            action,
            target_id: target_id.into(),
            decision: decision.into(),
            artifact_hash,
            prev_leaf_hash,
        };
        let leaf_hash = event.compute_leaf_hash()?;

        if let Some(path) = &guard.log_path {
            let line = serde_json::to_string(&PersistedAuditLine {
                event: event.clone(),
                leaf_hash,
            })
            .map_err(|e| CryptoError::AuditIntegrityViolation(e.to_string()))?;
            let mut file = OpenOptions::new().create(true).append(true).open(path)?;
            file.write_all(line.as_bytes())?;
            file.write_all(b"\n")?;
            file.sync_all()?;
        }

        guard.events.push(event.clone());
        guard.leaf_hashes.push(leaf_hash);
        Ok((event, leaf_hash))
    }

    pub fn len(&self) -> usize {
        self.state.read().expect("audit lock poisoned").events.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn current_root(&self) -> Sha256Digest {
        let guard = self.state.read().expect("audit lock poisoned");
        merkle::compute_root(&guard.leaf_hashes)
    }

    pub fn signed_tree_head(&self) -> Result<SignedTreeHead, CryptoError> {
        let (tree_size, root_hash) = {
            let guard = self.state.read().expect("audit lock poisoned");
            (guard.leaf_hashes.len(), merkle::compute_root(&guard.leaf_hashes))
        };
        let timestamp = Utc::now();

        #[derive(Serialize)]
        struct View<'a> {
            tree_size: usize,
            timestamp: DateTime<Utc>,
            root_hash: &'a Sha256Digest,
        }

        let signature_hex = self.signer.sign_jcs(&View {
            tree_size,
            timestamp,
            root_hash: &root_hash,
        })?;
        Ok(SignedTreeHead {
            tree_size,
            timestamp,
            root_hash,
            signer_public_key_hex: self.signer.public_key_hex(),
            signature_hex,
        })
    }

    pub fn inclusion_proof(&self, sequence: usize) -> Option<merkle::MerkleInclusionProof> {
        let guard = self.state.read().expect("audit lock poisoned");
        merkle::generate_inclusion_proof(&guard.leaf_hashes, sequence)
    }

    pub fn consistency_proof(&self, first_size: usize) -> Option<merkle::MerkleConsistencyProof> {
        let guard = self.state.read().expect("audit lock poisoned");
        merkle::generate_consistency_proof(&guard.leaf_hashes, first_size)
    }

    pub fn events_for_tenant(&self, tenant_id: &TenantId) -> Vec<AuditEvent> {
        let guard = self.state.read().expect("audit lock poisoned");
        guard
            .events
            .iter()
            .filter(|e| &e.tenant_id == tenant_id)
            .cloned()
            .collect()
    }

    /// Re-verifies every hash chain link and Merkle leaf in memory.
    pub fn verify_full_chain(&self) -> Result<Sha256Digest, CryptoError> {
        let guard = self.state.read().expect("audit lock poisoned");
        let mut expected_prev = Sha256Digest::ZERO;
        for (idx, (ev, stored_leaf)) in guard
            .events
            .iter()
            .zip(guard.leaf_hashes.iter())
            .enumerate()
        {
            if ev.sequence != idx as u64 {
                return Err(CryptoError::AuditIntegrityViolation(
                    "sequence mismatch".to_string(),
                ));
            }
            if ev.prev_leaf_hash != expected_prev {
                return Err(CryptoError::AuditIntegrityViolation(
                    "broken prev_leaf_hash chain".to_string(),
                ));
            }
            let computed = ev.compute_leaf_hash()?;
            if &computed != stored_leaf {
                return Err(CryptoError::AuditIntegrityViolation(
                    "leaf hash mismatch".to_string(),
                ));
            }
            expected_prev = computed;
        }
        Ok(merkle::compute_root(&guard.leaf_hashes))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn merkle_inclusion_and_consistency_proofs_hold_for_arbitrary_sizes() {
        let leaves: Vec<Sha256Digest> = (0..13u32)
            .map(|i| merkle::hash_leaf(format!("event-{i}").as_bytes()))
            .collect();
        let full_root = merkle::compute_root(&leaves);

        for idx in 0..leaves.len() {
            let proof = merkle::generate_inclusion_proof(&leaves, idx).unwrap();
            assert!(merkle::verify_inclusion_proof(&leaves[idx], &full_root, &proof));
            // Tampered leaf must fail
            let fake_leaf = merkle::hash_leaf(b"tampered");
            assert!(!merkle::verify_inclusion_proof(&fake_leaf, &full_root, &proof));
        }

        for prefix_len in 1..=leaves.len() {
            let old_root = merkle::compute_root(&leaves[..prefix_len]);
            let cproof = merkle::generate_consistency_proof(&leaves, prefix_len).unwrap();
            assert!(merkle::verify_consistency_proof(&old_root, &full_root, &cproof));
        }
    }

    #[test]
    fn crypto_shredding_purges_subject_while_audit_tree_stays_valid() {
        let keyring = SubjectKeyRing::new();
        let ledger = AuditLedger::new_in_memory(SigningKeyPair::from_seed([7u8; 32]));
        let tenant = TenantId::new("acme").unwrap();
        let actor = PrincipalId::new("ingestor-1").unwrap();
        let subject = SubjectId::new("user-42").unwrap();

        let env = keyring
            .encrypt_for_subject(&tenant, &subject, b"ev_1", b"sensitive medical note")
            .unwrap();
        let (_, _) = ledger
            .append(
                tenant.clone(),
                actor.clone(),
                AuditAction::EvidenceIngested,
                "ev_1",
                "encrypted_stored",
                Some(env.ciphertext_hash),
            )
            .unwrap();
        let sth_before = ledger.signed_tree_head().unwrap();
        sth_before.verify().unwrap();

        assert_eq!(
            keyring.decrypt_for_subject(&tenant, &env, b"ev_1").unwrap(),
            b"sensitive medical note"
        );

        let receipt = keyring.shred_subject(&tenant, &subject);
        assert!(receipt.key_was_present);
        assert!(matches!(
            keyring.decrypt_for_subject(&tenant, &env, b"ev_1"),
            Err(CryptoError::SubjectCryptoShredded { .. })
        ));

        ledger
            .append(
                tenant,
                actor,
                AuditAction::SubjectCryptoShredded,
                subject.as_str(),
                "purged_nist_800_88",
                None,
            )
            .unwrap();
        let sth_after = ledger.signed_tree_head().unwrap();
        sth_after.verify().unwrap();
        let cproof = ledger.consistency_proof(1).unwrap();
        assert!(merkle::verify_consistency_proof(
            &sth_before.root_hash,
            &sth_after.root_hash,
            &cproof
        ));
    }
}
