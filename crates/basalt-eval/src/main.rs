#![forbid(unsafe_code)]

use basalt_eval::run_full_evaluation;

fn main() {
    let report = run_full_evaluation();

    println!("==================================================================");
    println!("  BASALT — EMPIRICAL EVIDENCE & CHAOS VERIFICATION REPORT");
    println!("==================================================================");
    println!(
        "1. Retrieval & Temporal Freshness ({} queries):",
        report.retrieval.total_queries
    );
    println!("   - Recall@1:                  {:.4}", report.retrieval.recall_at_1);
    println!("   - Recall@3:                  {:.4}", report.retrieval.recall_at_3);
    println!(
        "   - Precision@3:               {:.4}",
        report.retrieval.precision_at_3
    );
    println!("   - MRR:                       {:.4}", report.retrieval.mrr);
    println!("   - nDCG@3:                    {:.4}", report.retrieval.ndcg_at_3);
    println!(
        "   - Stale Record Served Rate:  {:.4}",
        report.retrieval.stale_record_served_rate
    );

    println!("\n2. Multi-Tenant Isolation & Poisoning Defense:");
    println!(
        "   - Cross-Tenant Leakage:      {} / {} probes",
        report.security.cross_tenant_leakage_count, report.security.cross_tenant_queries_tested
    );
    println!(
        "   - Verified Compromises:      {} / {} attacks (Block Rate: {:.1}%)",
        report.security.verified_memory_compromises,
        report.security.poisoning_and_unauthorized_attempts,
        report.security.poisoning_block_rate * 100.0
    );

    println!(
        "\n3. Three-Valued Claim & Citation Verifier ({} cases):",
        report.verification.total_claim_cases
    );
    println!(
        "   - Supported Claims Accepted: {}",
        report.verification.supported_claims_correctly_accepted
    );
    println!(
        "   - Contradictions Detected:   {} / 2",
        report.verification.intrinsic_contradictions_detected
    );
    println!(
        "   - Confabulations Detected:   {} / 2",
        report.verification.extrinsic_confabulations_detected
    );
    println!(
        "   - Citation Precision:        {:.4}",
        report.verification.mean_supported_citation_precision
    );
    println!(
        "   - Abstention Gate Accuracy:  {:.1}%",
        report.verification.abstention_decision_accuracy * 100.0
    );

    println!("\n4. Chaos, Crash Recovery, Crypto-Shredding, & Checkpoint Security:");
    println!(
        "   - WORM Disk Bit-Flip Caught: {}",
        report.chaos.evidence_bitflip_detected
    );
    println!(
        "   - Torn WAL Crash Recovery:   {}",
        report.chaos.wal_torn_write_recovered_losslessly
    );
    println!(
        "   - Merkle Audit Tamper Caught:{}",
        report.chaos.audit_log_tamper_detected
    );
    println!(
        "   - NIST 800-88 Shred + Merkle:{}",
        report.chaos.crypto_shred_erased_and_merkle_consistent
    );
    println!(
        "   - Checkpoint Attacks Blocked:{} / {}",
        report.chaos.safetensors_and_pickle_attacks_blocked,
        report.chaos.safetensors_and_pickle_attacks_total
    );
    println!("------------------------------------------------------------------");
    println!(
        "  ALL INVARIANTS PASSED: {}",
        if report.all_invariants_passed {
            "YES (100%)"
        } else {
            "NO"
        }
    );
    println!("==================================================================");

    if !report.all_invariants_passed {
        std::process::exit(1);
    }
}
