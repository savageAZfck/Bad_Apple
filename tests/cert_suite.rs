//! Air-gap certification self-test suite.
//!
//! The implementation lives in `src/cert.rs`; this file is a thin integration
//! wrapper so the suite runs as part of `cargo test --test cert_suite`.
//!
//! Checks that inspect a live installation (daemon sockets, ledger, sovereign
//! checkpoint) are skipped here unless `BADAPPLE_CERT_LIVE=1` is set, because
//! a CI checkout has no installed daemons or state under `/var/lib/bad_apple`.
//! `badapple cert` always runs the full suite.

/// Checks that require a live installed daemon and state directory.
const LIVE_INSTALL_CHECKS: &[&str] = &[
    "unix_sockets_present",
    "ledger_redacts_secrets",
    "ledger_hash_chain_is_valid",
    "sovereign_checkpoint_is_fresh",
];

#[test]
fn air_gap_cert_suite() {
    let live = std::env::var("BADAPPLE_CERT_LIVE").is_ok_and(|v| v == "1");
    let results = bad_apple::cert::run();
    let mut failed = Vec::new();
    for r in &results {
        if !live && LIVE_INSTALL_CHECKS.contains(&r.name) {
            eprintln!(
                "[cert] SKIP: {} (requires a live install; set BADAPPLE_CERT_LIVE=1)",
                r.name
            );
            continue;
        }
        eprintln!(
            "[cert] {}: {}",
            if r.passed { "PASS" } else { "FAIL" },
            r.name
        );
        if !r.passed {
            failed.push(format!("{}: {}", r.name, r.message));
        }
    }
    assert!(
        failed.is_empty(),
        "cert suite failed:\n{}",
        failed.join("\n")
    );
}
