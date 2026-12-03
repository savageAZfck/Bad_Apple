# Verifiable sovereignty: proving Bad Apple's audit trail, not just asserting it

Bad Apple's audit ledger is built so you do not have to trust its logs. The
implementation described here exists in the source; the canonical paths and
commands are in [../SOURCE_OF_TRUTH.md](../SOURCE_OF_TRUTH.md).

## The three layers

1. **Hash-chained ledger** (`BadAppleAuditLedger` in
   `src/platform/apple_desktop/BadAppleSecurity.swift`). Every query, tool
   call, cache hit, and response is appended to
   `/var/lib/bad_apple/ledger.jsonl`. Each entry's `hash` covers
   `{ts, type, data, prev_hash}` (`:105-135`), so editing or deleting an entry
   breaks every hash after it.

   **Limitation:** a hash chain alone only proves *internal consistency*. An
   attacker with write access to the ledger file (root, or a compromised
   daemon) can rewrite history *and* recompute every downstream hash, and the
   chain will look valid. Hash chains protect against sloppy tampering, not a
   determined attacker with file access.

2. **Signed checkpoint.** `badapple-sovereign` re-verifies the primary chain
   and writes an independent HMAC-SHA256–chained copy at
   `/var/lib/bad_apple/ledger.sovereign.jsonl`. It then signs checkpoints for
   both chains through the identity agent (Secure Enclave):

   - `/var/lib/bad_apple/ledger_checkpoint.json` — source tip + Merkle root
   - `/var/lib/bad_apple/ledger.sovereign.checkpoint.json` — sovereign tip +
     Merkle root

   The `com.badapple.checkpoint` LaunchAgent runs it daily. `badapple cert`
   fails if the sovereign checkpoint is missing or older than 36 hours
   (`coyote/cert.cy:331-371`).

   This closes the gap above: forging a new checkpoint after rewriting the
   chain requires the actual Secure Enclave private key material, which cannot
   be extracted from the hardware. A checkpoint is a snapshot: it vouches for
   the chain *up to that point*.

3. **Public export.** `badapple export-proof [dir]` writes a self-contained
   bundle containing the sovereign ledger, its signed checkpoint, and
   verification instructions (`src/bin/badapple.rs:2191-2324`). The sealed
   segments verify without any key material using the published
   [`sovereign_ledger`](https://crates.io/crates/sovereign_ledger) crate.

   `badapple receipts` prints a proof card (attested-action count, organism
   age, chain tip, sovereign seal, watchdog phase, identity)
   (`badapple.rs:2110-2190`).

## What this setup can and cannot prove

**Can prove:**
- The ledger content has not been edited since it was written (hash chain).
- A specific chain state existed, byte-for-byte, at a specific time, and was
  attested by a specific device's hardware identity key (checkpoint).
- Any attempt to rewrite history *and* re-sign a new checkpoint requires
  physical access to that device's Secure Enclave, not just its files.

**Cannot prove:**
- That the *content* of a logged entry reflects ground truth about the OS —
  the ledger records what Bad Apple's own code reported doing.
- Anything about entries added after the checkpoint you are checking against.
  Sign a new one periodically.
- Anything if the genesis point itself was chosen by an adversary — the chain
  is only as trustworthy as when you first captured a checkpoint.

## Practical usage

```bash
# Re-verify the primary chain and write the sealed sovereign copy + checkpoints
badapple-sovereign

# Re-verify + re-sign only
badapple-sovereign --checkpoint

# Print the proof card
badapple receipts

# Export a self-contained verification bundle
badapple export-proof ./proof-bundle

# Run the 21-check certification suite
badapple cert

# Walk the primary chain locally
badapple --doctor
```

There is **no** shipped `target/release/verify-ledger` binary and no
`badapple audit` subcommand. Earlier versions of this document described both
as "coming soon"; neither is a dispatch arm in `src/bin/badapple.rs:131-430`.
Use `badapple-sovereign` / `export-proof` / `receipts` instead.

## Comparison

Other local-agent projects describe signed audit trails, but the receipts are
generally verifiable only by trusting the tool's own runtime. Bad Apple's
sovereign chain and checkpoint are designed to be checked by a party who
trusts nothing about Bad Apple except elliptic-curve arithmetic and the
device's public key.
