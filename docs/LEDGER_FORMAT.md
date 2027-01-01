# Bad Apple Audit Ledger Format

The primary audit ledger (`/var/lib/bad_apple/ledger.jsonl`) is the runtime's own attestation of everything it did. It is hash-chained, secret-redacted, and keyed with HMAC-SHA256 when a SLICKS key exists (plain SHA-256 otherwise), then re-verified independently by `badapple-sovereign` (which writes a second, sealed chain using the public `sovereign_ledger` crate — see its SPEC.md for the sovereign-chain format).

## Record structure

One JSON object per line. Fields:

| field | type | meaning |
|---|---|---|
| `ts` | string | ISO-8601 timestamp |
| `type` | string | event type: `query`, `response`, `tool_call`, `tool_result`, `approval`, `cache_hit`, `error`, `control`, etc. |
| `data` | object | event-specific data (redacted before write; includes `persona` and `policy_hash`) |
| `prev_hash` | hex | previous entry's `hash`, or the genesis hash for the first entry |
| `hash` | hex | HMAC-SHA256 of the canonical body (keyed by SLICKS key), or SHA-256 if no key |

The daemon attests meta commands as `meta_command` events, but not the menu
bar's read-only status polls (`runtime status`, `health status`, `bad apple
status`). The ledger tail shown to the model also skips those polls.

## Chain construction

```
body = canonical_json(ts, type, redacted_data, prev_hash)
hash = HMAC-SHA256(slicks_key, body)   # when a SLICKS key exists
     = SHA-256(body)                   # otherwise
```

- The first entry's `prev_hash` is `SHA-256("bad-apple-genesis-v1")`
- `canonical_json` sorts keys and uses UTF-8, matching the Python ledger format
- Any mismatch in `prev_hash` or recomputed `hash` fails verification — the verifier does not skip or reorder

## Redaction (before write)

Secrets are removed from `payload` before hashing — so the chain never contains the secret it redacts:

- private key blocks, `sk-`-style API keys, `AKIA`-style access keys
- emails, phone numbers, SSNs
- long high-entropy tokens

Redaction is a one-way transform: the ledger records *that* a secret was present (`[REDACTED]`), never the secret. `badapple cert` includes a check that scans the ledger for known secret patterns and fails if any survive.

## Verification

```bash
badapple --doctor                # walks the chain and checks linkage/hashes
badapple cert                    # certification includes a ledger redaction check
badapple-sovereign               # re-verifies every entry into the sovereign copy
badapple tribrain verify-ledger --tail 2   # verify a ledger tail
```

The verifier recomputes each preimage from the record's fields and compares `hash` and `mac`; it does not trust the stored values. A record that parses but recomputes differently fails.

## What the chain proves — and doesn't

**Proves:** the recorded history is internally consistent and was written under the ledger key; any modification, deletion, reorder, or insertion after the fact breaks the chain detectably.

**Does not prove:** that the recorded events are *true* (the writer could record a lie — the chain attests consistency, not honesty); that all copies survive (same-machine deletion destroys them — off-box checkpoints are the mitigating layer); or that two viewers saw the same history (equivocation — witnessing is the acknowledged frontier, tracked in THREAT_MODEL.md).
