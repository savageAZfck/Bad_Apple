# Bad Apple Audit Ledger Format

This document describes the ledger that the runtime actually writes. It is
derived from `src/platform/apple_desktop/BadAppleSecurity.swift`, which is the
authoritative implementation. If this document and the code disagree, the
code wins.

The primary audit ledger lives at `/var/lib/bad_apple/ledger.jsonl`
(`BadAppleSecurity.swift:31`). It is append-only, hash-chained,
HMAC-authenticated (when a SLICKS key exists), and secret-redacted before
write. `badapple-sovereign` re-verifies it into a second, independently sealed
chain (`ledger.sovereign.jsonl`).

## Record structure

One JSON object per line. The fields are exactly:

| Field | Type | Meaning | Source |
|---|---|---|---|
| `ts` | string | ISO-8601 timestamp, e.g. `2026-12-03T12:00:00Z` | `BadAppleSecurity.swift:103` |
| `type` | string | event type, e.g. `query`, `response`, `tool_call`, `control` | `:108` |
| `data` | object | event payload, redacted before hashing | `:94-102` |
| `prev_hash` | string | previous record's `hash`; `""` for the first record | `:110` |
| `hash` | string | HMAC-SHA256 (key present) or SHA-256 (no key) over the canonical body | `:118-124` |

There is **no** `seq`, `kind`, `actor`, `payload`, or `mac` field in the
current format. Older readers sometimes look for those names; the verifier
does not.

`data` additionally carries:

- `persona` — the persona active when the event was written (`:96-97`)
- `policy_hash` — SHA-256 of `policy.yaml` at write time, or `"builtin"`
- provenance fields merged by `extraContextProvider` (`:67-71`, `:98-100`)

These live inside `data`, so the four-field hash body stays byte-compatible
with the historical Python format.

## Chain construction

```
body     = canonical_json({ ts, type, data, prev_hash })
hash     = HMAC-SHA256(slicks_key, body)   # if the key exists
         = SHA-256(body)                   # otherwise
line     = canonical_json({ ts, type, data, prev_hash, hash })
genesis  = SHA-256("bad-apple-genesis-v1")
```

Source: `BadAppleSecurity.swift:34`, `:105-135`, `:187-189`.

Rules:

- The first record has `prev_hash = ""` and is linked to the genesis hash.
- `prev_hash` must equal the previous record's `hash` (`:176-180`).
- Canonical JSON is sorted-key, UTF-8, no extra whitespace
  (`:204-213`). This matches Python's
  `json.dumps(data, sort_keys=True, ensure_ascii=True, default=str)`.
- A gap, edit, reorder, insert, or MAC failure fails verification. The
  verifier does not skip or reorder (`:140-182`).

## Redaction (before write)

`redact(sanitize(data))` runs before the body is serialized
(`BadAppleSecurity.swift:94`). The replacement markers are:

`[REDACTED_KEY]`, `[REDACTED_HASH]`, `[REDACTED_EMAIL]`, `[REDACTED_SSN]`,
`[REDACTED_PHONE]`, `[REDACTED_BEARER]`, `[REDACTED_TOKEN]`
(`:38-44`).

Redaction is one-way: the ledger records that a secret was present, never the
secret itself. `badapple cert` includes `ledger_redacts_secrets`
(`coyote/cert.cy:153`), which scans for survivable secret patterns.

## Verification

```bash
badapple --doctor          # walks the chain, checks hashes and linkage
badapple cert              # includes ledger_chain + ledger_redacts_secrets
badapple-sovereign         # re-verifies every entry into the sovereign copy
badapple export-proof      # bundles the sovereign chain + checkpoint
```

The verifier recomputes each body from the stored fields and compares the
result with the stored `hash`; it never trusts the stored value
(`BadAppleSecurity.swift:153-175`).

Note: the Rust `src/cert.rs` implementation and the Coyote `coyote/cert.cy`
implementation both contain a ledger check, but only the Coyote path runs under
the default `coyote-sys` feature (`src/bin/badapple.rs:2043-2049`).

## What the chain proves — and does not

**Proves:** the recorded history is internally consistent and was written
under the ledger key. Any modification, deletion, reorder, or insertion after
the fact breaks the chain detectably.

**Does not prove:** that the recorded events are true (the writer can record a
lie — the chain attests consistency, not honesty); that all copies survive
(same-machine deletion destroys them; off-box checkpoints are the mitigating
layer); or that two viewers saw the same history (equivocation — witnessing is
the acknowledged frontier in `THREAT_MODEL.md`).
