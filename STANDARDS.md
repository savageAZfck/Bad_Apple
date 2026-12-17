# Bad Apple — Bare-Metal AI OS Standards

This document defines the public interfaces and formats of the Bad Apple bare-metal AGI operating system. Implementations that follow this standard can interoperate with Bad Apple and with each other.

---

## 1. SLICKS — Secure Local Identity & Key Exchange

SLICKS is the local authentication protocol. It ensures that only code running on the same device can talk to the Bad Apple daemon.

### 1.1 Identity

- **SLICKS v1** uses a shared secret (at least 128 bits) stored at `/var/lib/bad_apple/slicks.key` (or `BADAPPLE_SLICKS_KEY_PATH`).
- **SLICKS v2** uses a per-device P-256 key pair in the Secure Enclave via the identity agent; the daemon public key is pinned through a TOFU trust store at `/var/lib/bad_apple/keys/daemon.pub`.
- The client proves possession of the shared secret (v1 HMAC) or its P-256 key (v2 ECDSA) in the challenge-response handshake.

### 1.2 Handshake (one-shot per connection)

```json
{
  "type": "hello",
  "version": 1,
  "timestamp_ms": 1724371200000,
  "client_nonce": "<32 random bytes, 64 hex chars>"
}
```

The daemon responds with a `challenge` frame containing `server_nonce` and an HMAC-SHA256 `proof`; the client sends an `execute` frame with `max_new_tokens`, `SHA256(prompt)`, and its HMAC proof. SLICKS v2 uses the same flow with `version: 2`, a `client_pubkey`, and ECDSA P-256 signatures (see `docs/SLICKS_PROTOCOL.md`).

### 1.3 Transport

- Frames are newline-delimited JSON over a Unix domain socket, max 1 MiB per frame.
- Socket paths: `/var/run/badapple/substrate.sock` (gatekeeper) and `/var/run/badapple/substrate_mlx.sock` (MLX daemon), mode 0o660.
- The shipped default has no TCP listeners; WAN/P2P/mesh listeners exist only under opt-in switches and are outside the certified default posture.

---

## 2. Local Agent Protocol (LAP)

LAP is a minimal JSON-RPC protocol that lets other local apps use Bad Apple as a cognitive service.

### 2.1 Transport

Same as SLICKS: Unix socket, length-prefixed JSON lines. Every request must include a request ID and a SLICKS handshake must precede method calls.

### 2.2 Request envelope

```json
{
  "id": "req-1",
  "method": "inference",
  "params": {
    "prompt": "what is the capital of France?",
    "max_new_tokens": 240,
    "persona": "default",
    "voice": false,
    "stream": false
  }
}
```

### 2.3 Response envelope

```json
{
  "id": "req-1",
  "type": "response",
  "text": "Paris, babe.",
  "metrics": {
    "tokens": 4,
    "decode_tps": 18.5,
    "peak_memory_gb": 6.2
  }
}
```

### 2.4 Core methods

| Method | Description |
|---|---|
| `inference` | Run a single-turn inference. |
| `inference_stream` | Stream token/sentence chunks. |
| `invoke_tool` | Call a local tool directly. |
| `discover_tools` | Return the list of available tools and their schemas. |
| `query_memory` | Query the local knowledge/memory index. |
| `set_workspace` | Set the active project directory. |
| `switch_persona` | Change the active persona. |
| `propose_approve` | Propose a destructive tool and return the proposal ID. |
| `approve` | Approve a previously proposed tool. |
| `audit_tail` | Return the last N ledger entries. |

### 2.5 Streaming

For `inference_stream`, each chunk is a frame:

```json
{"id": "req-2", "type": "token", "text": "Paris, "}
{"id": "req-2", "type": "token", "text": "babe. "}
{"id": "req-2", "type": "done", "text": "Paris, babe.", "metrics": {...}}
```

---

## 3. Policy Schema (`policy.yaml`)

The policy file is the declarative cage. It is human-editable and enforced by the OS.

### 3.1 Top-level fields

```yaml
policy_version: "1.0"
autopilot: false
defaults:
  allowed: true
  require_approval: true
tools:
  <tool_name>:
    allowed: true | false
    require_approval: true | false
    <tool-specific rules>
```

### 3.2 Common tool rules

| Rule | Type | Meaning |
|---|---|---|
| `allowed` | bool | Whether the tool may be used at all. |
| `require_approval` | bool | Whether the tool requires a human approve step. |
| `allowed_paths` | list | Paths the tool may read/write under. Empty means unrestricted. |
| `denied_patterns` | list | Substrings that cause immediate denial. |

### 3.3 Tool-specific rules

- `run_shell`: `allowed_commands`, `denied_patterns`, `max_timeout`
- `run_applescript`: `allowed_apps`, `denied_patterns`, `max_timeout`
- `write_file`: `notes_dir`, `denied_patterns`
- `index_documents`: `allowed_paths`
- `read_file`: `max_size`

---

## 4. Audit Ledger Format

The ledger is a JSON-Lines file where every line is an entry and every entry is hash-chained.

### 4.1 Entry format

```json
{
  "ts": "2026-08-22T23:00:00Z",
  "type": "tool_call",
  "data": {"tool": "write_file", "args": {"filename": "note.txt"}},
  "prev_hash": "hash-of-previous-entry",
  "hash": "keyed-hmac-or-sha256-of-this-entry"
}
```

### 4.2 Hash computation

```text
body = canonical_json({
    "ts": entry.ts,
    "type": entry.type,
    "data": redacted(entry.data),
    "prev_hash": entry.prev_hash,
})
entry.hash = HMAC-SHA256(slicks_key, body).to_hex()   # if a SLICKS key exists
            = SHA256(body).to_hex()                    # otherwise
```

Canonical JSON uses sorted keys and UTF-8. Secrets and PII are redacted before hashing.

### 4.3 Genesis

The first entry's `prev_hash` is the SHA-256 of the genesis string `bad-apple-genesis-v1`.

---

## 5. Persona Pack Format (`personas.json`)

A persona pack is a JSON object where each key is a persona name.

### 5.1 Persona object

```json
{
  "name": "Wicket",
  "description": "A quick-witted London AI.",
  "system_prompt": "...",
  "voice_system_prompt": "...",
  "roast_bank": ["..."]
}
```

### 5.2 Default persona

The default persona is loaded from `prompt.txt` in the repo root. Alternative personas override it via `personas.json`.

---

## 6. Output Firewall

The streaming firewall sits between the model and the user. It scans generated text using Aho-Corasick for banned patterns.

### 6.1 Banned pattern categories

- PII: emails, phone numbers, physical addresses
- Secrets: API keys, tokens, passwords, private keys
- Disallowed content: configured per build

### 6.2 Behavior

When a banned pattern is detected, the stream is replaced with a redaction marker and the match is logged to the audit ledger. The model is not informed of the block.

---

## 7. Certification Suite

A bare-metal AGI OS build must pass the air-gap certification suite.

### 7.1 Required checks

1. No external network sockets held by badapple-named processes (process-scoped check).
2. No TCP listeners in the default posture (WAN/P2P/mesh are opt-in).
3. A valid `policy.yaml` is loaded.
4. The audit ledger hash chain is intact (if present).
5. No unredacted secret patterns in logs or data.
6. Model weights are stored locally.
7. No hard-coded third-party cloud endpoints in source.

### 7.2 Running the suite

```bash
target/release/badapple cert
```

The suite runs 21 checks and exits non-zero on failure. The external-socket check only inspects processes whose command line contains `badapple`, `bad_apple`, or `Bad Apple.app`; five mesh checks are no-ops unless built with `coyote-sys`.
