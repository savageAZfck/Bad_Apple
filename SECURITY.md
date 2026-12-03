# Security Policy

Bad Apple is a local-first runtime. It runs on the user's machine and does not
require cloud services after the model cache is populated. This document
describes the implemented security boundaries and their limits. The full
adversary analysis is in [THREAT_MODEL.md](THREAT_MODEL.md); the source-cited
fact table is [SOURCE_OF_TRUTH.md](SOURCE_OF_TRUTH.md).

## Threat model

### In scope

- Unauthorized access to the local dashboard API
  (`http://127.0.0.1:8787`)
- Tool sandbox escape through a learned or injected tool
- Data exfiltration of prompts, source, embeddings, or state
- Resource exhaustion from generation, tools, or model loading
- P2P packet forgery on the local network
- Dylib or app-bundle tampering
- Model supply-chain substitution (upstream `main` moving)
- Prompt injection through documents or web pages

### Out of scope

- Physical access to the machine
- Compromise of macOS, the compiler toolchain, or Apple's MLX/CoreML frameworks
- Network attacks outside Bad Apple's control

## Mitigations

| Threat | Implemented mitigation | Source |
|---|---|---|
| Unauthorized dashboard access | Loopback bind; bearer token on every `/api/*`; CSRF on mutating calls; non-loopback `Host` rejected | `badapple-dashboard.rs:89-92`, `:129-171`, `:187-204`, `:248-269`, `:355-372` |
| Tool sandbox escape | Per-tool policy, timeouts, output limits, approvals; `openat`/`O_NOFOLLOW` cage; fuel-metered WASM | `policy.yaml`, `automation_cage_impl.rs`, `wasm_cage.rs` |
| Data exfiltration | `HF_HUB_OFFLINE=1` in the shipped plist; P2P/MCP opt-in; `badapple cert` checks for external sockets | `com.badapple.mlx.plist:88`, `coyote/cert.cy:95-129` |
| Resource exhaustion | Memory governor; UMA reservations; bounded tool execution; WASM fuel | `AGENTS.md`, `wasm_cage.rs` |
| P2P packet forgery | HMAC-SHA256 handshake, AES-256-GCM frames, nonce checks | `p2p_crypto.rs`, `AGENTS.md` |
| Dylib tampering | `lto`, `codegen-units=1`, `panic=abort`; frame length/signature/nonce validation; ad-hoc or Developer ID signing | `Cargo.toml`, `bad_apple_ipc.rs`, `build_bad_apple_menu_bar.sh:454-469` |
| Model supply chain | SHA-256 provenance manifests; `config.json` hash checked on load; `BADAPPLE_MODEL_REVISION` available | `AGENTS.md`, `BadAppleEngineDaemon.swift` |
| Prompt injection | Context truncation; output firewall; approval gate for destructive actions | `BadAppleSecurity.swift`, `policy.yaml` |
| Secret leakage | Ledger redaction before hashing; no API keys required for core operation | `BadAppleSecurity.swift:36-44`, `:94` |

### Dashboard is authenticated

Earlier versions of this file said the dashboard had "no authentication" and
that any local process could use it. That is no longer true and was already
false when the token/CSRF code landed:

- `BADAPPLE_DASHBOARD_TOKEN`, or a persisted
  `/var/lib/bad_apple/dashboard.token` (mode 0600), is required as
  `Authorization: Bearer <token>` on every `/api/*` route.
- Mutating calls require `X-CSRF-Token` from `GET /api/csrf`.
- The server rejects any request whose `Host` is not `127.0.0.1`, `localhost`,
  or `::1`.

Static and index routes remain open, but they contain no state.

## Data flow

```
User prompt / menu bar / dashboard
                │
                ▼
    badapple CLI / gatekeeper  (SLICKS v1/v2)
                │
                ▼
    badapple-engine (Swift MLX daemon)
                │
    ┌───────────┼───────────┐
    ▼           ▼           ▼
  MLX model   policy.yaml   audit ledger
  local       local         local
                │
                ▼
  Bad Apple tools / automation cage / wasm cage
                │
                ▼
  Filesystem / shell / Shortcuts / AppleScript
```

No data leaves the machine unless the user enables a P2P peer, enables MCP, or
runs an install-time model download. The shipped plist is offline-only for
the Hub.

## Reporting

Report vulnerabilities via a GitHub private security advisory on the
repository, or directly to the author through LinkedIn DM. Do not open public
issues for undisclosed vulnerabilities. A response is targeted within 72 hours.

## Known limitations

- The runtime runs as the user who starts it and inherits that user's
  filesystem permissions. It does not use macOS sandbox entitlements.
- The dashboard is installed by default and listens on loopback. It is
  authenticated, but any process that can read
  `/var/lib/bad_apple/dashboard.token` can use it.
- The consumer release is unsigned and not notarized by default. Direct
  downloads require stripping the quarantine flag; the Homebrew cask does this
  in `postflight`. Ad-hoc signatures change the code hash per build and can
  reset TCC grants.
- Model weights are downloaded once at install/first use. The shipped plist
  then sets `HF_HUB_OFFLINE=1`.
- `BADAPPLE_MODEL_REVISION` is empty in the shipped plist, so the upstream
  `main` ref is still the effective revision. Pinning a commit hash is
  recommended and is tracked as a release blocker.
- The app has not been validated on a clean-machine VM in this repository.
  A notarized DMG is planned but is not the default artifact.
- `.cargo/config.toml` sets `target-cpu=native`, so local release binaries are
  not portable across Mac models and are not reproducible.
