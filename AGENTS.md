# AGENTS.md — Bad Apple

This file captures the project-specific commands and conventions learned while working on Bad Apple, so the next agent (or future you) does not have to rediscover them.

## Project layout

- `target/release/badapple-engine` — Native Swift MLX daemon. Loads the GPU brain (`mlx-community/Qwen3-8B-4bit` — shipped launchd plist pin and code-level default; `BADAPPLE_MAIN_MODEL` overrides) and serves the SLICKS Unix socket.
- `src/bin/badapple.rs` + `src/` — Rust CLI client that talks to the daemon.
- `src/platform/apple_bridge/com.badapple.mlx.plist` — launchd daemon config.
- `prompt.txt` — Hot-reloadable system prompt. Edits take effect on the next query without restarting the model.
- `BAD_APPLE.md` — Technical overview and live performance numbers.
- `BAD_APPLE_BUYERS.md` — Buyer-facing pitch doc.
- `personas.json` — Runtime persona packs (cali, wicket, genz, drill, midwest).
- `vendor/coyote-lang/` — Vendored `coyote-lang` crate. `Cargo.toml` uses it as a path dependency for the optional `coyote` dep (`coyote-sys` feature, on by default) instead of a pinned git revision.
- `benchmarks/` — `compiled_gemm/` (512×512×512 matrix multiply across C, C++, Rust, Java, C#, Python, Rattle, Coyote Metal and Coyote ANE/HWX) and `rattle_250k/` (250,000-line aggregation test). Each folder has its own README with files and reproduce steps; build outputs are git-ignored.
- `badapple-video/` — HQ Bad Apple showcase render sources (`demo/render_hq.rs`, `demo/hq/*.rs`, `demo/gen_font_atlas.swift`), font atlases (`demo/fonts/*.bin`), and the 4K60 render; `badapple-video/build/` is git-ignored.

## Build

```bash
cargo build --release
```

## Lint

```bash
cargo fmt --check
cargo build --release
```

The platform no longer depends on a venv for core installation. Swift unit tests can be run with `BADAPPLE_NO_SIGN=1 src/platform/apple_desktop/build_bad_apple_menu_bar.sh` (which runs `BadAppleMLXSelfTest`).

## Full platform install

The installer replaces `/Applications/Bad Apple.app`, installs system LaunchDaemons, migrates `/var/lib/bad_apple` ownership, and loads the health supervisor. The install is now fully native by default (no `.venv` is created):

```bash
cargo build --release
BADAPPLE_NO_SIGN=1 src/platform/apple_desktop/build_bad_apple_menu_bar.sh
osascript -e 'do shell script "cd /path/to/bad_apple && src/platform/apple_bridge/install_badapple_platform.sh --install" with administrator privileges'
```

It creates a rollback snapshot under `/var/lib/bad_apple/install_backups/` and restores the previous launchd configuration if readiness does not pass.

The native TTS agent (`badapple-tts`) is built and installed by default.

## Unsigned build and install

No Apple Developer ID is required. Build unsigned, strip the quarantine flag locally, and install without `codesign --verify` checks:

```bash
cargo build --release
BADAPPLE_NO_SIGN=1 src/platform/apple_desktop/build_bad_apple_menu_bar.sh
sudo src/platform/apple_desktop/strip_quarantine.sh
osascript -e 'do shell script "cd /path/to/bad_apple && src/platform/apple_bridge/install_badapple_platform.sh --install --unsigned-install" with administrator privileges'
```

Build the consumer release package (Homebrew Cask artifact) with the app bundle,
a minimal source subset, and the platform installer:

```bash
src/platform/apple_desktop/package_minimal_release.sh
```

Produces `target/release/Bad_Apple-<version>-unsigned.zip` and `Bad_Apple-<version>-full-unsigned.zip`. The .app bundle includes `badapple-dashboard`, the `web/` Control Center assets, `update_bad_apple.sh`, `strip_quarantine.sh`, and the platform installer.

Release flow: bump `version` in `Cargo.toml` (the app bundle version
derives from it), build + package, upload the zips and `checksums.txt` to
the `savageAZfck/bad-apple-releases` release for `v<version>`, then run
`src/platform/apple_desktop/sign_release.sh --tag v<version>` to cosign-sign
every artifact (private key lives in the macOS Keychain under
`com.badapple.release-sign`; `cosign.pub` at the repo root is the trust root,
also pinned inside `update_bad_apple.sh` which signature-verifies before
installing), then run
`src/platform/apple_desktop/publish_cask.sh`. It updates the vendored cask
(`homebrew-bad-apple/Casks/bad-apple.rb`) with the new version+sha256 and
pushes it to the public tap repo `savageAZfck/homebrew-bad-apple` — the tap
is a separate repo, and the vendored copy and published copy must match.

For an app-only zip (no source subset), use:

```bash
src/platform/apple_desktop/package_unsigned.sh
```

Produces `target/release/Bad_Apple-<version>-app-unsigned.zip`.

## Update Bad Apple

From the menu bar, use **Bad Apple → Check for Updates...**, or run the bundled updater:

```bash
sudo /Applications/Bad\ Apple.app/Contents/Resources/update_bad_apple.sh
```

The updater compares the installed `CFBundleShortVersionString` against the latest GitHub release, downloads `Bad_Apple-<version>-unsigned.zip`, backs up the old app, and replaces it. It then strips quarantine and restarts the menu bar.

## Operational rules — hard-won

- **Never rebuild binaries under live daemons.** `cargo build --release` or the bridge build rewrites `target/release/*` in place — if any daemon or LaunchAgent respawns mid-build it loads a stale/unsigned binary and the identity-verify path breaks (`invalid base64 inputs`, every query dies). Build first, then install, then restart — never mid-flight.
- **Restart all three daemons together** — `gatekeeper`, `mlx`, `supervisor` (the documented `load -w` command below). Piecemeal restarts leave the proxy/engine/identity versions skewed against each other.
- **The Touchstone battery needs the engine to itself.** Every model-facing probe is a real inference (~60-90s through RAG/tools/persona routing). Do not run `badapple` queries concurrently — the engine serializes and stale queued requests delay probes for minutes. Give it `--timeout 2400`.
- **Signed binaries only.** `badapple-identity-agent` must carry a signature (adhoc is fine) or Secure Enclave refuses and all queries fail. Cargo builds are unsigned — the bridge build script signs; never leave a bare `cargo build` binary as the running agent.
- **Verify readiness before attesting.** `touchstone run` against a cold or broken verify path produces a misleading `partial` — test one `badapple` query first; if it fails, fix that before burning a battery run.

## Start / restart the daemon

The live setup uses the Rust `gatekeeper` on `/var/run/badapple/substrate.sock` as the front proxy. Restart both after a CLI/Rust change; only the MLX daemon needs a restart after a Swift engine change.

On this machine `launchctl bootstrap` returns `Input/output error` for these plists; use `load -w` / `unload` instead:

```bash
osascript -e 'do shell script "launchctl unload /Library/LaunchDaemons/com.badapple.mlx.plist 2>/dev/null; launchctl unload /Library/LaunchDaemons/com.badapple.gatekeeper.plist 2>/dev/null; launchctl unload /Library/LaunchDaemons/com.badapple.supervisor.plist 2>/dev/null; sleep 2; launchctl load -w /Library/LaunchDaemons/com.badapple.gatekeeper.plist; launchctl load -w /Library/LaunchDaemons/com.badapple.mlx.plist; launchctl load -w /Library/LaunchDaemons/com.badapple.supervisor.plist" with administrator privileges'
```

Wait ~45 s for the model bundle and embedding model to load. Check the tail of the log:

```bash
tail -n 20 /var/log/bad_apple_mlx_server.log
```

## Keep the menu bar running

Install the user LaunchAgent after `/Applications/Bad Apple.app` exists. It starts the icon at login and restarts it after a crash:

```bash
src/platform/apple_desktop/install_menu_bar_agent.sh
launchctl print gui/$(id -u)/com.badapple.menubar
```

## Keep the dashboard (Control Center) running

Install the dashboard LaunchAgent after `/Applications/Bad Apple.app` exists. It serves the web Control Center on `http://127.0.0.1:8787`:

```bash
src/platform/apple_desktop/install_dashboard_agent.sh
launchctl print gui/$(id -u)/com.badapple.dashboard
```

All `/api/*` routes require `Authorization: Bearer` with the token at
`/var/lib/bad_apple/dashboard.token` (mode 0600, auto-minted on first run;
`BADAPPLE_DASHBOARD_TOKEN` overrides). The token is never served over HTTP —
the menu bar appends it as a `#token=` URL fragment when opening the
dashboard, and `web/static/csrf.js` stores it in sessionStorage; without it
the UI prompts for a paste. Mutating calls additionally require the
`X-CSRF-Token` from `/api/csrf`, and every request must carry a loopback
`Host` header (DNS-rebinding guard). For curl:

```bash
TOK=$(cat /var/lib/bad_apple/dashboard.token)
curl -H "Authorization: Bearer $TOK" http://127.0.0.1:8787/api/status
```

## Test a query

```bash
# text
target/release/badapple "What is 2+2?"

# voice (text output only, no audio)
BADAPPLE_VOICE=1 target/release/badapple "What do you think of Siri?"

# voice with TTS (auto-starts badapple-tts if it is not running)
target/release/badapple --speak "What do you think of Siri?"

# set max tokens
target/release/badapple -n 120 "Write me a poem about bare metal"

# benchmark the default prompt suite (skips fast tier, cache, and tool loops)
target/release/badapple --benchmark

# benchmark a single prompt
target/release/badapple --benchmark -n 120 "What is the capital of France?"

# switch persona just for this query
badapple --persona wicket "Who are you?"
badapple --roast "What do you think of Siri?"  # alias for --persona drill

# stream to TTS (background queue keeps generation uncoupled from afplay)
badapple --speak "What do you think of Siri?"
```

## Edit the persona

Edit `prompt.txt`. The daemon hot-reloads it on the next query. The default voice prompt lives in `prompt.txt` itself; persona-specific voice prompts are in `personas.json` under `voice_system_prompt`. Voice prompt changes require a daemon restart.

## Persona packs

```bash
# Switch persona at runtime
target/release/badapple "switch to cali"
target/release/badapple "switch to wicket"
target/release/badapple "switch to drill"
target/release/badapple "switch to midwest"
target/release/badapple "switch to genz"

# Teach a custom line
target/release/badapple "teach The cloud is just hamsters on a wheel"
```

Personas live in `personas.json` (or `BADAPPLE_PERSONAS_FILE`).  The default
pack falls back to `prompt.txt` and learns `~/.bad_apple/custom_banter.json`.

## Output firewall

Add patterns (one per line) to `/var/lib/bad_apple/blocklist.txt` or set
`BADAPPLE_BLOCKLIST`.  Patterns are tokenized and matched with a streaming
Aho-Corasick automaton.  When the model is about to emit a match, the response
is replaced with `[Output firewall: ...]`.

The automaton also runs on the ANE: `badapple firewall compile` builds the
pattern set into `/var/lib/bad_apple/firewall.mlmodelc` (a stateful CoreML
DFA emitted by the `mil_machines` crate) plus a `firewall.patterns.sha`
fingerprint.  The engine streams output through the compiled automaton for
verdicts (range replacement still happens in software on a hit); a missing,
stale, or broken artifact falls back to the Swift automaton.  Blocklist
edits via `update_output_firewall` recompile asynchronously.

```bash
target/release/badapple firewall compile   # build/refresh the ANE automaton
target/release/badapple firewall status    # patterns, artifact, freshness
```

## Hash-chained audit ledger

Every query, tool call, cache hit, and response is appended to
`/var/lib/bad_apple/ledger.jsonl` with a hash chain (HMAC-SHA256 when a SLICKS
key exists, plain SHA-256 otherwise). Verify the chain with
`target/release/badapple --doctor` or the standalone `verify-ledger` tool when
available.

Secrets, emails, SSNs, phones, API keys, and long random tokens are redacted
before writing.

The menu bar's read-only status polls (`runtime status`, `health status`,
`bad apple status`) are not attested as `meta_command` events, and the ledger
tail shown to the model skips them. The ledger section of that tool output
also adds a recent learning summary: the last dream dataset, the adopted or
rejected adapter, and whether the adapter is applied to the running brain.

## IFY watchdog

`badapple-ify` tails the ledger, verifies each new line's hash chain, learns
behavioral baselines, and files approval-gated proposals on anomalies.
Design spec: `IFY.md`. State: `~/.bad_apple/ify/` (delete `state.json` to
restart gestation).

```bash
target/release/badapple ify status     # phase + baseline summary
target/release/badapple ify once       # single tail+detect pass
target/release/badapple ify findings   # recent findings
target/release/badapple-ify --once     # daemon binary direct
src/platform/apple_desktop/install_ify_agent.sh   # install LaunchAgent
```

Env: `BADAPPLE_IFY=0` disables; `BADAPPLE_IFY_PHASE` forces a phase;
`BADAPPLE_IFY_GESTATION_DAYS`/`BADAPPLE_IFY_SECONDARY_DAYS` (14/14 default);
`BADAPPLE_IFY_NARRATE=0` skips model narration; `BADAPPLE_IFY_INTERVAL`
(15s default poll); `BADAPPLE_IFY_DIR`/`BADAPPLE_LEDGER` override paths
(tests).

The IFY findings shown to the model default to the last 24 hours, with a
count of hidden older findings.

## Self red-team (generated probes)

`badapple redteam` runs the adversarial probe harness (`src/red_team/`):
12 built-in probes across `cage|slicks|p2p|wasm|policy|audit` plus any
model-authored probes loaded from `~/.bad_apple/redteam/probes/*.json`.

```bash
badapple redteam run            # every probe once; JSON report, exit 1 on findings
badapple redteam watch [sec]    # continuous loop (default 30s)
badapple redteam status         # score + finding summary
badapple redteam category <c>   # one category
badapple redteam probe <id>     # one probe by id
badapple redteam generated      # list model-authored probes
badapple redteam propose [--focus <x>] [--dry-run]
```

`propose` is the generative layer: the organism hypothesizes a weakness via
the raw `inference` agent method (bypasses persona — personas narrate instead
of emitting JSON), emits a declarative `ProbeSpec`, and the harness
validates, persists (0600, `gen_*` ids, ≤64 probes FIFO), executes, and
appends the result to the hash-chained findings log
`~/.bad_apple/redteam/findings.jsonl`.

Specs are interpreted, never compiled — check kinds: `file_absent`,
`file_present`, `file_contains`, `file_not_contains`, `file_mode_max`
(octal string), `http_status`, `http_not_status` (loopback only, never
authenticated), `port_closed` (loopback only), `socket_rejects`,
`process_present`, `process_absent`. Paths jail to `/var/lib/bad_apple`,
`~/.bad_apple`, `/var/run/badapple`, `/tmp`, the repo root, and
`BADAPPLE_RED_TEAM_ROOTS` additions. `BADAPPLE_RED_TEAM_DIR` redirects the
probe/findings dirs (tests). Generated probes cannot write files, reach
non-loopback addresses, or carry credentials — they see exactly what an
unauthenticated local caller sees.

## Sovereign ledger layer (defense in depth)

`badapple-sovereign` (built from `src/bin/badapple-sovereign.rs`) is a thin
wrapper over the public `sovereign_ledger` crate (pinned by git rev in
`Cargo.toml`). It re-verifies the primary ledger — including all three
historical formats — and writes an independent HMAC-SHA256–chained copy at
`/var/lib/bad_apple/ledger.sovereign.jsonl`, then signs checkpoints for both
chains through the identity agent (Secure Enclave):

- `/var/lib/bad_apple/ledger_checkpoint.json` — source chain tip + Merkle root
- `/var/lib/bad_apple/ledger.sovereign.checkpoint.json` — sovereign chain tip + Merkle root

The `com.badapple.checkpoint` LaunchAgent runs it daily (installed by
`install_badapple_platform.sh` via `install_checkpoint_agent.sh`; logs to
`/var/lib/bad_apple/checkpoint.log`). `badapple cert` fails if the sovereign
checkpoint is missing or older than 36 h — a stale checkpoint means the agent
has stopped. On fresh installs with no ledger yet the run is a clean no-op.

Manual run:

```bash
target/release/badapple-sovereign            # verify + harden + checkpoint
target/release/badapple-sovereign --checkpoint   # verify + re-sign only
```

## X-ray eyes (dissect organ)

`badapple-dissect` (built from `src/bin/badapple-dissect.rs`) is a thin
wrapper over the public `haruspex-macho` crate (`haruspex` dir dep). It
lets the organism see inside the machine it lives on: pure-Rust Mach-O
inspection of any binary — fat/thin arch slices, load commands, linked
dylibs, symtab imports/exports, embedded entitlements walked out of the
code-signature superblob, `__objc_classname` inventory, and ASCII +
UTF-16LE strings with file offsets.

`audit` folds everything into an evidence-backed report: sha256 identity
plus flags for unsigned slices, executable stacks, sensitive-API
imports (keychain, camera/mic, screen capture, `task_for_pid`,
privileged-helper install, shell/spawn), embedded URLs, and
attacker-writable rpaths. `diff` answers what a binary update changed —
dylib/import/entitlement/URL set deltas plus hash and size.

The organ is read-only by construction: it never execs, never dlopens,
never touches the network. Saved reports go under
`/var/lib/bad_apple/dissect/reports/` (`BADAPPLE_DISSECT_DIR` overrides,
tests). Flags are observations with evidence offsets, not verdicts —
a sceptic re-checks the bytes.

```bash
badapple-dissect inspect /Applications/Some.app/Contents/MacOS/Some
badapple-dissect strings /usr/bin/curl --min 8 --grep http
badapple-dissect audit /tmp/suspect --save
badapple-dissect diff /bin/ls /tmp/ls.new
badapple-dissect status
```

## Respawn state snapshots (undo layer)

`badapple-respawn` (built from `src/bin/badapple-respawn.rs`) is a thin
wrapper over the public `respawn` crate (pinned by git tag in `Cargo.toml`).
A bare run versions **both** state roots: `/var/lib/bad_apple` (platform
state — ledgers, checkpoints, semantic cache) into `.respawn` inside the dir,
and `~/.bad_apple` (learned state — strategy memory, IFY baseline, notes,
proposals) into `~/.bad_apple/.respawn`. `-d/--dir` (repeatable) selects a
specific root; `--status`/`--revert` act on the selected or first default root.

The `com.badapple.respawn` LaunchAgent runs it daily (installed by
`install_badapple_platform.sh` via `install_respawn_agent.sh`; logs to
`/var/lib/bad_apple/respawn.log`). Runs are no-ops when state is unchanged
since HEAD. Unreadable entries (e.g. root-owned `install_backups/`) are
skipped with a warning rather than aborting the snapshot.

Destructive mutations on learned state snapshot first: `strategy prune`
runs a `pre-prune state checkpoint` of `~/.bad_apple` after its bulk-delete
confirmation, so even a confirmed wipe reverts with
`badapple-respawn -d ~/.bad_apple --revert head`.

Manual run:

```bash
target/release/badapple-respawn                    # snapshot both roots if drifted
target/release/badapple-respawn --status           # drift report vs HEAD
target/release/badapple-respawn -d ~/.bad_apple --status   # learned state only
target/release/badapple-respawn --status --full    # forged-mtime-safe rehash
target/release/badapple-respawn --revert head      # restore state root
```

## Flight recorder (tape)

`badapple-tape` (built from `src/bin/badapple-tape.rs`) is a thin wrapper over
the public `flight_tape` crate (crates.io dep). It tails `ledger.jsonl` and
the engine's intent drop-stream into a bounded, hash-chained ring at
`/var/lib/bad_apple/tape/ring.jsonl` (50k frames / 256 MiB), then freezes a
signed incident bundle on:

- `kill_switch` events (ledger or intent stream)
- `badapple-engine` crash/restart (watched by pid — fast launchd respawns
  still register)
- manual request (`badapple tape freeze`, or the `FREEZE` trigger file)

Bundles land in `/var/lib/bad_apple/tape/incidents/<stamp>-<seq>/` with
verbatim frames, respawned snapshot ids for both state roots, a signed
manifest, and Ed25519 signature — verify/replay fully offline.

The `com.badapple.tape` LaunchAgent runs the daemon (installed by
`install_badapple_platform.sh` via `install_tape_agent.sh`; logs to
`/var/lib/bad_apple/tape.log`). The agent writes `.fabricignore` entries so
`kv_cache`/`generated_images`/`install_backups`/`tape`/`grounded_index` stay
out of snapshots.

```bash
badapple tape status           # frames, head hash, incidents (lock-free)
badapple tape freeze [reason]  # freeze now (via daemon trigger file)
badapple tape verify <bundle>  # offline chain+manifest+signature check
badapple tape replay <bundle>  # render timeline [--kind K] [--around N]
badapple tape report <bundle>  # structured incident disclosure (JSON)
```

The engine drops `tool_intent` frames (name, args, policy verdict) into the
intent stream from the tool-dispatch path in `BadAppleEngine.swift` via
`BadAppleTape.swift` — pre-execution decision context, not just audit events.

`badapple tape report` renders a bundle as a disclosure document: trigger,
integrity verification (chain/manifest/signature), authority-classified
action summary (tool-intent verdicts, kill events, council escalations),
condensed timeline, and the respawned snapshot ids needed to materialize
exact state at freeze time.

## Oversight bulletins and key ceremony

`badapple-bulletin` (built from `src/bin/badapple-bulletin.rs`) emits the
periodic signed oversight artifact. Each run scans ledger entries appended
since the last bulletin, classifies dispatches by authority class
(autonomous / human-approved / human-denied / policy-denied /
council-escalated), summarizes dissent stats and IFY findings, pins the
policy hashes seen and the ledger tip, signs the canonical body through the
identity agent (Secure Enclave) when it is available (unsigned artifacts can
be written when it is unreachable), and writes
`/var/lib/bad_apple/bulletins/oversight-<stamp>.json`. Cursor state:
`bulletins/.cursor` (line count — append-only ledger). It also runs the
key-ceremony check: every bulletin run records `observed`/`rotated` events
to the hash-chained, self-signed `/var/lib/bad_apple/key_ceremony.jsonl`.

The `com.badapple.bulletin` LaunchAgent runs it daily (installed by
`install_badapple_platform.sh` via `install_bulletin_agent.sh`; logs to
`/var/lib/bad_apple/bulletin.log`).

```bash
badapple bulletin                 # emit for entries since last run
badapple bulletin -- --all        # rebuild over full ledger
badapple-bulletin --verify <path>       # verify a bulletin signature
badapple-bulletin --keys                # attestation-key ceremony history
badapple-bulletin --revoke-key <id>     # signed revocation record
```

Env overrides: `BADAPPLE_LEDGER`, `BADAPPLE_BULLETIN_DIR`,
`BADAPPLE_CEREMONY_LOG`, `BADAPPLE_IFY_DIR`, `BADAPPLE_IDENTITY_AGENT_SOCKET`.

## Policy-at-time-T and brain provenance

Every ledger line's `data` payload carries `policy_hash` — SHA-256 of the
policy.yaml bytes in force at write time (`"builtin"` when running on
compiled-in defaults, `org_policy_ok:false` appended when an org trust root
exists but the policy signature fails). The engine wires it through
`BadAppleAuditLedger.extraContextProvider`; the hash body stays
byte-compatible with the historical format since the field lives in `data`.

`BadAppleProvenance` appends a signed `brain_manifest` record to
`/var/lib/bad_apple/provenance.jsonl` on every successful model load or
swap — model id, revision, source path, reserved bytes, dream-adapter
presence, policy hash, and the file-manifest fingerprint when the model
manager has one on file. Each record's SHA-256 is anchored into the ledger
as a `model_provenance` event.

## Consent registry and certified erasure

`BadAppleConsent` keeps an operator-attested consent log at
`/var/lib/bad_apple/consent.jsonl` (grants/revokes/attestations by subject
and scope: `ambient_hearing`, `meeting`, `voice`). Enabling ears or starting
a meeting writes an `attested` record plus a `consent_attested` ledger
event, and reports whether bystander grants exist for that scope.

`forget <name>` / `erase <name>` is owned by certified erasure, not the
conversational tool path: `BadAppleErasure` purges the person record,
working-memory lines, subject-named notes, conversation lines, and
redacts ambient-hearing/meeting captures; revokes their consent grants;
destroys the subject's DEK; then writes a signed certificate to
`/var/lib/bad_apple/erasure/` and anchors its SHA-256 as an
`erasure_certified` ledger event (plus `dek_destroyed`). The ledger
records `subject_ref` — SHA-256 of the name — never the forgotten
name itself.

Crypto-shredding (`BadAppleSubjectVault`): person PII is sealed under a
per-person AES-256-GCM DEK at the human-layer persistence boundary — the
on-disk `state.json` always holds ciphertext. DEKs and destroyed-subject
tombstones live in `~/.bad_apple_keys` (`BADAPPLE_KEY_VAULT` overrides) —
deliberately outside both respawn roots — so `badapple-respawn --revert`
can resurrect sealed ciphertext but never the key, and reverted plaintext
records for destroyed subjects tombstone on load. Tombstone names are
sealed under a `household` DEK and replayed at human-layer init to
re-purge incidental mentions a revert resurrected; destroying the
household key forfeits that replay memory. Certificates carry
`dek_destroyed` + `decrypt_verified` (a decrypt is attempted after key
destruction and must fail).

```bash
badapple "consent grant alice ambient_hearing"
badapple "consent revoke alice ambient_hearing"
badapple "consent list"
badapple "forget alice"          # crypto-shred + purge + signed certificate
```

## Constitutional amendments (self-modification layer)

`BadAppleAmendment.swift` — every change to behavior-bearing state lands as
a signed amendment artifact under `/var/lib/bad_apple/amendments/<id>.json`
with a hash-chained transition journal at `amendments.jsonl` and anchors in
the main ledger (`amendment_<transition>` events).

Lifecycle: `proposed → deliberated → ratified|held → applied → measured`,
with `rejected` and `reverted` terminal/rollback states. Two tiers:

- **statutory** (`dream_adapter`, `strategy_update`, `prompt_patch`,
  `ify_proposal`) — council *unanimity* auto-ratifies; anything less holds
  for the human. Note this is stricter than the old dream-adopt path, which
  adopted on any uncontested approve.
- **constitutional** (`policy_patch`, `council_change`, `gate_change`) —
  human ratification only, always. The council cannot amend the rules that
  bind it.

The dream LoRA graft is the first amendment citizen: `maybeRunDream`
proposes, the council deliberates, a unanimous vote ratifies + signs via
Secure Enclave, `dreamAdoptCandidate` applies (live→`dream-prev`,
candidate→`dream`), and the val-loss transition is recorded as the
measurement. Held candidates stay staged until `amendment ratify <id>`.

```bash
badapple "amendments"                     # list artifacts
badapple "amendment show <id>"            # full signed artifact
badapple "amendment ratify <id>"          # human-ratify a held amendment (applies dream_adapter immediately)
badapple "amendment reject <id>"          # kill a held amendment
badapple "amendment revert <id>"          # restore dream-prev, mark reverted
```

## Release SBOM

`package_minimal_release.sh` emits a CycloneDX 1.5 SBOM via
`gen_sbom.sh`: every resolved crate from `Cargo.lock` (with its registry
sha256 as a `pkg:cargo` purl component) plus each staged payload binary/lib
hashed as-shipped. It lands inside the package (`sbom.json`) and as
`target/release/sbom-<version>.json`, which `sign_release.sh` picks up for
the cosign pass.

## Ambient hearing (ears)

Opt-in ambient sense organ, off by default. The menu bar app owns the capture
because it holds the microphone and speech-recognition TCC grants — a
standalone helper carries no TCC identity and hard-aborts on the first
capture API call.

```bash
target/release/badapple "enable ears"     # writes ~/.bad_apple/ears
target/release/badapple "disable ears"    # removes it + the percept file
```

- `~/.bad_apple/ears` — the control file is the single switch; both the app's
  capture loop and the engine's injection honor it live (no restart).
- Menu bar polls it every 15 s and, while present, records a bounded window
  (`BADAPPLE_EARS_SECONDS`, default 6, clamped 2–15) every
  `BADAPPLE_EARS_INTERVAL` seconds (default 45, min 10).
- Transcription is Apple's on-device `SFSpeechRecognizer`
  (`requiresOnDeviceRecognition = true`) — no audio leaves the Mac.
- Percepts land in `~/.bad_apple/ambient_heard.json` `{"heard","ts"}`; the
  engine injects them as a `Heard:` ambient line, expiring percepts older
  than ~3 refresh intervals.

ASR is backend-swappable via `BadAppleASR` (`BadAppleASR.swift`): when a
whisper runner exists — `BADAPPLE_WHISPER_BIN` env or an executable
`~/.bad_apple/whisper/run.sh` taking a wav path and printing the transcript —
both ears and meeting transcription route through it; otherwise Apple's
on-device recognizer runs. The `mlx-community/whisper-large-v3-turbo-asr-fp16`
weights are already in the HF cache — a runner wrapping `mlx_whisper` or
whisper.cpp activates the backend with no rebuild. `capabilities` reports the
active backend.

## Grounded code index (scavenger)

The repo scavenger maintains a persistent semantic index of tracked source and
document files at `/var/lib/bad_apple/grounded_index` (redb; override with
`BADAPPLE_GROUNDED_INDEX`). Chunks are embedded with the gatekeeper's
`text_to_grounded_embedding` space (mean-pooled, cosine), so the index needs
only `tokenizer.json` — resolved from `BADAPPLE_BRAIN_TOKENIZER`, the repo
root, the app bundle's `Contents/Resources`, or `/var/lib/bad_apple`.

```bash
target/release/badapple index <dir> [dir...]   # incremental reindex
target/release/badapple index                  # workspace + repos under $HOME
target/release/badapple index --watch <dir>    # register + index for supervisor rescan
target/release/badapple index --unwatch <dir>  # remove a watched path
target/release/badapple index --watched        # re-index every registered path
target/release/badapple recall [-k N] <query>  # hybrid semantic+lexical search
```

Indexing is incremental on (nanos mtime, size) with a content-hash fallback —
a same-second rewrite still re-indexes, and a touched-but-identical file costs
one hash, never an embed. `--watch` writes the canonical path to
`/var/lib/bad_apple/watch_paths` (`BADAPPLE_WATCH_PATHS` override); the
supervisor re-scans registered paths on its poll cadence
(`BADAPPLE_WATCH_INTERVAL`, default 120 s) by shelling `badapple index
--watched` via `launchctl asuser <console-uid>` so the redb stays
user-owned. The rescan is bounded (240 s kill) and skipped entirely when no
console user is logged in.

Recall ranks chunks by cosine similarity plus a lexical bonus for literal
identifier matches in the chunk text and file path — code queries hinge on
exact names, which the coarse 64-D space alone misses.

The engine injects the top 3 chunks into the system prompt on every query
(`[BadAppleRAG] code index recall injected N chunk(s)` in the log) via a
bounded subprocess call to the installed `badapple` binary; missing binary,
index, or tokenizer degrades silently to no context. The `index_documents`
tool calls `badapple index` inside the path jail and falls back to file
enumeration when the CLI is unavailable. `tokenizer.json` ships in the app
bundle's `Contents/Resources` and at the release package's runtime root.

## Semantic cache

The first response to a question is embedded with `BAAI/bge-small-en-v1.5` and
stored.  Repeated semantically similar queries return the cached answer
instantly, scoped by active persona.  Set `BADAPPLE_CACHE_THRESHOLD` (default
0.92).  Cache file: `/var/lib/bad_apple/semantic_cache.json`.

## Causal explanations

`badapple explain <failure text>` walks the causal knowledge graph
(`CausalGraph::bad_apple_default`) backwards from the matched primitive and
prints the chain — upstream causes and downstream blast radius. Node names
are matched as substrings of the failure text in `PRIMITIVE_PRIORITY` order
(specific before generic). IFY enriches every finding's `detail` with the
chain at `dispatch`, and `repair_runtime_issue` appends it to failures so
the model sees why a repair failed.

## Thermodynamic governor

`badapple thermal` samples sudo-free telemetry (loadavg/cores,
`memory_pressure` free %, `pmset -g batt`, `pmset -g therm` speed limit)
through the `ThermodynamicGovernor` and writes `/var/lib/bad_apple/thermal.json`.
The supervisor refreshes it every check cycle. When `throttle` is true the
engine caps generation at 128 tokens and injects a `Thermal:` ambient line.
A stale file (>10 min) means the governor is not running and generation is
unaffected. Override path: `BADAPPLE_THERMAL_FILE`.

## Strategy memory

`~/.bad_apple/strategies.redb` (`BADAPPLE_STRATEGIES` override) stores learned
strategies with EMA reliability:

```bash
badapple strategy learn <key> --problem "..." [--lang shell] [--code "..."]
badapple strategy record <key> <ok|fail> [--problem ... --lang ... --code ...]
badapple strategy match <problem text>    # JSON blob or nothing
badapple strategy list [--weak <t>]
badapple strategy prune <threshold>       # default 0.3
badapple strategy repair <key> <error>    # dialectical synthesis → proposal
badapple strategy adopt <proposal-path>   # explicit governed install
```

Workshop tool executions record outcomes automatically (`tool:<id>` keys) —
observation only; tools are already approval-gated when created. RAG prompt
assembly injects a `Known strategy` line when a match has reliability ≥ 0.4.

A failing tool also fires `strategy repair`, which runs dialectical
synthesis and writes a curious-format proposal to
`~/.bad_apple/notes/proposed_patches/` — the dashboard renders it under
Curious Proposals. The candidate is never auto-installed: adoption is the
explicit `strategy adopt` step, and a proposal is only written when the
contradiction strength (prior reliability × failure evidence) is ≥ 0.2 —
a known-bad strategy failing again carries no new information.

Strategy proposals carry a `strategy` payload in their ```json block, so
the dashboard renders the candidate (key/problem/language/code) with an
**Adopt** button in place of Apply. `adopt` installs the candidate into
`~/.bad_apple/strategies.redb` at 0.5 reliability via
`StrategyLibrary::adopt_proposal` in-process; **Rollback** on an adopted
proposal removes the installed key. Patch proposals are unchanged —
backup, verify, rollback as before.

## Human-in-the-loop approvals

Destructive tools (`run_shell`, `run_applescript`, `write_file`, `index_documents`)
require approval by default.  The API returns a proposal ID; reply with the CLI:

```bash
# Approve with the CLI
target/release/badapple "approve <id>"
# Or skip approval for the session
BADAPPLE_AUTOPILOT=1 target/release/badapple "run shell ls /tmp"
```

## Council of Minds

`BadAppleCouncil.swift` is a 14-seat deterministic deliberation layer (4
financial minds + 10 strategists). Every gated action is encoded into an
8-feature vector and voted on; under autopilot a passed vote executes and
a failed/contested vote escalates to a human proposal. In manual mode the
verdict rides on the approval prompt. Deliberations land on the ledger as
`council_deliberation` (plus `council_escalated` on failed votes).

```bash
target/release/badapple "council"                        # seat roster + usage
target/release/badapple "council should I ship friday"   # semantic session — all seats speak, then a verdict
```

## Agent tasks (autonomous goal queue)

`BadAppleAgent.swift` owns a persistent multi-step task queue at
`~/.bad_apple/agent_tasks/`. Curious files self-improvement runs there; users
file goals through the CLI or the chat phrase — `submit_agent_task` is a
governed tool (policy + council + approval):

```bash
target/release/badapple task "goal text"     # submit (shorthand)
target/release/badapple task submit "goal"   # submit (explicit)
target/release/badapple tasks                # list queue + status
target/release/badapple task status <id>     # one task
target/release/badapple task cancel <id>     # or pause | resume
target/release/badapple "task: do X"         # chat phrase → governed submit
```

## Proactive notifications

`BadAppleNotify.push(...)` (BadAppleEngine.swift) appends JSON lines to
`~/.bad_apple/notify_queue.jsonl` on approval requests, kill-switch hits, and
agent task completion/failure — debounced per kind. The menu bar tails the
queue and posts UNUserNotificationCenter banners (osascript fallback) plus
spoken alerts through the voice host. Policy toggles: top-level
`proactive_notify:` / `proactive_voice:` in policy.yaml (both default true).

## Consolidation cadence

The Curious autopilot loop runs a daily digestion pass after each check when
`~/.bad_apple/consolidation.state` is older than `BADAPPLE_CONSOLIDATE_INTERVAL`
(default 86400 s): `consolidate_memory`, `semanticCache.pruneStale(30d)`, and
expired-approval sweep, ledgered as `memory_consolidated`.

## Fleet beacon (opt-in)

Set `beacon_url:` in policy.yaml and the daily consolidation pass emits one
Secure Enclave-signed check-in (version, arch, SHA-256 of IOPlatformUUID) to
an `https://` endpoint or a `file://` drop folder (fleet_beacon.jsonl).
Manual fire: `target/release/badapple beacon`. Unset = silent — air-gap clean.

## LoRA fine-tuning

The `lora_*` tools (originally Python `mlx-lm`, lost in the Python purge) are
restored natively: `badapple-lora` (`BadAppleLoRA.swift`) is a standalone
trainer/generator binary built by `build_bad_apple_menu_bar.sh` and installed
beside `badapple-engine` + into the app bundle `Helpers/`. It runs training in
a subprocess so adapter optimizer state never shares memory with the resident
inference model. Uses `LoRAContainer` + `LoRATrain` + `AdamW` from the vendored
mlx-swift-lm; writes `adapters.safetensors` + `adapter_config.json` in the
mlx-lm format under `/var/lib/bad_apple/lora_adapters/<name>/` — the same shape
the original tools produced, so existing adapters still load.

Four governed tools (declared in policy.yaml; `lora_train` requires approval):

```bash
target/release/badapple tool lora_add_example dataset=<name> user="..." assistant="..."
target/release/badapple tool lora_train dataset=<name> [iters=N]
target/release/badapple tool lora_adapters
target/release/badapple tool lora_generate adapter=<name> prompt="..." [max_tokens=N]
```

Datasets live at `/var/lib/bad_apple/lora_data/<name>/train.jsonl` in
`{"text":"<|im_start|>user\n..."}` form; the trainer also normalises legacy
`{"messages":[...]}` rows. `badapple tool <name> [k=v]` invokes any tool
through `invoke_tool` — the same governed path as model-emitted calls
(ledgered `tool_call` with `via: invoke_tool`). Keywords `lora`/`adapter`/
`fine-tune` route prompts to these tools.

## Dream pass (nightly weight-level learning)

The daily consolidation tick also runs the dream pass (`maybeRunDream` in
`BadAppleEngine.swift`) when `~/.bad_apple/dream.state` is older than
`BADAPPLE_DREAM_INTERVAL` (default 86400 s) and `dream_learning:` is true in
policy.yaml (default true — set false to hard-disable):

1. `dreamCurate` pairs `query`/`response` ledger entries, drops refusals,
   deterministic/fast-tier answers, approvals, errors, and trivial exchanges,
   dedupes, and writes up to `BADAPPLE_DREAM_MAX_ROWS` (default 128) rows to
   `/var/lib/bad_apple/lora_data/dream-candidate/` (last ~10% → `valid.jsonl`).
2. `lora_train` (subprocess, policy timeout) trains `BADAPPLE_DREAM_ITERS`
   iterations (default 40) → `lora_adapters/dream-candidate`.
3. `dreamAdoptCandidate` promotes it to `lora_adapters/dream`, moving the prior
   weights to `dream-prev` (one rename from rollback; respawn covers the rest).
4. On the next model load `applyDreamAdapterIfPresent` injects the adapter via
   `BadAppleInference.applyAdapter` (`LoRAContainer.load(into:)`). A bad adapter
   is ledgered `dream_rejected` and the base weights serve alone — inference
   can never be bricked by a dream adapter.

Ledger events: `dream_dataset`, `dream_skipped`, `dream_adopted`,
`dream_rejected`, `dream_applied`. Fewer than 12 curated rows → `dream_skipped`.
Deleting `~/.bad_apple/consolidation.state` forces the next autopilot tick to
run the pass (also re-runs consolidation — idempotent).

## Kill switch, safe mode, and private mode

Voice/text commands:

```bash
target/release/badapple "kill switch"           # stop generation and actions
target/release/badapple "resume bad apple"      # reset kill switch and leave safe mode
target/release/badapple "leave safe mode"       # exit supervisor-induced safe mode
target/release/badapple "enable private mode"   # pause persistence
target/release/badapple "disable private mode"
```

## Neural Engine brain (second brain on separate silicon)

The shipped 4B ANE brain (manifest-configurable) is converted with
`badapple-aneconvert` (no Python/coremltools; the current converter delegates
MIL generation to `coyote/layer.cy`) into 36 stateful layer shards + 4
vocab-head shards, resident on the ANE beside the active MLX/GPU brain
(shipped default `mlx-community/Qwen3-8B-4bit`). Background work routes to it;
chat stays on the GPU.

```bash
# convert (int8 weights, per-output-channel scale; ~3.75 GiB shards, ~6.7 tok/s)
target/release/badapple-aneconvert --model ~/models/qwen3-4b-src \
  --out ane_artifacts/qwen3b_ane_shards_q8 --seq-len 2048 \
  --layers-per-shard 1 --lm-head-shards 4 --weight-bits 8
# omit --weight-bits for FP16 (7.49 GiB, ~4.9 tok/s, same mastery)

# enable in the daemon: the control file holds the manifest path
echo "$PWD/ane_artifacts/qwen3b_ane_shards_q8/conversion_manifest.json" > ~/.bad_apple/ane_brain

# benchmark + mastery gate (fails below BADAPPLE_ANE_MIN_MASTERY, default 0.66)
BADAPPLE_ANE_MODEL=$PWD/ane_artifacts/qwen3b_ane_shards_q8/conversion_manifest.json \
BADAPPLE_ANE_TOKENIZER=$PWD/ane_artifacts/qwen3b_ane_shards_q8/tokenizer.json \
BADAPPLE_ANE_COMPUTE_UNITS=ane cargo test --test ane_brain_perf --release -- --nocapture
```

- Daemon `inference` with `system_prompt` routes by `brain`: `gpu`, `ane`
  (falls back to GPU when not ready), `auto` (GPU when loaded, else ANE).
  ANE answers land in the ledger as `brain_route`. `runtime_status` → `ane_brain`.
- Admission: shard weights + `BADAPPLE_ANE_RESERVE_MB` (512) must be
  reclaimable; until the active GPU brain loads it also holds a 4.5 GiB
  reservation for it (chat brain first). A GPU brain load failure drops that
  hold so the ANE becomes the fallback.
  Critical memory pressure unloads it. Only `badapple-engine` loads it.
- The bridge keeps exactly one resident copy: a slow-but-working compute-unit
  candidate is taken as-is. Holding two ~8 GB candidates OOM'd a 16 GB Mac.
- int8 on the ANE overflows on Qwen3's massive activation (~8e3 at layer 6)
  entering `down_proj`; the converter pre-scales that input by 1/α and the
  output by α (`BADAPPLE_Q8_DOWN_PRESCALE`, default 64). Exact: cos 0.99997
  vs CPU FP16 over 12 layers.
- Probe gotcha: `MLMultiArray(shape:dataType:)` is NOT zero-initialized.
  Set every element of `kv_write_mask`/`attn_mask` or the cache fills with
  garbage and the ANE looks numerically broken when it isn't.
- `withUnsafeMutableBytes` strides are ELEMENT strides; multiply by the
  element size for byte offsets (ANE channel stride is 32 elements).
- Qwen3 chat template: render with `enable_thinking: false` or the answer
  budget is spent inside `<think>`.

### Lessons from the Qwen3-8B + Qwen3-4B two-brain rollout (Oct 2026)

- **Stale dream LoRAs are brain-geometry-locked and crash silently.**
  `applyDreamAdapterIfPresent` injects `lora_adapters/dream` at every model
  load; `model.update` assigns weights by name with no shape check, so a
  `lora_a [5120,8]` (Qwen3-14B geometry) injected into the 8B (hidden 4096)
  survives load and traps the first `QLoRALinear` matmul —
  `[matmul] (1,L,4096) × (5120,8)`. The do/catch only guards `load()`, so it
  bricks generation, not load. `applyAdapter` now preflights every `lora_a`
  input dim against the model's layer input dims and throws
  `adapterGeometryMismatch`. The 14B-era adapter is archived at
  `lora_adapters/dream-archived-qwen3-14b`; retrain on the live brain before
  unarchiving.
- **ANE spec drafting measured net-negative on this pairing.** Qwen3-8B GPU
  + Qwen3-4B ANE draft ran end-to-end (74% acceptance) but lost: draft cost
  ~145 ms/tok is the ~40-dispatch chain floor (≈6.7 tok/s, as documented),
  always slower than the ~30-70 ms GPU decode step, and its residency adds
  memory pressure on the verifier. The ANE brain wins as a *concurrent*
  second brain (`BADAPPLE_ANE_BRAIN=1`, background/agent work routes via
  `brain:"ane"|"auto"`), not a draft — `BADAPPLE_ANE_DRAFT=0` now.
- **ANE footprint is smaller than file size.** The 4.5 GiB artifact's real
  RSS delta measured **-0.37 GiB** — CoreML mmaps shards; don't size the
  resident set from `du`. The admission gate's file-size estimate is
  conservative by ~2×.
- **int4 does not plan-build on ANE.** Both `constexpr_blockwise_shift_scale`
  (int4) and `constexpr_lut_to_dense` (uint4) emit compile fine but fail
  `-14` on the proven `--layers-per-shard 1` layout too — it was never the
  shard size. int8 remains the working ANE quant.

### Direct e5rt path (mil_spec) — Oct 2026

The 4B ANE brain can now run **without CoreML**: `mil_infer`'s e5rt path
drives the same `.mlmodelc` shards directly through `aned` (Espresso) —
all 36 layer ops + 4 head ops in ONE execution stream, hidden ping-pong
buffers chained on-die, KV caches resident as inout ports.

- **Runtime:** `mil_infer::ane_pipeline::Pipeline` composes shards;
  `mil_infer::ane_decode::Decoder` runs the real decode loop (embedding
  row, per-position rope, causal+write masks, argmax). CLI:
  `milc ane decode <shard_dir> --tokens <a,b,c> --max-new N`.
- **Conformance:** identical token ids vs the MLModel path on test
  prompts; 36-layer hidden and KV cache contents bit-identical.
- **Engine swap:** `mil_ane_bridge` (cdylib `libBadAppleANEBridge.dylib`,
  built from `~/mil_spec`) exports the full `bad_apple_ane_*` ABI.
  `BADAPPLE_ANE_BRIDGE=<path-to-dylib>` selects it — `ane_core.rs`
  already prefers that env var. Verified via `ane_gen` end-to-end.
- **Baseline harness:** `tools/ane_conform.swift` (MLModel reference
  decode), `tools/ane_layer_probe.swift` (N-layer bisect), matched by
  `mil_infer` example `e5_conform`.
- **ane_conform gotcha:** head logits MLMultiArrays are channel-strided
  (vocab stride 32 on ANE) — argmax by the dim stride, never flat. The
  e5rt buffer is already packed (flat index = token id).
- **aned contention:** two ANE clients compiling shards concurrently can
  fail (`e5_compiler_compile`/`op_create` rc 11/13, or `-14` on the
  MLModel side) — retry sequentially; not a model problem.
- **-14 has two causes, don't conflate:** multi-layer shards (4 layers of a
  d=2560 model exceeds the plan builder) vs unsupported ops (sub-byte
  dequant). int8 + 1 layer/shard is the proven envelope.

## Mesh-brain (pipeline-parallel distributed inference)

One model split across trusted peers — layers partitioned by rank, hidden
states flow over TCP frames per token. Lets several smaller Macs pool memory
into a model class none could hold alone (a maxed 512 GB Studio already
carries ~671B-class 4-bit models solo; mesh-brain is for pooling machines
and surviving rank loss).

```bash
# Plan a layer split across N hosts
badapple mesh-brain plan --model <repo-id|dir> --hosts h1:8741,h2:8742 [--mem gb,gb]

# Build a rank's shard dir (rekeys layer indices, rewrites config.json
# num_hidden_layers, regenerates weight index, writes mesh_brain_rank.json)
badapple mesh-brain shard --model <repo-id|dir> --rank 0 --of 2 \
    --hosts h1:8741,h2:8742 --out /path/to/shard-r0

# Serve a rank (one engine process per rank, on each host)
BADAPPLE_SHARD_DIR=/path/to/shard-r0 badapple-engine   # listens on its rank addr

# Drive it from rank 0
badapple mesh-brain ping --to h1:8741
badapple mesh-brain status --hosts h1:8741,h2:8742
badapple mesh-brain ask --to h1:8741 --prompt "..." --max-tokens 64

# plan/shard write /var/lib/bad_apple/mesh_hosts.json — afterwards these
# work bare, the engine answers "is the mesh up" from it, and `forget`
# clears it
badapple mesh-brain status
badapple mesh-brain ask --prompt "..." 
badapple mesh-brain forget
```

Internals:

- `src/mesh_brain.rs` — planner, safetensors re-keying shard writer, TCP client.
- `src/platform/apple_desktop/apply_mesh_brain_patch.sh` — appends
  `badappleShard{Embed,Layers,Norm,Head}` extensions to vendored mlx-swift-lm
  model files (same-file extensions reach `fileprivate` members). Idempotent;
  wired into `build_bad_apple_menu_bar.sh` after `swift package resolve`.
  Covers Qwen2/3, Llama, Qwen3MoE, GLM4MOE(+Lite), DeepseekV3, GPTOSS.
- `MLXInference/Sources/BadAppleMLX/BadAppleShard.swift` — `BadAppleShardable`
  protocol + conformances, `BadAppleShardRuntime` (embed/layers/head ops,
  KV caches, TCP server+downstream link), wire framing
  `[u32 len][json header][raw tensor bytes]`.
- Daemon shard mode: `BADAPPLE_SHARD_DIR` env in `BadAppleEngineDaemon.swift`
  branches before normal engine load.
- Non-layer weights (embed/norm/head) ship on EVERY rank — MLX module
  loading is strict about declared params; layers are the only real split.
- Wire auth: per-connection mutual HMAC-SHA256 nonce challenge over the
  shared SLICKS secret (BADAPPLE_MESH_KEY > BADAPPLE_P2P_SECRET >
  BADAPPLE_SLICKS_KEY_PATH > /var/lib/bad_apple/slicks.key).
  BADAPPLE_MESH_AUTH=0 disables (debug only).
- Wire encryption: after the handshake every frame — header AND tensor
  payload — travels in one AES-256-GCM envelope
  `[u32 ctLen][nonce||GCM(u32 jsonLen||json||payload)||tag]`; the session
  key is SHA-256 of the shared secret (same derivation as P2P engram
  crypto, `P2PCipher` on the Rust side, CryptoKit `AES.GCM` on Swift).
  BADAPPLE_MESH_ENC=0 disables (debug only); requires auth on. Handshake
  frames stay plaintext so a peer without the secret cannot get past auth.
- Watchdog timers cancel dead conns (BADAPPLE_MESH_TIMEOUT, default 120s);
  transport failure mid-token resets the whole pipeline and retries once —
  KV caches can't be trusted after a dropped step.
- Verified live on one Mac: 2-rank 0.5B over loopback AND over the LAN
  interface, encrypted generation, wrong-key rejection, plaintext-client
  rejection, dead-peer fast error, restart recovery. `badapple cert`
  covers planning, shard metadata, ciphertext-on-wire, wrong-key
  handshake rejection, and dead-peer fail-fast.
- `badapple demo` prints the compact proof card; `badapple demo full`
  execs `demo_walkthrough.sh` (found at the runtime root — shipped in the
  package and app Resources; `BADAPPLE_DEMO_SCRIPT` overrides,
  `BADAPPLE_BIN`/`BADAPPLE_ENGINE_BIN` point it at non-default binaries).
  User-facing mesh doc: `MESH_BRAIN.md`.

## Air-gap certification

```bash
target/release/badapple cert
```

Returns a JSON summary and exits non-zero on any failed check. The same suite runs as `cargo test --release` via `tests/cert_suite.rs`.

P2P sync and HuggingFace hub are disabled by default for certification:

- P2P: set `BADAPPLE_P2P=1` in `com.badapple.mlx.plist` to enable link-local peer discovery.
- Delegated inference: `BADAPPLE_P2P_INFER=1` on the serving peer lets `badapple-p2p ask` borrow its engine (inference-only, off by default).
- HF Hub: `HF_HUB_OFFLINE=1` is set in `com.badapple.mlx.plist` so the MLX server loads only cached weights.

## Check performance

```bash
# live log
tail -n 20 /var/log/bad_apple_mlx_server.log

# memory pressure on macOS
memory_pressure

# benchmark the 5-prompt suite (avoid running right after a Rust/Swift build)
# because compile pressure can reduce tok/s by 25-40% on a 16 GB Mac.
time badapple --benchmark
```

## SLICKS 2.0 identity

The identity agent (`badapple-identity`) owns the Secure Enclave signing
context and runs as a user LaunchAgent. The Rust CLI and menu bar default to v2
when the agent socket is present.

```bash
# Socket and key paths
/var/run/badapple/identity.sock            # identity agent socket
/var/run/badapple/substrate_mlx.sock       # MLX daemon socket
/var/run/badapple/substrate.sock           # gatekeeper socket (default for CLI)

# Force SLICKS version
BADAPPLE_SLICKS2=1  target/release/badapple "prompt"   # v2 (Secure Enclave)
BADAPPLE_SLICKS2=0  target/release/badapple "prompt"   # v1 (HMAC)

# Restart the identity agent after changing the identity agent
rm -f /var/run/badapple/identity.sock
launchctl unload ~/Library/LaunchAgents/com.badapple.identity_agent.plist 2>/dev/null
src/platform/apple_bridge/install_identity_agent.sh
```

Look for log lines like:

```
[perf] 31 tokens @ 20.1 decode t/s (5.4 total t/s), draft_accept_ratio=58%, block_tokens=6, peak_memory=5.72 GB
```

## Native TTS

TTS is now provided by the native `badapple-tts` binary. It is built by
`build_bad_apple_menu_bar.sh` and installed by `install_badapple_platform.sh`
by default; no Python venv is required.

Install:

```bash
osascript -e 'do shell script "cd /path/to/bad_apple && src/platform/apple_bridge/install_badapple_platform.sh --install" with administrator privileges'
```

The platform plists are templates using `__BADAPPLE_ROOT__`, `__CONSOLE_USER__`, `__CONSOLE_HOME__`, and `__CONSOLE_GROUP__` placeholders. `install_badapple_platform.sh` renders them at install time, so the same release can be installed from any path and any user.

The default voice is the `Veracruz` preset: `BADAPPLE_TTS_VOICE=Veracruz` in
`com.badapple.tts.plist` and `com.badapple.menubar.plist`, with
`BADAPPLE_TTS_LENGTH_SCALE=0.98`. It resolves to Kokoro `af_heart` (`en-us`).
Empty, `Best`, and `Default` voice requests resolve to the configured default
voice. `Veracruz` is in the menu bar `availableVoices` list.

## Current generation settings

Set in `src/platform/apple_bridge/com.badapple.mlx.plist`:

- `BADAPPLE_DFLASH=0` — DFlash is off for this quant. DFlash's larger draft model is too heavy to beat the verification overhead, so plain `mlx-lm` is faster overall.
- `BADAPPLE_SPECULATIVE_DRAFT` — set to a cached MLX-LM draft model (e.g. `mlx-community/Qwen2.5-0.5B-Instruct-4bit`) or `auto` to scan the HF cache. Loaded at startup as the main model's draft and held resident across queries. The shipped `com.badapple.mlx.plist` arms it with the 0.5B; empty disables. `BADAPPLE_NUM_DRAFT_TOKENS` (default 2) sets proposals per verify round. Note: `draft_accept_pct` in `--json` metrics only populates for internal MTP heads, not external drafts — it reads 0.0 on this config.
- `BADAPPLE_PREFIX_CACHE=1` — on by default. `BadAppleInference` evaluates the stable persona/identity prefix once (probe via an in-system-message sentinel so the boundary is history-agnostic), checks the KV cache out per turn, verifies the boundary token-exact, and trims back after generation. Keyed by `modelId + head`; set `0` to disable. Metrics surface `prefix_cache` as `off`/`miss`/`warm`/`hit`. Measured ~47% lower wall time on short queries.
- `BADAPPLE_NUM_DRAFT_TOKENS=2` — number of tokens the draft model generates per verification step. Runtime command: `set draft tokens to 4`.

In `src/platform/apple_desktop/BadAppleEngineDaemon.swift` (the native `badapple-engine` daemon):

- `prefill_step_size=4096` and `max_kv_size=4096` are the code defaults, but `install_badapple_platform.sh` lowers them to `2048` on 8 GB and 16 GB Macs to stay inside unified memory. This is the live default on a 16 GB machine.
- System prompt is hot-reloaded from `prompt.txt`; keep it compact to minimize TTFT.

## Common gotchas

- `BAD_APPLE.md` is the live technical doc; keep it in sync with the architecture and the latest benchmark numbers.
- `BAD_APPLE_BUYERS.md` is the buyer-facing doc; commit it when the numbers change.
- The 4B voice bundle has been removed in favor of the unified main brain; do not reintroduce it.
- **Nested `for` ranges in `.cy` programs can clobber each other.** The pinned Coyote VM shares one `__hi` loop-bound slot across nested `for`-ranges, so the outer loop can read the wrong bound. Use `while` loops for nested iteration (see `coyote/cert.cy`).
- `cargo fmt --check` is now clean; run `cargo fmt` and `cargo build --release` after Rust changes.
- Verification: `cargo fmt --check && cargo clippy --release --tests && cargo test --release` must all pass before committing. There are 103 Rust unit tests and 15 integration tests across `tests/*.rs`.
- `cargo build --release` may emit a future-incompatibility warning from `block v0.1.6` (a transitive dep of `metal 0.29`). It cannot be fixed without migrating `metal` to `objc2-metal`.
- The Swift menu-bar build (`build_bad_apple_menu_bar.sh`) requires a full Xcode SDK with linkable `CoreAudioTypes` and `SwiftUICore` clients. On the stripped CLT `MacOSX26.5.sdk`, linking may fail with `ld: warning: Could not find or use auto-linked framework 'CoreAudioTypes'`. If this happens, install the matching Xcode and `sudo xcode-select -s /Applications/Xcode.app/Contents/Developer`.
- Natural-language tool invocation (e.g. "run shell ls /tmp") is driven by the explicit `<tool_call>` XML instructions and few-shot examples in `prompt.txt`. The model emits the block, the CLI prompts for approval, and the user replies `approve <id>` to execute.

## Phase 3 Resource Governor

- `target/release/badapple "flush vram"` clears the Metal allocation cache.
- `target/release/badapple "unload all models"` drops optional models.
- `badapple "flush vram"` and `badapple "unload all models"` are the CLI control phrases that the menu bar sends.
- The menu bar app (`Bad Apple.app`) runs a `MemoryGovernor` that polls `host_statistics64` every 2 s and listens to `DispatchSourceMemoryPressure` critical events. When memory pressure crosses the configured critical threshold (default 0.95, overridable with `BADAPPLE_MEMORY_CRITICAL`), it automatically purges VRAM and unloads optional models.
- Build the menu bar app with `src/platform/apple_desktop/build_bad_apple_menu_bar.sh` and install the persistent agent with `src/platform/apple_desktop/install_menu_bar_agent.sh`.

## Phase 4 Agent OS Control Center

- The web dashboard is served by `badapple-dashboard` on port 8787. The runtime
  `tier` toggle is available from the CLI: `fast tier on` / `fast tier off`.
  Working memory can be read/written via `read_working_memory` and
  `write_working_memory` tools.
- The web dashboard now provides a full Control Center (`/control`) with Overview,
  Memory, and Workshop tabs. The native Swift menu bar persona editor remains a
  separate native interface.
- Fast tiering is controlled by the `BADAPPLE_FAST_TIER` setting in
  `com.badapple.mlx.plist`, the CLI `fast tier on`/`off`, and the menu bar
  `Fast Tier Only` toggle. When on, simple math, identity, time, and greeting
  queries route to the 0.5B fast model.
- macOS Shortcuts can be listed/run through `list_shortcuts` and `run_shortcut`
  tools and the menu bar `Tools > Run Shortcut...`/`List Shortcuts`.

## Lint

```bash
cargo fmt --check
cargo clippy --release
```

## Phase 5 Local Intelligence Mesh

- Autopilot: the menu bar `Tools > Autopilot` toggle. When on, destructive tools
  run without approval prompts.
- Workspace / project mode: the menu bar `Mesh > Set Workspace...`/`Open Workspace`.
  Adds workspace context to prompts.
- P2P encrypted sync: `target/release/badapple-p2p <peers|sync|models|send <peer_addr:port> <model_id>|receive|pull <peer_addr:port> <model_id>>`. Link-local UDP/TCP and dedicated AES-256-GCM model transfer stream, off by default for air-gap certification.
- macOS Shortcuts: the menu-bar Aqua helper runs in the Aqua session and serves
  `/var/run/badapple/aqua_helper.sock`. `list_shortcuts` and `run_shortcut` proxy
  through the helper, so they work even though the daemon is not in a GUI session.

## Model registry and P2P (latest)

- Self-hosting model registry with first-class Rust CLI:
  - `badapple model list`, `badapple model scan`, `badapple model info <id>`
  - `badapple model use <id>`, `badapple model verify [id]`
  - `badapple model add <path> [id]`, `badapple model remove <id>`
  - `badapple model recommend`
- The model registry records SHA-256 fingerprints, signs manifests with the Secure Enclave, and verifies on demand.
- The MLX server reads `BADAPPLE_MAX_KV_SIZE` and `BADAPPLE_PREFILL_STEP_SIZE` (default 4096). Lower `BADAPPLE_MAX_KV_SIZE` to 1024-2048 before loading 32B+ models to stay within unified memory.
- The model registry includes 9B, 32B, 70B, and 1.5B options with memory guidance.
- P2P model manifest and encrypted chunked file transfer with Rust CLI:
  - `badapple-p2p peers`, `badapple-p2p sync`, `badapple-p2p models`
  - `badapple-p2p send <peer_addr:port> <model_id>` serves a model and prints the pull address
  - `badapple-p2p receive` starts a transfer server on `BADAPPLE_P2P_TRANSFER_PORT` (default 9878)
  - `badapple-p2p pull <peer_addr:port> <model_id>` pulls the model from a listening peer
  - `badapple-p2p ask <peer_addr:port> <prompt>` delegates a query to a peer's
    engine over the same encrypted channel. Serving is opt-in via
    `BADAPPLE_P2P_INFER=1` on the peer's side (off by default); the serving
    daemon runs the prompt through an inference-only path — no meta commands,
    no tools, no approvals — and attests it as `delegated_query` /
    `delegated_response` on the serving machine's ledger under the
    requester's peer label. Prompt cap 32 KiB, token cap 2048.
  - Transfers use AES-256-GCM over a dedicated TCP stream with per-chunk ACKs, resume support, and SHA-256 verification.
- P2P is off by default. Enable with the menu bar `Mesh > P2P Sync`.
- Consumer install: Homebrew Cask
  (`brew tap savageAZfck/bad-apple https://github.com/savageAZfck/homebrew-bad-apple && brew install --cask bad-apple`)
  or download the public release `Bad_Apple-<version>-unsigned.zip` from
  `savageAZfck/bad-apple-releases` and run `sudo ./install.sh`.
- Legacy unsigned app-only zip: double-click `Install Bad Apple` from an older
  release zip, or run `src/platform/apple_desktop/install_badapple.sh`.
- First-run onboarding and plain-English Status window in `BadAppleMenuBar.swift`.

## Latest features (new)

- Streaming chat: POST /api/chat with `{"prompt": "...", "stream": true}` returns Server-Sent Events (tokens, tool calls, done, error).
- `badapple cert` exposes the air-gap certification suite from the command line with a JSON summary.
- Workspace file watching is now wired into the daemon: setting a workspace starts a native FSEvents watcher and auto-`index_documents` on changes, without approval prompts.
- Real speculative-decoding acceptance is reported in daemon metrics (`draft_accept_pct`) from `GenerateCompletionInfo.proposedDraftTokens` / `acceptedDraftTokens`.
- P2P `send` and `receive` support symmetric encrypted model transfer (chunked, ACKed, SHA-256 verified).
- `badapple-mcp` supports `stdio`, `socket`, and `sse` transports. The HTTP+SSE transport (`badapple-mcp sse [addr]`) exposes `GET /sse` and `POST /message` so external MCP clients can connect over HTTP.
- Vault CLI is now available: `badapple vault get|set|remove|list|import`.
- MCP marketplace is now available via `badapple mcp list|add|remove|install|uninstall|start|stop|status|init`. The catalog is stored at `BADAPPLE_MCP_CATALOG_PATH`.
- The full unsigned release package builds successfully with `src/platform/apple_desktop/package_full_release.sh` (output `target/release/Bad_Apple-<version>-full-unsigned.zip`).
- Signed packaging is supported via `src/platform/apple_desktop/package_signed_release.sh` with `CODESIGN_ID`. Self-signed dev certificates can be created with `src/platform/apple_desktop/create_dev_signing_cert.sh`. Notarization requires an Apple Developer ID.
- Workspace file watching, MCP marketplace, dashboard ambient context, and ocular screen-stream endpoints are now available. Automatic fact extraction is available through the dashboard's Memory tab and `/api/memory/facts/extract`.
- The web dashboard is served by `badapple-dashboard` on port 8787. The Swift
  menu bar persona editor and full control-center UI are not currently available
  from the web.
- `curious_self_improve` is a native tool that runs a bounded self-check (cert suite, doctor, output firewall, git status, and source TODO/FIXME/HACK/XXX scan) and writes a proposal note to `~/.bad_apple/notes/proposed_patches/`. Trigger it with `target/release/badapple "curious check"`.
- Curious autopilot: it is wired to the same toggle as autopilot. When autopilot is on, the engine runs `curious_self_improve` on a loop. Set the interval in seconds with `BADAPPLE_CURIOUS_INTERVAL` (default 3600; 0 disables). `BADAPPLE_CURIOUS_IDLE_SECONDS` (default 900) gates each pass on user inactivity — the 14B pass evicts the user's prefix cache, so Curious only runs when the owner is away.
- Tool prompts are now generated in plain English with a concrete `<tool_call>` example for each relevant tool, and the executor recognizes common small-model tool-name misnames (e.g. `add_output_firewall_pattern` -> `update_output_firewall`, `run_diagnostics` -> `self_audit`).
- Self-introspection tools: `self_history` (tails `ledger.jsonl`, `~/.bad_apple/ify/findings.jsonl`, and `badapple strategy list`; args `source`/`limit`/`filter`) and `system_inventory` (hardware/storage/power/processes/logs/thermal via bounded subprocesses; serials/UUIDs stripped) are read-only and approval-free in `policy.yaml`. Like `self_audit`, they also run deterministically on user phrases (`wantsIntrospection` in `BadAppleEngine.swift` — "what happened", "your history", "system inventory", "what's running"), then the model voices the records in first person; this bypasses flaky local `<tool_call>` emission for unfamiliar tool names.
- Ambient context is injected as `Your senses (live ambient state ...)` so the model attributes screen/hearing/thermal lines to its own perception rather than anonymous data.
- Approval-tier responses (`tier: "approval"`) are never stored in the semantic cache — otherwise an identical re-ask replays a stale one-time approval ID. The cache file is `/var/lib/bad_apple/semantic_cache.json`; stale entries can be pruned by filtering the JSON list.
- `capabilities` tool (`BadAppleTools.swift`): self-model report enumerating senses (hearing/thermal/vision/speech freshness), memory stores, integrity layer, tool surface, and kill-switch state — all read from live files/sockets. Deterministic trigger: `wantsIntrospection` phrases like "organ status", "sense status", "capabilities report". Generic "what can you do" stays with `metaResponse`.
- Pending approvals persist to `~/.bad_apple/pending_approvals.json` (24 h TTL) — `approve <id>` survives daemon restarts.
- Curious autopilot is debounced (`min(interval, 600s)` cooldown on `lastCuriousCheck`) and proposals are deduped by SHA-256 signature in `~/.bad_apple/notes/proposed_patches/.last_proposal_sig` — identical findings are not re-filed.
- The phone-number redaction rule in `BadAppleSecurity.swift` requires a separator/parens/country code — bare 10-digit runs (epoch timestamps) no longer redact as `[REDACTED_PHONE]`.

## New web UI (SPA) and native splash

- The dashboard is now a single-page app served from `web/index.html` with a unified sidebar, dark design system, and responsive layout.
- Routes: `/` (Dashboard), `/chat`, `/persona`, `/models`, `/agents`, `/ambient`, `/control`, `/mcp`, `/settings`, `/logs`, `/splash`.
- Static assets live in `web/static/` (styles.css, app.js) and are served by `DashboardHandler`.
- Chat view: streaming markdown, code blocks, tool-call cards, generated-image preview, scroll-to-bottom, auto-resize textarea.
- Settings view: workspace setter, MCP server list/add/remove, active models, runtime toggles (autopilot, fast tier, P2P).
- Dashboard view: status cards, P2P peers, latest perf, log tail.
- Control center (`/control`): Overview tab (runtime status, toggles, audit/cert/doctor, workspace, working memory), Memory tab (working memory, fact bank, automatic extraction, directory indexing), and Workshop tab (persona and custom tool creation/editing/activation).
- MCP marketplace (`/mcp`): install from catalog, register custom servers, list tools, invoke tools.
- Onboarding modal shown once for new browsers.
- Native boot splash: `BadAppleSplashWindow` in `BadAppleMenuBar.swift` shows a progress bar on macOS app launch and auto-closes.

## Dashboard/chat UX (latest)

- Chat: conversation history saved in localStorage, new-chat, edit/retry/delete per message, copy code-block button, prompt suggestion chips, drag-and-drop file/image upload.
- Dashboard: live canvas chart for memory % and decode tokens/s, MCP server status, recent tool calls from ledger.
- Settings: model selector (list/switch), MCP tool invocation UI, theme toggle, runtime toggles, workspace, MCP marketplace.
- Global: light/dark theme, keyboard shortcuts (`?` help, Cmd/Ctrl 1-5 views, Cmd/Ctrl N new chat, Cmd/Ctrl Enter send, Esc close modals), onboarding + guided tour.

## Production readiness

- No hardcoded `/Users/savag3` or dev paths remain in source. LaunchAgent plists use `__REPO_ROOT__` and `__HOME__` placeholders that installers substitute at install time.
- `package_full_release.sh` excludes dev artifacts (`.cargo`, `.DS_Store`, `state.*`, `state-backup*`, `sapient_agi_soul*`, `test_*.wasm`, `test_cage`, `wild_workspace`, `strategy_db`, `data`, `voices`, `curriculum`, `com.badapple.substrate*` legacy plists, and `install_daemon.sh`).
## v0.1.7 — Event-driven Curious with runtime self-repair

- `self_audit` now reports `runtime` health and a ranked `repairs` list.
- `repair_runtime_issue` is a bounded tool that can create data files and
  `launchctl bootstrap` user agents. It refuses unknown or unsafe repairs.
- `curious_self_improve` attempts safe runtime repairs first, records the
  results, then falls back to a source patch.
- The Curious autopilot loop wakes on `BadAppleCuriousTrigger` notifications
  (startup, model-load failure, missing blocklist, `self_audit` repairs) in
  addition to its base timer.
- Menu bar `autopilot` toggle is kept in sync with `~/.bad_apple/autopilot_level`.

## v0.1.6 — Curious becomes the product

- Patches are now verified against `cargo fmt`, `cargo clippy --release --tests`,
  `cargo build --release`, and `cargo test --release` before they are considered
  applied. Failed patches are automatically rolled back from their backup.
- Curious autopilot levels: `off`, `suggest`, `safe-apply`, `full`.
- Curious feedback store at `~/.bad_apple/curious_feedback.json` and few-shot
  accepted-patch examples are included in the prompt.
- `POST /api/autopilot` and `POST /api/curious_trigger` let the dashboard read
  and set the autopilot level and run a one-shot Curious check.
- Control Center Curious tab shows autopilot level, status badges, diff viewer,
  and Rollback/Archive/Apply actions.
- `self_audit` includes a runtime health check (app install, daemon/agent load,
  blocklist) so Curious can propose self-repair patches.
- Curious build log at `~/.bad_apple/CURIOUS.md` records every applied and failed
  patch.
- Autopilot patch policy protects `BadAppleConversation.swift`, `BadAppleTTS.swift`,
  `badapple-dashboard.rs`, and `lib.rs` in addition to the core engine files.

## v0.1.5 — Control Center tabs, Curious, MCP, CSRF, and consumer packaging

- The web Control Center at `/control` now has six tabs: Overview, Memory, Models,
  MCP, Curious, and Workshop.
- Dashboard data paths were unified with the engine: personas, custom tools, and
  Curious proposals all live under `~/.bad_apple/`.
- Model listing/switching/verification and MCP server add/remove are now available
  from `/control` as well as the standalone `/models` and `/mcp` pages.
- `POST /api/curious_proposals` with `action: list|apply|reject|dismiss|archive`
  provides human-in-the-loop review of Curious autopilot proposals.
- `POST /api/workshop/preview` and `POST /api/workshop/preview_tts` return
  system-prompt, roast-bank, and TTS previews for a persona.
- `GET /api/csrf` and the `X-CSRF-Token` header protect mutating `/api/*` routes
  from cross-site requests.
- `badapple-dashboard` and the `web/` Control Center assets are bundled into the
  app bundle (`Bad Apple.app/Contents/Helpers/badapple-dashboard` and
  `Contents/Resources/web/`) and included in the release packages.
- A new LaunchAgent `com.badapple.dashboard` is installed automatically by
  `install_badapple_platform.sh`. It binds to `127.0.0.1:8787` and loads the
  bundled web assets, so the consumer build serves `/control` without a repo
  checkout.
- Install the dashboard agent manually after `/Applications/Bad Apple.app` exists:
  ```bash
  src/platform/apple_desktop/install_dashboard_agent.sh
  launchctl print gui/$(id -u)/com.badapple.dashboard
  ```
- Consumer unsigned release (self-contained, no repo checkout):
  ```bash
  src/platform/apple_desktop/package_minimal_release.sh
  ```
  Produces `target/release/Bad_Apple-<version>-unsigned.zip` (Homebrew cask
  artifact) and `Bad_Apple-<version>-full-unsigned.zip` (legacy updater package).
- App-only zip (for people with a repo checkout):
  ```bash
  src/platform/apple_desktop/package_unsigned.sh
  ```
  Produces `target/release/Bad_Apple-<version>-app-unsigned.zip`.

## v0.1.4 — Control Center, Memory, and Workshop

- The web Control Center at `/control` now has three tabs: Overview, Memory, and Workshop.
- New dashboard API routes (all under `/api` and behind `BADAPPLE_DASHBOARD_TOKEN` bearer auth and CSRF):
  - `POST /control` for runtime toggles and actions (`kill switch`, `resume`, `autopilot on/off`, `fast tier on/off`, `private mode on/off`, `airgap on/off`, `flush vram`, `unload all models`, `set workspace ...`).
  - `GET /snapshot`, `GET /tail`, `GET /ledger`, `GET /audit`, `GET /cert`, `GET /doctor`, `GET /voice`, `GET /capabilities`.
  - `GET/POST /workspace`, `GET/POST /working_memory`.
  - `GET/POST/DELETE /memory/facts`, `POST /memory/facts/extract`, `POST /memory/facts/index`.
  - `GET/POST /workshop/personas`, `GET/DELETE /workshop/personas/:id`.
  - `GET/POST /workshop/custom_tools`, `GET/DELETE /workshop/custom_tools/:id`, `POST /workshop/custom_tools/:id/run`.
  - `GET/POST /mcp_servers`, `GET /mcp_registry` as compatibility aliases for `/mcp/servers`.
- Automatic local fact extraction: `POST /memory/facts/extract` with `text` or `path` (path must be inside home, `/tmp`, `/var/tmp`, or the workspace). The local main GPU model extracts JSON `subject-predicate-object` triples and they are appended to `/var/lib/bad_apple/memory_graph/facts.json`.
- `POST /memory/facts/index` walks a directory up to depth 4 and 50 text files and extracts facts from each.
- Persona Workshop saves to `~/.bad_apple/personas.json` and seeds from `personas.json` in the repo. The engine reloads personas before switching, so new workshop personas are active immediately.
- Custom Tool Workshop saves declarative shell / AppleScript / macOS Shortcut definitions to `~/.bad_apple/custom_tools.json` and runs them with argument interpolation (`{{1}}`, `{{2}}`, ...).
- `inference` agent call now accepts `system_prompt` and `temperature` parameters; the dashboard uses `temperature: 0` for deterministic structured generation.
- `BadAppleEngine.generate` now accepts an optional `temperature` parameter (default `0.6`). A new `generateRaw` method bypasses persona, ambient context, and cache for structured tasks.

- CI-style suite:
  ```bash
  cargo fmt --check && cargo build --release && cargo test --release
  ```
- Full release package:
  ```bash
  src/platform/apple_desktop/package_full_release.sh
  ```
  Produces `target/release/Bad_Apple-<version>-full-unsigned.zip`.
- Build dependencies are managed by `Cargo.lock` and the Swift package
  dependencies. No additional language runtimes are required.
- Support diagnostics:
  ```bash
  target/release/badapple --doctor
  ```
  Prints a redacted report of host, binaries, sockets, launchd jobs, and model cache.
- Signed / notarized release:
  ```bash
  CODESIGN_ID="Developer ID Application: ..." \
  APPLE_ID="..." \
  APPLE_TEAM_ID="..." \
  APPLE_APP_PASSWORD="..." \
  src/platform/apple_desktop/package_signed_release.sh
  ```
  See `SIGNING.md` for the full code-signing and notarization path.
- CI: `.github/workflows/ci.yml` runs `cargo fmt`, `cargo clippy`, `cargo build`, `cargo test`, and the full release package on every push/PR.

## Distribution packaging

- Drag-to-Applications DMG:
  ```bash
  src/platform/apple_desktop/package_dmg.sh
  ```
  Produces `target/release/Bad_Apple-<version>.dmg` with `Bad Apple.app`,
  the platform tree, an `Applications` alias, and an `Install.command` that
  copies the app to `/Applications` and installs the system LaunchDaemons.

- Homebrew Cask tap:
  ```bash
  src/platform/apple_desktop/package_homebrew_cask.sh
  ```
  Generates a local tap in `target/release/homebrew-bad-apple` from the
  canonical `homebrew-bad-apple/Casks/bad-apple.rb`. The canonical tap is
  configured for a GitHub release; the local tap points at the freshly built
  unsigned zip for testing:
  ```bash
  brew tap local/bad-apple ./target/release/homebrew-bad-apple
  brew install --cask bad-apple
  ```

## Lazy main-model loading

- Set `BADAPPLE_LAZY_MAIN_MODEL=1` in `com.badapple.mlx.plist` to skip loading
  the main brain at daemon startup. The first non-fast-tier request calls
  `_ensure_main_model()` and loads the brain on demand.
- `BADAPPLE_FAST_TIER=1` keeps simple queries (math, time, identity, greetings,
  `ping`, jokes, thanks) on the fast tier so the UI is responsive while the
  main model is still absent.
- When lazy mode is on and `BADAPPLE_FAST_MODEL` is unset, the fast tier falls
  back to the cached `mlx-community/Qwen2.5-0.5B-Instruct-4bit` model.
- The `runtime_status` dashboard payload now includes `main_model_loaded` and
  the health `main_model` readiness reflects the lazy state.

## Background model manager

- The background model manager tracks four models: `main_9b`, `fast_0.5b`,
  `vision_2b`, and `flux_4b`. Each has download status (`missing`, `queued`,
  `downloading`, `cached`, `loaded`, `error`) and progress.
- Downloads are disabled by default. Set `BADAPPLE_ALLOW_DOWNLOADS=1` to enable
  them.
- The manager temporarily overrides `HF_HUB_OFFLINE=1` only inside the download
  thread, so the rest of the daemon stays air-gap certifiable by default.
- Use `badapple model list|scan|info|use|verify|add|remove|recommend` from the
  CLI, or the menu-bar model selector, to manage and pre-download models.

## `tools/` and generated artifacts

- `tools/` was gitignored for a long time under a stale "Generated tool sandbox
  files" rule that no longer matched reality -- if you add real, reusable
  scripts there, check `git ls-files tools/` actually tracks them, not just
  that they exist on disk.

## MLX daemon lifecycle and memory

- The Swift `badapple-engine` daemon installs `SIGTERM`/`SIGINT` handlers that
  cancel the run loop gracefully. Do not remove this: without it,
  `launchctl unload`'s SIGTERM kills the process at the OS level and can leak
  Metal resources or leave stale sockets.
- The daemon sets the MLX memory/cache limit at startup to
  `device_info().maxRecommendedWorkingSetSize` (Apple's own guidance for this
  GPU) rather than MLX's default of 1.5x that value. On a 16 GB Mac the default
  lets the daemon claim ~15.2 GB, leaving under 1 GB guaranteed for the OS and
  everything else. Don't remove this, and don't hardcode a GB value if you
  touch it -- `device_info()` scales correctly across different Macs.
- `draft_accept_ratio=0%` in the `[perf]` log line does **not** by itself
  mean speculative decoding is active and failing -- it reads exactly 0%
  whenever the draft model is `None` too (the default: neither
  plist sets `BADAPPLE_SPECULATIVE_DRAFT`). Grep the log for
  `[speculate] draft model loaded` to confirm whether a draft model
  actually loaded before concluding anything about acceptance rates.
- If a benchmark shows Bad Apple slower than expected, check `top`'s
  `PhysMem` line (compressor size, "unused" figure) and `vm_stat`'s
  cumulative Swapins/Swapouts before assuming it's a code bug -- this dev
  Mac has 16 GB total and routinely runs low on genuinely free memory with
  an IDE/agent session open alongside the model, which alone is enough to
  explain a real, reproducible slowdown that isn't Bad Apple's fault.
- The menu bar streams chunked TTS through the native `badapple-tts` Unix socket (`/tmp/badapple_tts.sock`); each chunk is played with `afplay`.

## Cognitive architecture validation

- The `connectome`, `hyperdimensional_core`, and dual-process `governor` modules
  were removed from the compiled product; no cognitive architecture benchmark is
  currently available.
- Benchmarking is available via `target/release/badapple --benchmark` and the
  `--json` streaming output. Use `BADAPPLE_FAST_TIER` to compare the 0.5B fast
  tier against the main GPU model (shipped default Qwen3-8B-4bit).
- Metrics captured per query: latency, token count, decode tok/s, tier, and
  `draft_accept_pct`. Results print as a comparison table and can be saved as JSON.
  (`target/release/badapple`) or on `PATH`. Each query has a 120 s timeout.

## Model versioning

The main brain is loaded by repo name (`BADAPPLE_MAIN_MODEL`, e.g.
`caiovicentino1/Qwen3.5-9B-HLWQ-MLX-4bit`) in `badapple-engine`. Loading
by repo name alone resolves to whatever commit HuggingFace currently serves as
`main`, so an upstream update or yank can swap the weights without notice. That
silently breaks the semantic-cache embeddings, token vectors, and ANE shard
manifest, which are all pinned to a specific snapshot.

To prevent this, the Swift MLX daemon pins to a revision when loading the model:

- `DEFAULT_MODEL_REVISION` (constant in the Swift MLX daemon) is the
  hardcoded fallback. It currently defaults to `"main"`; **replace it with an
  actual commit hash** for production pinning.
- `BADAPPLE_MODEL_REVISION` (env var, exposed in
  `src/platform/apple_bridge/com.badapple.mlx.plist`) overrides the constant at
  runtime. An empty/unset value falls back to `DEFAULT_MODEL_REVISION`. Set it to
  a branch, tag, or 40-char commit hash to pin a specific snapshot.

After every load, `_verify_model_integrity()` computes a SHA-256 of the loaded
model's `config.json` and logs it. The hash is persisted to
`/var/lib/bad_apple/model_config_hash.json` (next to the semantic cache). On the
next load, if the hash no longer matches, the daemon logs a warning that the
semantic cache, KV cache, and ANE shard manifest may be stale and should be
cleared. The check is best-effort: a missing or unreadable `config.json` is
logged and skipped, never blocks startup.

To pin a model after first download, capture the current commit hash from the HF
cache snapshot dir (`~/.cache/huggingface/hub/models--<org>--<model>/snapshots/`)
and set `BADAPPLE_MODEL_REVISION` to it, then restart the daemon.

## Swift-native MLX runtime

- The native inference package is `src/platform/apple_desktop/MLXInference`.
  Build its checks with `swift run -c release BadAppleMLXSelfTest` from that
  directory.
- `mlx-swift` 0.31.6 embeds MLX core 0.31.1 and requires the matching
  `mlx-metal==0.31.1` `mlx.metallib`. The menu build caches the verified shader
  at `~/.cache/badapple/mlx-metal-0.31.1/mlx.metallib` and packages it beside
  `libBadAppleMLX.dylib` under `Contents/Libraries/`.
- Do not put the bare MLX dylib in `Contents/Frameworks/`; AppKit treats entries
  there as framework bundles during Accessibility loading. Keep both the dylib
  and metallib in `Contents/Libraries/`.
- Local builds use a deep ad-hoc signature even when `BADAPPLE_NO_SIGN=1` so
  macOS validates all nested MLX code consistently.
- Before replacing `/Applications/Bad Apple.app`, unload the menu LaunchAgent;
  reload it only after replacement. macOS launchd records a launch constraint
  for the prior code hash and otherwise enters a restart/rejection loop.
- Do not launch permission-sensitive builds through an IDE automation process
  when testing TCC prompts. macOS may attribute the permission request to the
  responsible IDE process instead of Bad Apple. Use the registered LaunchAgent.
- A successful native smoke test logs `Native Swift MLX engine loaded` and a
  Swift audit-ledger response with a nonzero `tps` value.

## Standing rules

- **Never turn autopilot off** (`autopilot off`, `set_autopilot:false`, or `autopilot: false` in `/var/lib/bad_apple/policy.yaml`) unless the user explicitly asks. Autopilot-off makes every state-changing tool stall behind the human gate, which silently contaminates conformance batteries and any verification run — the organism's real exam posture is autopilot on with the council deciding. If a test needs gating verified, test the gate and immediately restore `autopilot on`, and prefer persisting `autopilot: true` in policy.yaml since the CLI toggle is runtime-only and lost on engine restart.

## Latest hardening (this session)

- Native runtime regression tests now require `BadAppleSecurity.swift`: `xcrun swiftc -swift-version 5 src/platform/apple_desktop/BadAppleNativeRuntime.swift src/platform/apple_desktop/BadAppleSecurity.swift tests/test_badapple_native_runtime.swift -o /tmp/badapple-native-runtime-tests && /tmp/badapple-native-runtime-tests`.
- Compressed pages still occupy physical memory. Do not add `compressor_page_count` to model-admission headroom. A successful build or doctor report does not verify model loading or the menu-bar voice path.
- Voice helper regression tests: `xcrun swift tests/test_badapple_cli_stream.swift`. They extract the actual streaming method and test process errors, UTF-8 splitting, timeouts, and output-drain races without Python.
- The minimal packager accepts `CARGO_TARGET_DIR` and `BADAPPLE_SKIP_BUILD=1`, refuses existing output artifacts, and produces the normal ZIP, an identical-payload legacy `-full-unsigned.zip`, and `checksums.txt`. The full archive uses a `Bad_Apple-<version>-full/` root for 0.1.1 updater compatibility; never substitute a renamed normal ZIP.
- The packaged installer places runtime files under `/Library/Application Support/Bad Apple/runtimes/<version>.<unique>`, retaining backups. The Homebrew preflight runs its `--stop-menu` option before the app artifact is replaced.

- `badapple-dashboard` now supports optional bearer-token auth via `BADAPPLE_DASHBOARD_TOKEN`. When set, all `/api/*` endpoints require `Authorization: Bearer <token>`; static/index routes remain open. The dashboard still binds to loopback only by default.
- `BadAppleTools` exposes a new `self_audit` tool. When approved, it runs `badapple cert` and `badapple --doctor` and returns a JSON summary. It is wired into the tool keyword map for prompts like "run a self audit", "health check", or "cert suite".
- `BadAppleTools` now has `inspect_output_firewall` (read-only) and `update_output_firewall` (add/remove a pattern and reload) tools. The engine injects its live `BadAppleOutputFirewall` instance into the tool executor so the model can inspect and update `/var/lib/bad_apple/blocklist.txt` at runtime.
- `badapple-p2p` no longer has any hard-coded fallback secret. `BADAPPLE_P2P_SECRET` must be at least 32 bytes, or `BADAPPLE_SLICKS_KEY_PATH` must point to a non-empty key file. P2P output directories are validated to be absolute, `..`-free, and under `/var/lib/bad_apple` or `~/.bad_apple`.
- `BadAppleTools.runShell` blocks execution-spawning `find` arguments (`-exec`, `-ok`, `;`, `{}`, `-delete`, `xargs`), and `runAppleScript` rejects additional bypass patterns (`do javascript`, `open location`, `keystroke`, `key code`, `current application`, `current application's`).
- `BadAppleModelManager` no longer forces `HF_HUB_OFFLINE=0` during downloads; the daemon's `set_allow_downloads` handler defaults to off and respects the configured policy.

## ANE 14B split-brain (experiment — superseded)

> Historical: the 14B GPU+ANE split was an experiment. The live setup is the
> Qwen3-8B (GPU, MLX) + Qwen3-4B (ANE) dual brain — see "Lessons from the
> Qwen3-8B + Qwen3-4B two-brain rollout" above. Notes below are kept as
> reference for the mesh/ANE-tail machinery.

- `src/bin/badapple-aneconvert-legacy.rs` — write-mask (ios19-protocol) emit grafted with a dequant read path for MLX 4-bit checkpoints. This emit (commit `5467846` lineage) is the one that plan-builds reliably and produced the deployed `qwen3b_v2` artifacts.
- **Quant scales/biases are BF16, not F16** — `dequant_mlx_q4` must decode them with `half::bf16`. Reading as f16 silently poisons every weight (deterministic garbage logits). Nibble order is LSB-first (`(word >> 4*j) & 0xF`), `w = scale*q + bias`, `scales[r][i/group]`.
- ANE plan-build `-14` is *cumulative and byte-driven*: fp16 shards (~660 MB) fail past ~17 loads; **int8 shards (~330 MB) plan 20+ clean** — verified with a 20-shard tail. `.all` compute units can't plan this graph — only `cpuAndNeuralEngine` (rawValue 3) works.
- ANE rank server: `badapple-ane-rank` speaks the mesh `step` protocol (`serve_ane_tail` in `mesh_brain.rs`) via new bridge export `bad_apple_ane_forward_hidden`. Manifest validator requires layers relabeled contiguous from 0 (`tail_manifest.json`).
- `examples/mesh_shard.rs` builds rank dirs with explicit layer ranges; `examples/mesh_step.rs` sends a one-shot hidden step for bisecting.
- 14B split topology verified end-to-end: GPU rank 0 `layers 0-20` (MLX, `:8741`, `--embed --next 8744`) → ANE rank 1 `layers 20-40` relabeled (`:8744`, has head, 20 int8 shards). Artifacts: `ane_artifacts/qwen14b_tail/` + `ane_artifacts/q14_gpu_prefix/`. Bring-up: `tools/mesh14_up.sh` (idempotent, `--down` to stop). `/tmp` is NOT durable — artifacts were lost once to a reboot already.
- **Always convert ANE tails with `--weight-bits 8`**: fp16 tail weights (~660 MB/shard) push the 16 GB box into swap thrash (~15 s/token). int8 row-quantized (~330 MB/shard) decodes ~0.2 s/tok per shard and end-to-end runs ~1.5 tok/s without thrashing.
- `badapple mesh-brain ask --to 127.0.0.1:8741 --prompt ... --max-tokens N` drives the whole mesh; verified "Paris" / "H2O" through the seam.
- **Daemon integration (verified)**: `BadAppleInference.loadModel(from:)` detects a rank-0 `mesh_brain_rank.json`, pings the endpoint at load (dead mesh → `modelLoadFailed`), loads the tokenizer standalone, and routes `generate` through `MeshBrainLink` — public APIs unchanged. `switchMainModel` resolves a custom model's registered `local_path` and loads it directly (bypasses the Hub downloader). Custom profiles are persisted across daemon restarts (`PersistedState.profiles`; pre-fix state files get a synthesized profile from `local_path`).
- The rank-0 dir must live under the HF cache root (`addModel` jails paths there) — `~/.cache/huggingface/hub/q14-mesh/model` in this deployment. Register: `badapple model add <dir> q14_mesh mesh14/local`, then `badapple model use q14_mesh`. Verified end-to-end: daemon query → rank 0 → ANE tail → "Tokyo".

## Mesh hardening (post-integration session)

- **`markLoaded` self-deadlock**: it held the manager's non-recursive `NSLock` then called `verifyProvenance`, which re-takes the same lock (lines ~944/~1015) — the task blocks on itself forever and wedges `modelOperationGate`, so every model op hangs silently. Provenance now runs AFTER the lock is released (`BadAppleModelManager.swift` `markLoaded`). `NSLock` is not recursive — any `lock.lock(); defer` scope that calls another locking method on the same manager is a latent deadlock; check callers before adding lock-taking helpers.
- **Audit ledger `lastHash()`** used to read+split the ENTIRE `ledger.jsonl` (29 MB/87k lines) on every `append()` under the ledger lock — startup audit bursts convoyed every other subsystem behind minutes of string splitting. It now tail-reads a 1 MiB window and only falls back to a full read if the tail line can't parse (`BadAppleSecurity.swift`).
- **Mesh timeout budget must count the PROMPT, not just max_tokens**: rank0→tail `step` budget is `meshTimeout + rows*4` (`BadAppleShard.swift`); daemon→rank0 `generate` budget is `meshTimeout + promptTokens*0.5 + maxTokens*30` (`BadAppleInference.swift`). A fixed or token-only budget kills multi-thousand-token prefills mid-flight.
- **CLI/gatekeeper 15-min walls**: `bad_apple_ipc.rs` and `gatekeeper.rs` upstream both had `Duration::from_mins(15)` — cold mesh queries legitimately exceed it. Now `BADAPPLE_CALL_TIMEOUT_MINS` (default 45) on both.
- **ANE tail context floor**: the deployed manifest's `seq_len` bounds `position`; a prompt longer than seq_len pushes `position` past the mask horizon → CoreML raises an NSException → unwinds across the Rust FFI → `panic_abort` shows as `entered unreachable code` at `panic_abort.rs:28` (ANY foreign exception reads this way with `panic="abort"`). `forwardHidden` now bounds-checks `rows <= sequenceLength - position` and returns nil (clean error) — sibling paths already had the check. Tail reconverted `--seq-len 8192` because the persona system prompt is ~4k tokens.
- **Prefix-continuity**: rank0 keeps `prefilledIds`, diffs each new prompt against them, sends a `rewind` op (reuses `bad_apple_ane_rewind` FFI; `frame.token` = target position) and `KVCache.trim` locally, then prefills only the delta when shared ≥ 64. Second-and-later turns reuse the ~4k-token system-prompt KV instead of re-prefilling (~4000 rows → ~50 rows).
- **Restart hygiene**: `mesh14_up.sh --down` only pkills `badapple-ane-rank` — the GPU rank0 (`badapple-engine` with `BADAPPLE_SHARD_DIR`) survives and must be killed/relaunched manually to pick up a rebuilt `libBadAppleMLX.dylib`. The daemon also maps that dylib at launch — engine restarts pick up dylib changes, rank processes do too, but ONLY on relaunch.
- A `badapple` CLI response arriving in ~1 s is almost always the daemon semantic cache, not the mesh — verify with a never-before-asked prompt.

## Mesh-exclusive brain semantics

- Switching to `q14_mesh` is a full exchange, not an overlay: `unloadModels()` drops the prior local `ModelContainer` + fast tier, `setMeshReady` + `Memory.clearCache()` release MLX/Metal buffers, `runtime.releaseModelMemory` frees the reservation, and `unload()` now also clears `meshHost`/`meshTokenizer`/prefix cache so switching back to a local model is clean.
- `inference.isMeshBacked` (`meshHost != nil`) gates secondary tiers OFF: fast-tier routing, the ANE drafter session, and speculative-draft dispatch are skipped — no local secondary model can engage while the mesh is the brain. `switchMainModel` also calls `BadAppleANEDrafter.shared.unload` when landing on a mesh model.
- `model use` now `markUnloaded`s every other `loaded` profile before `markLoaded` — the registry can't show two resident mains anymore.
- (Superseded: the installed plist now sets `BADAPPLE_MAIN_MODEL=mlx-community/Qwen3-8B-4bit` with `BADAPPLE_ANE_BRAIN=1`.) During the 14B experiment, `BADAPPLE_MAIN_MODEL=q14_mesh` was the daemon default in `com.badapple.mlx.plist` (installed plist too): boot goes straight to the mesh and never loads the 7B. Startup `loadModel()` resolves custom `local_path` the same way `switchMainModel` does (`modelDirectory(for:)`). Caveat: if ranks are down at boot the eager/lazy load fails — bring ranks up (`tools/mesh14_up.sh`) then `badapple model use q14_mesh` or issue any query to retry.
- The daemon's residual ~2.7 GB resident while mesh-backed is the ANE organisms (sentinel/council/drafter brain ~1.9 GiB) + embedding model — NOT the old 7B. Verify with `vmmap <pid> | grep -c Qwen2.5-Coder` (expect 0).
