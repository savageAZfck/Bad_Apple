# Install Bad Apple

This guide is checked against the installer and build scripts. Where a number
or path appears, the source is cited. The canonical list is
[SOURCE_OF_TRUTH.md](SOURCE_OF_TRUTH.md).

Bad Apple runs entirely on your Mac. **No Apple Developer ID is required.**
The unsigned build is not notarized, so you strip the Gatekeeper quarantine
flag locally instead of paying Apple to scan the binary.

## What you need

Source: `src/platform/apple_desktop/first_run_preflight.sh:20-24` and
`src/platform/apple_desktop/build_bad_apple_menu_bar.sh:379-380`.

- macOS **26.0 or later** (the app bundle declares
  `LSMinimumSystemVersion 26.0`; the preflight refuses older systems)
- Apple Silicon (arm64) — the Homebrew cask declares `depends_on arch: :arm64`
  (`homebrew-bad-apple/Casks/bad-apple.rb:15`)
- **6 GB RAM minimum, 8 GB recommended, 16 GB comfortable.** The preflight
  fails below 6 GB and warns below 8 GB.
- At least **40 GB free disk** for the OS, model cache, ANE artifacts, and swap
- For building from source: Xcode 16+ (or Command Line Tools with `swiftc`)
  and Rust via [rustup](https://rustup.rs). The Swift package itself declares a
  macOS 15 floor (`src/platform/apple_desktop/MLXInference/Package.swift:6`),
  but the app and installer floor is 26.0.

The shipped launchd configuration loads
`mlx-community/Qwen3-8B-4bit` (`com.badapple.mlx.plist:32`). The code-level
fallback, used only when `BADAPPLE_MAIN_MODEL` is unset, is
`mlx-community/Qwen2.5-Coder-7B-Instruct-4bit`
(`BadAppleEngineDaemon.swift:30`). Documents that call the 7B model "the
default" are describing the fallback, not the installed configuration.

## One-command build (from source)

> **Known blockers:** plain `cargo build --release` fails because six `[[bin]]`
> targets point at files that are not in the tree, and the `coyote` dependency
> is an absolute path whose crate is now named `coyote-lang` while the
> dependency key is still `coyote`. A targeted `--bin` build also resolves
> `coyote` and fails. See [SOURCE_OF_TRUTH.md](SOURCE_OF_TRUTH.md) §14 for the
> exact errors.

The intended sequence is:

```bash
cargo build --release
BADAPPLE_NO_SIGN=1 src/platform/apple_desktop/build_bad_apple_menu_bar.sh
```

`cargo build --release` produces the Rust binaries listed in
`Cargo.toml`, including:

- `target/release/badapple` — CLI client
- `target/release/gatekeeper` — front proxy
- `target/release/badapple-supervisor` — health supervisor
- `target/release/badapple-dashboard` — web Control Center
- `target/release/badapple-mcp`, `badapple-p2p`, `badapple-sovereign`,
  `badapple-respawn`, `badapple-tape`, `badapple-dissect`,
  `badapple-bulletin`, and the organ binaries

It does **not** produce `badapple-identity`, `badapple-identity-agent`,
`badapple-engine`, `badapple-tts`, or `badapple-lora`. Those are Swift
binaries built by `build_bad_apple_menu_bar.sh` and
`src/platform/apple_bridge/build_apple_bridge.sh`
(`build_bad_apple_menu_bar.sh:224-320`, `build_apple_bridge.sh:83-105`). The
platform installer refuses to run if any of them is missing
(`install_badapple_platform.sh:68-76`).

## Build the unsigned menu-bar app

```bash
BADAPPLE_NO_SIGN=1 src/platform/apple_desktop/build_bad_apple_menu_bar.sh
```

If you do not have an Apple Developer ID, the script produces a locally signed
(ad-hoc) `target/release/Bad Apple.app`. Ad-hoc signatures change the code
hash on every build, which can reset TCC grants; use a stable signing identity
if you care about that (`build_bad_apple_menu_bar.sh:454-469`).

Move it to `/Applications`:

```bash
cp -R "target/release/Bad Apple.app" /Applications/
```

### Open an unsigned app for the first time

Because the app is not notarized, Gatekeeper flags it. Do **not** disable
Gatekeeper globally. Two options:

**Option A — strip the quarantine flag:**

```bash
sudo src/platform/apple_desktop/strip_quarantine.sh
```

Then launch Bad Apple normally. The `--unsigned-install` platform installer
does this automatically.

**Option B — right-click Open:**

1. Open **System Settings → Privacy & Security**.
2. Scroll to **Security**.
3. Next to "Bad Apple" click **Open Anyway**.
4. Control-click the app → **Open** once.

After that first approval, launchd and the menu bar agent can start it
normally.

## Install the platform daemons

The daemons need root to write `/var/lib/bad_apple` and
`/Library/LaunchDaemons`:

```bash
osascript -e 'do shell script "cd /path/to/bad_apple && src/platform/apple_bridge/install_badapple_platform.sh --install" with administrator privileges'
```

Unsigned mode, after copying `Bad Apple.app` to `/Applications`:

```bash
osascript -e 'do shell script "cd /path/to/bad_apple && src/platform/apple_bridge/install_badapple_platform.sh --unsigned-install" with administrator privileges'
```

The installer:

1. Checks the console user, RAM, and required binaries
   (`install_badapple_platform.sh:14-76`).
2. Creates `/var/lib/bad_apple` and `/var/run/badapple`
   (`install_badapple_platform.sh:137`).
3. Renders the launchd plists with `__BADAPPLE_ROOT__`, `__CONSOLE_USER__`,
   `__CONSOLE_HOME__`, and `__CONSOLE_GROUP__` placeholders.
4. Chooses KV-cache/prefill/draft settings by RAM: 8192/2048/2 on ≥8 GB,
   1024/1024/0 below (`install_badapple_platform.sh:24-36`).
5. Installs and starts the identity agent, TTS agent, respawn agent, tape
   agent, bulletin agent, dashboard agent, and the main daemons
   (`install_badapple_platform.sh:318-390`).
6. Unless `BADAPPLE_AIRGAP=1`, installs the one-shot ANE-brain download agent
   (`install_badapple_platform.sh:186-195`).
7. Waits for readiness; the first-run weight download can be ~4–6 GB
   (`install_badapple_platform.sh:323-346`).
8. Creates a rollback snapshot under
   `/var/lib/bad_apple/install_backups/` and restores the previous launchd
   configuration if readiness fails.

The dashboard is installed by default and binds only to loopback
(`install_badapple_platform.sh:357`, `badapple-dashboard.rs:89-92`,
`:372`). All `/api/*` routes require a bearer token; see
"Dashboard access" below.

### Air-gapped installs

`BADAPPLE_AIRGAP=1` disables the first-run model and ANE downloads:

```bash
export BADAPPLE_AIRGAP=1
# seed ~/.cache/huggingface with mlx-community/Qwen3-8B-4bit first
osascript -e 'do shell script "cd /path/to/bad_apple && src/platform/apple_bridge/install_badapple_platform.sh --install --unsigned-install" with administrator privileges'
```

The installer fails with a clear message if weights are missing and downloads
are disabled (`install_badapple_platform.sh:337-341`).

### Install the persistent menu bar agent

```bash
src/platform/apple_desktop/install_menu_bar_agent.sh
```

This starts the icon at login and restarts it after a crash.

## First launch

Wait about 45 seconds for the model and embedding model to load, then:

```bash
target/release/badapple "What is 2+2?"
```

Check the log:

```bash
tail -n 20 /var/lib/bad_apple/mlx_server.log
```

The plist sends both stdout and stderr there
(`com.badapple.mlx.plist:89-91`). The older
`/var/log/bad_apple_mlx_server.log` path is not what the shipped plist uses.

## Dashboard access

The dashboard is a loopback-only HTTP server:

- Default port: `8787`, overridable with `BADAPPLE_DASHBOARD_PORT`
  (`badapple-dashboard.rs:89-92`)
- Token: `BADAPPLE_DASHBOARD_TOKEN`, else
  `/var/lib/bad_apple/dashboard.token` (mode 0600, auto-minted)
  (`badapple-dashboard.rs:129-171`)
- Header: `Authorization: Bearer <token>` on every `/api/*` route
  (`badapple-dashboard.rs:362`)
- Mutating calls also need `X-CSRF-Token` from `GET /api/csrf`
  (`badapple-dashboard.rs:248-269`)
- The server rejects non-loopback `Host` headers
  (`badapple-dashboard.rs:187-204`)

```bash
TOK=$(cat /var/lib/bad_apple/dashboard.token)
curl -H "Authorization: Bearer $TOK" http://127.0.0.1:8787/api/status
```

The menu bar appends `#token=` when it opens the dashboard; the web UI stores
it in `sessionStorage`.

## One-command consumer install (Homebrew Cask)

```bash
brew tap savageAZfck/bad-apple https://github.com/savageAZfck/homebrew-bad-apple
brew install --cask bad-apple
```

The cask is version `1.0.0` (`homebrew-bad-apple/Casks/bad-apple.rb:2`) and
depends on macOS and arm64. A `bad-apple-native` cask also exists; it tracks
`0.9.9` and installs the native organ path
(`homebrew-bad-apple/Casks/bad-apple-native.rb:2`).

## Manual prebuilt release install

Download `Bad_Apple-<version>-unsigned.zip` from
[savageAZfck/bad-apple-releases](https://github.com/savageAZfck/bad-apple-releases)
and run the bundled installer as root:

```bash
unzip Bad_Apple-<version>-unsigned.zip
cd Bad_Apple-<version>-unsigned
sudo ./install.sh
```

The updater requires the `-unsigned.zip` package to contain
`install.sh` and `bad_apple/target/release/badapple-engine`; app-only and
legacy zips are refused because they cannot be updated safely
(`update_bad_apple.sh:139-140`).

### Verify the release first (recommended)

Every release asset carries a Sigstore bundle (`<asset>.sigstore.json`) signed
with the project's pinned release key. Download `cosign.pub`,
`checksums.txt`, and the matching bundles from the same release, then:

```bash
shasum -a 256 -c checksums.txt
cosign verify-blob --key cosign.pub \
  --bundle Bad_Apple-<version>-unsigned.zip.sigstore.json \
  Bad_Apple-<version>-unsigned.zip
cosign verify-blob --key cosign.pub \
  --bundle checksums.txt.sigstore.json checksums.txt
```

`cosign.pub` is also pinned inside `update_bad_apple.sh` (`:23-31`), which
requires `cosign` and verifies both `checksums.txt` and the zip before
installing (`:34`, `:69-90`).

## Using larger models

Bad Apple can load MLX-compatible models through its registry. The shipped
brain is Qwen3-8B 4-bit; the code fallback is Qwen2.5-Coder-7B 4-bit. To
switch:

```bash
badapple model list
badapple model recommend
badapple model use <model-id>
```

For 32B models, lower the KV-cache budget before switching:

```bash
badapple "set max kv size to 1024"
```

or change `BADAPPLE_MAX_KV_SIZE` in
`src/platform/apple_bridge/com.badapple.mlx.plist` and reload the daemon.
For 70B MoE models, 64 GB+ of unified memory is recommended.

## Updating

The menu bar has **Check for Updates**, and the bundled updater is:

```bash
sudo /Applications/Bad\ Apple.app/Contents/Resources/update_bad_apple.sh
```

It compares the installed `CFBundleShortVersionString` with the latest
release, requires `cosign`, refuses unsigned artifacts, backs up the old app,
replaces it, and restarts the menu bar (`update_bad_apple.sh:34-145`). If the
app version already matches but the matching runtime is missing, it repairs
the full platform (`:119-124`).

Note: the app updater replaces the app and, when the package is complete, the
runtime. It does not update a repo checkout.

## Permissions you will be asked for

- **Accessibility** — drive UI actions via System Events.
- **Microphone** — voice input and ambient hearing.
- **Speech Recognition** — local transcription.
- **Screen Recording** — screen capture / vision tools.

Approve each when prompted. They are handled on-device.

## Need help?

See [SUPPORT.md](SUPPORT.md), [SOURCE_OF_TRUTH.md](SOURCE_OF_TRUTH.md), and the
[AGENTS.md](AGENTS.md) operator cheat sheet.
