# Support

Bad Apple is a sovereign, local AGI OS. Because it runs entirely on your machine, most issues can be diagnosed from the logs and a few built-in commands.

## Quick health check

```bash
target/release/badapple --doctor
```

This returns runtime mode, health checks, active models, memory usage, and P2P state.

## Check the daemon log

```bash
tail -n 50 /var/lib/bad_apple/mlx_server.log
```

The shipped plist writes both stdout and stderr there
(`src/platform/apple_bridge/com.badapple.mlx.plist:89-91`). The older
`/var/log/bad_apple_mlx_server.log` path is not what the shipped plist uses.

Look for:

- `[daemon] model loaded` — the shipped Qwen3-8B brain is ready.
- `safe_mode` — the supervisor shut something down due to repeated failures.
- `Socket path ... does not exist` — the gatekeeper or MLX daemon is not running.

## Restart the daemons

If the status is not `READY` or a socket is missing, restart the platform:

```bash
osascript -e 'do shell script "launchctl unload /Library/LaunchDaemons/com.badapple.mlx.plist 2>/dev/null; launchctl unload /Library/LaunchDaemons/com.badapple.gatekeeper.plist 2>/dev/null; launchctl unload /Library/LaunchDaemons/com.badapple.supervisor.plist 2>/dev/null; sleep 2; launchctl load -w /Library/LaunchDaemons/com.badapple.gatekeeper.plist; launchctl load -w /Library/LaunchDaemons/com.badapple.mlx.plist; launchctl load -w /Library/LaunchDaemons/com.badapple.supervisor.plist" with administrator privileges'
```

Wait ~45 seconds for the model to load again.

## Common issues

### “Bad Apple can’t be opened” / Gatekeeper

The unsigned app is not notarized. Right-click `/Applications/Bad Apple.app` and choose **Open**, or go to **System Settings → Privacy & Security → Open Anyway**.

### Menu bar icon does not appear

```bash
launchctl print gui/$(id -u)/com.badapple.menubar
```

If it is not loaded, reinstall the agent:

```bash
src/platform/apple_desktop/install_menu_bar_agent.sh
```

### The dashboard shows the daemon is offline

Check that `/api/status` returns JSON:

```bash
TOK=$(cat /var/lib/bad_apple/dashboard.token)
curl -s -H "Authorization: Bearer $TOK" http://127.0.0.1:8787/api/status
```

The token is minted on first run at `/var/lib/bad_apple/dashboard.token`
(mode 0600); `BADAPPLE_DASHBOARD_TOKEN` overrides it
(`src/bin/badapple-dashboard.rs:129-171`). Every `/api/*` route requires it,
so a bare `curl` returns 401.

If that fails, the dashboard server is not running; restart the platform
daemons above.

### Voice input does not work

- Make sure `badapple-tts` is loaded and the TTS LaunchAgent is loaded.
- Approve Microphone and Speech Recognition permissions when prompted.
- Check `/tmp/badapple_voice_debug.log` for transcription errors.

### Model loads slowly or runs out of memory

- Close other large apps before starting Bad Apple.
- Use `badapple "flush vram"` or `badapple "unload all models"` to free VRAM.
- Lower the KV cache: `badapple "set max kv size to 2048"` (or 1024 on 8 GB Macs).
- Disable `BADAPPLE_FAST_TIER` if you are troubleshooting inference.
- The installer automatically picks `BADAPPLE_MAX_KV_SIZE` and draft-token
  settings based on your Mac's total RAM. To re-apply, run the installer again.

### Installer preflight fails

The release `install.sh` runs `first_run_preflight.sh` before anything else. If
it fails, fix the listed item:

- **macOS version**: macOS 26.0 or later is required
  (`first_run_preflight.sh:20`).
- **Apple Silicon**: Bad Apple runs on arm64 only.
- **RAM**: the installer's minimum is 6 GB, recommended 8 GB, comfortable
  16 GB (`first_run_preflight.sh:21-23`). The shipped Qwen3-8B brain uses
  roughly 5 GB at peak; the rest is for macOS. On 8 GB the installer sets a
  smaller KV cache automatically.
- **Disk**: keep at least 40 GB free for the OS, model, and swap.
- **Xcode / CLT**: run `xcode-select --install`.
- **Model cache**: first launch downloads the model if it is not cached.
  Set `BADAPPLE_ALLOW_DOWNLOADS=1` or seed the cache from another machine.
  `BADAPPLE_AIRGAP=1` disables the download and requires a pre-seeded
  `~/.cache/huggingface`.

## Built-in diagnostic tools

```bash
# Runtime and health
target/release/badapple --doctor

# Flush Metal cache
target/release/badapple "flush vram"

# Unload optional models
target/release/badapple "unload all models"

# Air-gap / security certification
target/release/badapple cert

# Collect a shareable crash / state report (secrets are redacted)
target/release/badapple --crash-report
```

## Reporting issues

If you hit a bug that the steps above do not fix:

1. Note the output of `target/release/badapple --doctor`.
2. Run `target/release/badapple cert` and include the JSON summary.
3. Run `target/release/badapple --crash-report` and attach the generated report.
4. Capture the last 100 lines of `/var/lib/bad_apple/mlx_server.log`.
5. Include your macOS version, Mac model, and whether you are running the signed or unsigned build.

Bad Apple is under active development. Logs rule everything around here.
