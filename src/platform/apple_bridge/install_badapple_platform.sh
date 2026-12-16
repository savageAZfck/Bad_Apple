#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="${BADAPPLE_ROOT:-$(cd "$(dirname "$0")/../../.." && pwd)}"

fail() {
    printf 'error: %s\n' "$*" >&2
    printf '       For troubleshooting, run: %s/target/release/badapple --doctor\n' "${REPO_ROOT}" >&2
    printf '       See also: SUPPORT.md in the Bad Apple source folder\n' >&2
    exit 1
}

CONSOLE_USER="${CONSOLE_USER:-${SUDO_USER:-$(stat -f %Su /dev/console)}}"
CONSOLE_UID="$(id -u "${CONSOLE_USER}")"
[[ "${CONSOLE_UID}" -ne 0 ]] || fail "installation requires a logged-in non-root CONSOLE_USER"
CONSOLE_HOME="$(dscl . -read "/Users/${CONSOLE_USER}" NFSHomeDirectory | sed 's/^NFSHomeDirectory: //')"
[[ -d "${CONSOLE_HOME}" ]] || fail "cannot resolve the console user's home"
run_user() { launchctl asuser "${CONSOLE_UID}" sudo -u "${CONSOLE_USER}" env HOME="${CONSOLE_HOME}" USER="${CONSOLE_USER}" "$@"; }
CONSOLE_GROUP="$(id -gn "${CONSOLE_USER}")"

# Pick default KV-cache, prefill, and draft-token settings based on total unified
# memory. These are written into the LaunchDaemon plists so first-run works out
# of the box on 8 GB Macs without manual tuning.
RAM_GB=$(($(sysctl -n hw.memsize) / 1024 / 1024 / 1024))
if [[ "$RAM_GB" -ge 16 ]]; then
    BADAPPLE_MAX_KV_SIZE=8192
    BADAPPLE_PREFILL_STEP_SIZE=2048
    BADAPPLE_NUM_DRAFT_TOKENS=2
elif [[ "$RAM_GB" -ge 8 ]]; then
    BADAPPLE_MAX_KV_SIZE=8192
    BADAPPLE_PREFILL_STEP_SIZE=2048
    BADAPPLE_NUM_DRAFT_TOKENS=2
else
    BADAPPLE_MAX_KV_SIZE=1024
    BADAPPLE_PREFILL_STEP_SIZE=1024
    BADAPPLE_NUM_DRAFT_TOKENS=0
fi
BADAPPLE_CURIOUS_INTERVAL=3600

MODE="--dry-run"
UNSIGNED=0
mode_set=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run|--install)
      MODE="$1"
      mode_set=1
      shift
      ;;
    --unsigned-install)
      UNSIGNED=1
      shift
      ;;
    *)
      fail "usage: $0 [--dry-run|--install] [--unsigned-install]"
      ;;
  esac
done
if [[ "${UNSIGNED}" -eq 1 && "${mode_set}" -eq 0 ]]; then
  MODE="--install"
fi
BACKUP_ROOT="/var/lib/bad_apple/install_backups"
RELEASE_ID="$(date -u +%Y%m%dT%H%M%SZ)"
BACKUP_DIR="${BACKUP_ROOT}/${RELEASE_ID}"

[[ "${MODE}" == "--dry-run" || "${MODE}" == "--install" ]] || fail "usage: $0 [--dry-run|--install] [--unsigned-install]"
[[ "$(uname -s)" == "Darwin" ]] || fail "Bad Apple platform installation requires macOS"
[[ -x "${REPO_ROOT}/target/release/badapple" ]] || fail "release CLI is missing"
[[ -x "${REPO_ROOT}/target/release/gatekeeper" ]] || fail "release gatekeeper is missing"
[[ -x "${REPO_ROOT}/target/release/badapple-identity" ]] || fail "Secure Enclave helper is missing"
[[ -x "${REPO_ROOT}/target/release/badapple-identity-agent" ]] || fail "Secure Enclave identity agent is missing"
[[ -x "${REPO_ROOT}/target/release/badapple-supervisor" ]] || fail "release supervisor is missing"
[[ -x "${REPO_ROOT}/target/release/badapple-engine" ]] || fail "native engine daemon is missing"
[[ -f "${REPO_ROOT}/target/release/libBadAppleMLX.dylib" ]] || fail "MLX runtime dylib is missing"
[[ -f "${REPO_ROOT}/target/release/mlx.metallib" ]] || fail "MLX metallib is missing"
[[ -x "/Applications/Bad Apple.app/Contents/MacOS/BadApple" ]] || fail "menu bar app is not installed"
[[ -x "/Applications/Bad Apple.app/Contents/Helpers/badapple-dashboard" ]] || fail "dashboard binary is missing from app bundle"
[[ -d "/Applications/Bad Apple.app/Contents/Resources/web" ]] || fail "dashboard web assets are missing from app bundle"

# Two escaping layers are required for every substituted value:
#   1. XML — so a value containing & < > " ' cannot break or inject plist keys.
#   2. sed replacement — & | and \ are special in the replacement side and must
#      be escaped or a value like a home dir containing '&' corrupts output.
xml_escape() {
    printf '%s' "$1" | sed -e 's/&/\&amp;/g' \
        -e 's/</\&lt;/g' -e 's/>/\&gt;/g' \
        -e 's/"/\&quot;/g' -e "s/'/\&apos;/g"
}
sed_escape() { printf '%s' "$1" | sed -e 's/[\\|&]/\\&/g'; }

render_plist() {
    local src="$1" dst="$2"
    local eroot euser ehome egroup
    eroot=$(sed_escape "$(xml_escape "${REPO_ROOT}")")
    euser=$(sed_escape "$(xml_escape "${CONSOLE_USER}")")
    ehome=$(sed_escape "$(xml_escape "${CONSOLE_HOME}")")
    egroup=$(sed_escape "$(xml_escape "${CONSOLE_GROUP}")")
    sed -e "s|__BADAPPLE_ROOT__|${eroot}|g" \
        -e "s|__CONSOLE_USER__|${euser}|g" \
        -e "s|__CONSOLE_HOME__|${ehome}|g" \
        -e "s|__CONSOLE_GROUP__|${egroup}|g" \
        -e "s|__BADAPPLE_MAX_KV_SIZE__|${BADAPPLE_MAX_KV_SIZE}|g" \
        -e "s|__BADAPPLE_PREFILL_STEP_SIZE__|${BADAPPLE_PREFILL_STEP_SIZE}|g" \
        -e "s|__BADAPPLE_NUM_DRAFT_TOKENS__|${BADAPPLE_NUM_DRAFT_TOKENS}|g" \
        -e "s|__BADAPPLE_CURIOUS_INTERVAL__|${BADAPPLE_CURIOUS_INTERVAL}|g" \
        "${src}" > "${dst}"
}

for plist in com.badapple.gatekeeper.plist com.badapple.mlx.plist com.badapple.supervisor.plist; do
    rendered="/tmp/${plist}.rendered.$$"
    render_plist "${REPO_ROOT}/src/platform/apple_bridge/${plist}" "${rendered}"
    plutil -lint "${rendered}" >/dev/null
    echo "verified plist: ${plist}"
    rm -f "${rendered}"
done

if [[ "${UNSIGNED}" -eq 0 ]]; then
    codesign --verify --strict "${REPO_ROOT}/target/release/badapple-identity"
    codesign --verify --deep --strict "/Applications/Bad Apple.app"
fi
echo "Native installation (Piper TTS runtime provisioned below)."

if [[ "${MODE}" == "--dry-run" ]]; then
    echo "Dry run passed. Re-run with --install to stage, promote, and health-check services."
    exit 0
fi

[[ "$(id -u)" -eq 0 ]] || fail "--install must run as root"

if [[ "${UNSIGNED}" -eq 1 ]]; then
    if [[ -d "/Applications/Bad Apple.app" ]]; then
        echo "Removing Gatekeeper quarantine from unsigned Bad Apple.app..."
        xattr -dr com.apple.quarantine "/Applications/Bad Apple.app" 2>/dev/null || true
    fi
fi

install -d -o "${CONSOLE_USER}" -g "${CONSOLE_GROUP}" -m 770 /var/lib/bad_apple /var/run/badapple
chown -R "${CONSOLE_USER}":"${CONSOLE_GROUP}" /var/lib/bad_apple
# The SLICKS shared secret authenticates gatekeeper<->engine IPC. It is
# minted once per machine, owned by the console user (the engine runs as
# them); root services read it regardless.
if [[ ! -f /var/lib/bad_apple/slicks.key ]]; then
    tmpkey="$(mktemp /tmp/slicks.key.XXXXXX)"
    head -c 32 /dev/urandom | xxd -p -c 64 > "${tmpkey}"
    install -o "${CONSOLE_USER}" -g staff -m 600 "${tmpkey}" /var/lib/bad_apple/slicks.key
    rm -f "${tmpkey}"
fi
chmod 600 /var/lib/bad_apple/slicks.key

# Install the Coyote organ layer the gatekeeper loads at runtime.
if [[ -d "${REPO_ROOT}/coyote" ]]; then
    mkdir -p /var/lib/bad_apple/organs
    install -m 644 "${REPO_ROOT}"/coyote/*.cy /var/lib/bad_apple/organs/ 2>/dev/null || true
fi
# Tool policy the cert suite audits (candidate #3 in check_policy_covers_tools).
if [[ -f "${REPO_ROOT}/policy.yaml" ]]; then
    install -m 644 "${REPO_ROOT}/policy.yaml" /var/lib/bad_apple/policy.yaml
fi
# Provision the Piper runtime the TTS server shells out to. The install is
# native-only with this one exception: Piper has no macOS standalone build,
# and the server discovers the binary at this venv path first.
PIPER_VENV="${CONSOLE_HOME}/.local/share/badapple/venv"
BUNDLED_PIPER=0
if [[ -x "${REPO_ROOT}/runtime/piper/bin/piper" ]]; then
    echo "Installing bundled Piper neural voice runtime..."
    sudo -u "${CONSOLE_USER}" env HOME="${CONSOLE_HOME}" rm -rf "${PIPER_VENV}"
    sudo -u "${CONSOLE_USER}" env HOME="${CONSOLE_HOME}" mkdir -p "${CONSOLE_HOME}/.local/share/badapple"
    cp -R "${REPO_ROOT}/runtime/piper" "${PIPER_VENV}"
    chmod +x "${PIPER_VENV}/bin/piper" "${PIPER_VENV}/bin/python3"
    chown -R "${CONSOLE_USER}":"${CONSOLE_GROUP}" "${PIPER_VENV}"
    BUNDLED_PIPER=1
fi
if [[ "${BUNDLED_PIPER}" == "0" ]] && ! sudo -u "${CONSOLE_USER}" env HOME="${CONSOLE_HOME}" "${PIPER_VENV}/bin/python3" -c "import kokoro_onnx, piper, transformers" >/dev/null 2>&1; then
    echo "Provisioning Piper/Kokoro runtime (${PIPER_VENV})..."
    PYBIN=""
    for cand in python3.12 python3.11 python3.10; do
        command -v "${cand}" >/dev/null 2>&1 && { PYBIN="${cand}"; break; }
    done
    sudo -u "${CONSOLE_USER}" env HOME="${CONSOLE_HOME}" rm -rf "${PIPER_VENV}"
    if [[ -n "${PYBIN}" ]]; then
        sudo -u "${CONSOLE_USER}" env HOME="${CONSOLE_HOME}" "${PYBIN}" -m venv "${PIPER_VENV}"
        sudo -u "${CONSOLE_USER}" env HOME="${CONSOLE_HOME}" "${PIPER_VENV}/bin/pip" install --quiet "piper-tts==1.9.1" kokoro-onnx soundfile parler-tts
    else
        sudo -u "${CONSOLE_USER}" env HOME="${CONSOLE_HOME}" sh -c 'curl -LsSf https://astral.sh/uv/install.sh | sh'
        sudo -u "${CONSOLE_USER}" env HOME="${CONSOLE_HOME}" PATH="${CONSOLE_HOME}/.local/bin:${PATH}" uv python install 3.12
        sudo -u "${CONSOLE_USER}" env HOME="${CONSOLE_HOME}" PATH="${CONSOLE_HOME}/.local/bin:${PATH}" uv venv --python 3.12 "${PIPER_VENV}"
        sudo -u "${CONSOLE_USER}" env HOME="${CONSOLE_HOME}" PATH="${CONSOLE_HOME}/.local/bin:${PATH}" uv pip install --python "${PIPER_VENV}/bin/python3" "piper-tts==1.9.1" kokoro-onnx soundfile parler-tts
    fi
    chown -R "${CONSOLE_USER}":"${CONSOLE_GROUP}" "${CONSOLE_HOME}/.local/share/badapple"
fi
# Piper amy (bundled in the app's Resources/voices) is the default voice. The
# optional Kokoro/Parler downloads only run when the runtime was not bundled.
if [[ "${BUNDLED_PIPER}" == "0" ]]; then
KOKORO_DIR="${CONSOLE_HOME}/.local/share/badapple/kokoro"
KOKORO_MODEL_SHA256="f3a290d384fbb27966d462905c71a46cef9e5fd00516b40df32a0b4afe77ac96"
KOKORO_VOICES_SHA256="bca610b8308e8d99f32e6fe4197e7ec01679264efed0cac9140fe9c29f1fbf7d"
if [[ ! -f "${KOKORO_DIR}/kokoro-v1.0.fp16.onnx" || "$(shasum -a 256 "${KOKORO_DIR}/kokoro-v1.0.fp16.onnx" 2>/dev/null | awk '{print $1}')" != "${KOKORO_MODEL_SHA256}" ]]; then
    echo "Fetching Kokoro model..."
    sudo -u "${CONSOLE_USER}" env HOME="${CONSOLE_HOME}" mkdir -p "${KOKORO_DIR}"
    sudo -u "${CONSOLE_USER}" env HOME="${CONSOLE_HOME}" curl -fL --retry 3 -o "${KOKORO_DIR}/kokoro-v1.0.fp16.onnx" "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.1/kokoro-v1.0.fp16.onnx"
    sudo -u "${CONSOLE_USER}" env HOME="${CONSOLE_HOME}" curl -fL --retry 3 -o "${KOKORO_DIR}/voices-v1.0.bin" "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.1/voices-v1.0.bin"
    [[ "$(shasum -a 256 "${KOKORO_DIR}/kokoro-v1.0.fp16.onnx" | awk '{print $1}')" == "${KOKORO_MODEL_SHA256}" && "$(shasum -a 256 "${KOKORO_DIR}/voices-v1.0.bin" | awk '{print $1}')" == "${KOKORO_VOICES_SHA256}" ]] || fail "Kokoro model integrity verification failed"
fi
PARLER_DIR="${CONSOLE_HOME}/.local/share/badapple/parler/parler-tts-mini-v1"
PARLER_REVISION="0392b9451a601e528fd863bbb0598431fee810d9"
if [[ ! -f "${PARLER_DIR}/config.json" ]]; then
    echo "Fetching Parler-TTS model..."
    sudo -u "${CONSOLE_USER}" env HOME="${CONSOLE_HOME}" "${PIPER_VENV}/bin/huggingface-cli" download parler-tts/parler-tts-mini-v1 --revision "${PARLER_REVISION}" --local-dir "${PARLER_DIR}"
fi
fi
install -d -o root -g wheel -m 750 "${BACKUP_ROOT}"
BACKUP_DIR="$(mktemp -d "${BACKUP_ROOT}/${RELEASE_ID}.XXXXXX")"
chmod 750 "${BACKUP_DIR}"
launchctl print "gui/${CONSOLE_UID}" >/dev/null || fail "no GUI session for ${CONSOLE_USER}"
# The daemon log lives in the state dir the service user owns — /var/log is
# root-writable only, so a wiped log file (OS updates do this) would leave
# xpcproxy unable to open stdout and the daemon dead on spawn (exit 78).
touch /var/lib/bad_apple/mlx_server.log
chown "${CONSOLE_USER}":"${CONSOLE_GROUP}" /var/lib/bad_apple/mlx_server.log
chmod 644 /var/lib/bad_apple/mlx_server.log
ln -sfn /var/lib/bad_apple/mlx_server.log /var/log/bad_apple_mlx_server.log
USER_DATA="${CONSOLE_HOME}/.bad_apple"
install -d -o "${CONSOLE_USER}" -g "${CONSOLE_GROUP}" -m 755 "${USER_DATA}"
chown -R "${CONSOLE_USER}":"${CONSOLE_GROUP}" "${USER_DATA}"
HF_CACHE="${CONSOLE_HOME}/.cache/huggingface"
if [[ -d "${HF_CACHE}" ]]; then
    chown -R "${CONSOLE_USER}":"${CONSOLE_GROUP}" "${HF_CACHE}"
fi

DAEMONS=(com.badapple.gatekeeper com.badapple.mlx com.badapple.supervisor)
AGENTS=(com.badapple.identity_agent com.badapple.tts com.badapple.menubar com.badapple.dashboard com.badapple.checkpoint com.badapple.ify com.badapple.respawn com.badapple.tape com.badapple.bulletin)
AGENT_DIR="${CONSOLE_HOME}/Library/LaunchAgents"
# Whether the daemon may pull model weights on first run. Explicit
# BADAPPLE_ALLOW_DOWNLOADS=1 wins; otherwise auto-enable when the
# console user has no weights cache so `brew install` is fully
# self-contained on a fresh machine. BADAPPLE_AIRGAP=1 keeps the
# sealed posture for offline installs.
# Downloads are on by default — a fresh machine cannot pass readiness
# without weights, so the daemon gets pull rights unless the user
# explicitly opts into the sealed posture with BADAPPLE_AIRGAP=1.
downloads_allowed=1
if [[ "${BADAPPLE_AIRGAP:-0}" == "1" ]]; then
    downloads_allowed=0
    echo "BADAPPLE_AIRGAP=1: downloads disabled; seed ${CONSOLE_HOME}/.cache/huggingface manually."
elif ! ls "${CONSOLE_HOME}"/.cache/huggingface/hub/models--* >/dev/null 2>&1; then
    echo "No weights cache found for ${CONSOLE_USER}; first launch will download ~4-6 GB."
fi

if [[ "${downloads_allowed}" == "1" ]]; then
    run_user "${REPO_ROOT}/src/platform/apple_bridge/install_ane_brain_agent.sh" ||         echo "warn: ANE brain agent deferred — run src/platform/apple_bridge/install_ane_brain_agent.sh as ${CONSOLE_USER} later."
fi

for label in "${DAEMONS[@]}"; do
    target="/Library/LaunchDaemons/${label}.plist"
    [[ ! -f "${target}" ]] || cp -p "${target}" "${BACKUP_DIR}/${label}.plist"
    if launchctl print "system/${label}" >/dev/null 2>&1; then
        touch "${BACKUP_DIR}/${label}.loaded"
    fi
done
for label in "${AGENTS[@]}"; do
    target="${AGENT_DIR}/${label}.plist"
    [[ ! -f "${target}" ]] || cp -p "${target}" "${BACKUP_DIR}/${label}.plist"
    if run_user launchctl list "${label}" >/dev/null 2>&1; then
        touch "${BACKUP_DIR}/${label}.loaded"
    fi
done

offer_bug_report() {
    local report="/tmp/badapple-bug-report-$(date +%Y%m%dT%H%M%S).txt"
    {
        echo "== Bad Apple install failure report =="
        date; sw_vers; echo "model: $(sysctl -n hw.model)  ram: $(sysctl -n hw.memsize)"
        echo "--- launchd jobs ---"; launchctl list 2>/dev/null | grep -i badapple
        echo "--- /var/lib/bad_apple ---"; ls -la /var/lib/bad_apple/ 2>/dev/null
        echo "--- engine log tail ---"; tail -50 /var/lib/bad_apple/mlx_server.log 2>/dev/null
        echo "--- gatekeeper log tail ---"; tail -50 /var/log/bad_apple_gatekeeper.log 2>/dev/null
        echo "--- supervisor log tail ---"; tail -30 /var/log/bad_apple_supervisor.log 2>/dev/null
        echo "--- disk ---"; df -h /
    } >"${report}" 2>&1
    echo "diagnostic bundle: ${report}"
    printf 'installation failed - file a bug report with these diagnostics? [y/N] ' >&2
    local reply=""
    read -r reply < /dev/tty 2>/dev/null || reply="n"
    if [[ "${reply}" =~ ^[yY] ]]; then
        run_user open "https://github.com/savageAZfck/bad-apple-releases/issues/new" 2>/dev/null
        run_user open "${report}" 2>/dev/null
        echo "browser opened - attach ${report} to the new issue."
    else
        echo "skipping - the bundle stays at ${report} if you want to file manually."
    fi
}

rollback() {
    local status=$?
    trap - EXIT
    [[ "${status}" -ne 0 ]] || return 0
    set +e
    unload_job system/com.badapple.supervisor
    unload_job system/com.badapple.mlx
    unload_job system/com.badapple.gatekeeper
    for label in "${AGENTS[@]}"; do
        run_user launchctl unload "${AGENT_DIR}/${label}.plist" 2>/dev/null
        launchctl bootout "gui/${CONSOLE_UID}/${label}" 2>/dev/null
        target="${AGENT_DIR}/${label}.plist"
        if [[ -f "${BACKUP_DIR}/${label}.plist" ]]; then
            cp -p "${BACKUP_DIR}/${label}.plist" "${target}"
        else
            rm -f "${target}"
        fi
        if [[ -f "${BACKUP_DIR}/${label}.loaded" ]]; then
            run_user launchctl load -w "${target}"
        fi
    done
    for label in "${DAEMONS[@]}"; do
        target="/Library/LaunchDaemons/${label}.plist"
        if [[ -f "${BACKUP_DIR}/${label}.plist" ]]; then
            cp -p "${BACKUP_DIR}/${label}.plist" "${target}"
        else
            rm -f "${target}"
        fi
        if [[ -f "${BACKUP_DIR}/${label}.loaded" ]]; then
            load_job "${label}"
        fi
    done
    echo "error: platform installation failed; rollback attempted from ${BACKUP_DIR}. Inspect launchctl/logs if any restore command failed." >&2
    offer_bug_report || true
    exit "${status}"
}

# Fully unload any previously loaded jobs before re-loading. `bootout` is
# sometimes not enough when launchd has the job in an orphaned/enabled state;
# unload plus remove with a bare label avoids leaving the service disabled.
unload_job() {
    local service="$1" label="${1#system/}"
    launchctl unload "/Library/LaunchDaemons/${label}.plist" 2>/dev/null || true
    launchctl bootout "${service}" 2>/dev/null || true
    launchctl remove "${label}" 2>/dev/null || true
    for _ in {1..30}; do
        launchctl print "${service}" >/dev/null 2>&1 || return 0
        sleep 1
    done
    echo "error: could not unload ${service}" >&2
    return 1
}
load_job() {
    local label="$1" target="/Library/LaunchDaemons/$1.plist"
    launchctl enable "system/${label}"
    if ! launchctl load -w "${target}"; then
        launchctl print "system/${label}" >/dev/null 2>&1 || launchctl bootstrap system "${target}"
    fi
    launchctl print "system/${label}" >/dev/null
}

trap rollback EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
unload_job system/com.badapple.supervisor
unload_job system/com.badapple.mlx
unload_job system/com.badapple.gatekeeper
sleep 2

for label in "${DAEMONS[@]}"; do
    target="/Library/LaunchDaemons/${label}.plist"
    incoming="${BACKUP_DIR}/${label}.incoming"
    render_plist "${REPO_ROOT}/src/platform/apple_bridge/${label}.plist" "${incoming}"
    plutil -lint "${incoming}" >/dev/null
    if [[ "${label}" == "com.badapple.mlx" && "${downloads_allowed}" == "1" ]]; then
        plutil -insert "EnvironmentVariables.BADAPPLE_ALLOW_DOWNLOADS" -string "1" "${incoming}" 2>/dev/null \
            || plutil -replace "EnvironmentVariables.BADAPPLE_ALLOW_DOWNLOADS" -string "1" "${incoming}"
    fi
    install -o root -g wheel -m 644 "${incoming}" "${target}"
done

run_user "${REPO_ROOT}/src/platform/apple_bridge/install_identity_agent.sh"
for label in "${DAEMONS[@]}"; do
    load_job "${label}"
done

ready=0
tries=90
# A first-run model download (~4-6 GB) can far exceed the default window.
if [[ "${downloads_allowed}" == "1" ]]; then
    tries=360
fi
for ((i = 0; i < tries; i++)); do
    if [[ -S /var/run/badapple/substrate.sock && -S /var/run/badapple/substrate_mlx.sock ]]; then
        if "${REPO_ROOT}/target/release/badapple" -n 16 "Reply only: ready" >/dev/null 2>&1; then
            ready=1
            break
        fi
    fi
    if grep -qiE "downloads are disabled|no model weights|weights.*(missing|not found)" \
        /var/lib/bad_apple/mlx_server.log 2>/dev/null; then
        fail "model weights missing and downloads disabled — seed ~/.cache/huggingface \
(hf download mlx-community/Qwen3-8B-4bit) or unset BADAPPLE_AIRGAP to allow the first-run download"
    fi
    if [[ "${downloads_allowed}" == "1" && $((i % 12)) -eq 11 ]]; then
        echo "  still installing — first-run weight download in progress (~$((i * 5))s elapsed)"
    fi
    sleep 5
done
[[ "${ready}" -eq 1 ]] || fail "native platform readiness check failed"

# Optional native TTS agent.
if [[ -x "${REPO_ROOT}/target/release/badapple-tts" ]]; then
    run_user "${REPO_ROOT}/src/platform/apple_desktop/install_tts_agent.sh"
fi

run_user "${REPO_ROOT}/src/platform/apple_desktop/install_menu_bar_agent.sh"

# Web Control Center (loopback-only dashboard).
if [[ -x "/Applications/Bad Apple.app/Contents/Helpers/badapple-dashboard" ]]; then
    run_user "${REPO_ROOT}/src/platform/apple_desktop/install_dashboard_agent.sh"
fi

# Daily sovereign-ledger checkpoint agent (hardened copy + Secure Enclave
# checkpoints of the audit ledger).
if [[ -x "${REPO_ROOT}/target/release/badapple-sovereign" ]]; then
    run_user "${REPO_ROOT}/src/platform/apple_desktop/install_checkpoint_agent.sh"
fi

# IFY watchdog agent (behavioral baselines over the audit ledger; see IFY.md).
if [[ -x "${REPO_ROOT}/target/release/badapple-ify" ]]; then
    run_user "${REPO_ROOT}/src/platform/apple_desktop/install_ify_agent.sh"
fi

# Daily respawn state-snapshot agent (content-addressed undo layer over
# /var/lib/bad_apple).
if [[ -x "${REPO_ROOT}/target/release/badapple-respawn" ]]; then
    run_user "${REPO_ROOT}/src/platform/apple_desktop/install_respawn_agent.sh"
fi

# Flight recorder agent (bounded hash-chained tape of ledger + intent events;
# freezes signed incident bundles on kill/crash/manual triggers).
if [[ -x "${REPO_ROOT}/target/release/badapple-tape" ]]; then
    run_user "${REPO_ROOT}/src/platform/apple_desktop/install_tape_agent.sh"
fi

# Daily oversight-bulletin agent (signed artifact classifying actions by
# authority, summarizing council dissent + IFY findings; the regulator-facing
# "who authorized what" record).
if [[ -x "${REPO_ROOT}/target/release/badapple-bulletin" ]]; then
    run_user "${REPO_ROOT}/src/platform/apple_desktop/install_bulletin_agent.sh"
fi

trap - EXIT INT TERM

echo "Bad Apple platform ${RELEASE_ID} installed and verified."
echo "Rollback snapshot: ${BACKUP_DIR}"
