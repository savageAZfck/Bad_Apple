#!/usr/bin/env bash
set -euo pipefail

# Package a source-free consumer release of the Bad Apple OS.
# The output zip contains the app, the native platform binaries, and just
# enough install scripts/plists to run `sudo ./install.sh`. It does not
# include the full Rust/Swift source, so it is safe to publish in a public
# release repo while keeping the dev repo private.

REPO_ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
VERSION="$(cd "${REPO_ROOT}" && grep '^version' Cargo.toml | head -n1 | sed -e 's/.*= *"//' -e 's/".*//')"
BUILD_DIR="${CARGO_TARGET_DIR:-${REPO_ROOT}/target}/release"
BADAPPLE_NATIVE="${BADAPPLE_NATIVE:-0}"
if [[ "${BADAPPLE_NATIVE}" == "1" ]]; then
    PKG_DIR="${BUILD_DIR}/Bad_Apple-${VERSION}-native"
    ZIP_PATH="${BUILD_DIR}/Bad_Apple-${VERSION}-native-unsigned.zip"
else
    PKG_DIR="${BUILD_DIR}/Bad_Apple-${VERSION}-unsigned"
    ZIP_PATH="${BUILD_DIR}/Bad_Apple-${VERSION}-unsigned.zip"
fi
if [[ "${BADAPPLE_NATIVE:-0}" == "1" ]]; then
    COMPAT_DIR="${BUILD_DIR}/Bad_Apple-${VERSION}-native-full"
    COMPAT_ZIP="${BUILD_DIR}/Bad_Apple-${VERSION}-native-full-unsigned.zip"
else
    COMPAT_DIR="${BUILD_DIR}/Bad_Apple-${VERSION}-full"
    COMPAT_ZIP="${BUILD_DIR}/Bad_Apple-${VERSION}-full-unsigned.zip"
fi
CHECKSUMS="${BUILD_DIR}/checksums.txt"

# Binaries required at runtime.
BINS=(
    badapple
    badapple-fetch
    badapple-identity
    badapple-identity-agent
    badapple-supervisor
    badapple-engine
    badapple-tts
    badapple-dashboard
    badapple-sovereign
    badapple-ify
    badapple-respawn
    badapple-tape
    badapple-bulletin
    gatekeeper
)

# Libraries required at runtime.
LIBS=(
    libBadAppleBridge.dylib
    libBadAppleMLX.dylib
    libbad_apple.dylib
)
if [[ "${BADAPPLE_NATIVE:-0}" != "1" ]]; then
    LIBS+=(libBadAppleANEBridge.dylib)
fi

# LaunchDaemon plists and install scripts.
BRIDGE_FILES=(
    src/platform/apple_bridge/com.badapple.gatekeeper.plist
    src/platform/apple_bridge/com.badapple.mlx.plist
    src/platform/apple_bridge/com.badapple.supervisor.plist
    src/platform/apple_bridge/com.badapple.identity_agent.plist
    src/platform/apple_bridge/install_badapple_platform.sh
    src/platform/apple_bridge/install_identity_agent.sh
    src/platform/apple_bridge/install_ane_brain.sh
    src/platform/apple_bridge/install_ane_brain_agent.sh
    src/platform/apple_bridge/com.badapple.ane_brain.plist
)

# LaunchAgent plists and install scripts.
DESKTOP_FILES=(
    src/platform/apple_desktop/com.badapple.menubar.plist
    src/platform/apple_desktop/com.badapple.tts.plist
    src/platform/apple_desktop/com.badapple.dashboard.plist
    src/platform/apple_desktop/com.badapple.checkpoint.plist
    src/platform/apple_desktop/com.badapple.ify.plist
    src/platform/apple_desktop/com.badapple.respawn.plist
    src/platform/apple_desktop/com.badapple.tape.plist
    src/platform/apple_desktop/com.badapple.bulletin.plist
    src/platform/apple_desktop/install_menu_bar_agent.sh
    src/platform/apple_desktop/install_tts_agent.sh
    src/platform/apple_desktop/install_dashboard_agent.sh
    src/platform/apple_desktop/install_checkpoint_agent.sh
    src/platform/apple_desktop/install_ify_agent.sh
    src/platform/apple_desktop/install_respawn_agent.sh
    src/platform/apple_desktop/install_tape_agent.sh
    src/platform/apple_desktop/install_bulletin_agent.sh
    src/platform/apple_desktop/strip_quarantine.sh
)

# Runtime hot-reloadable config.
CONFIG_FILES=(
    prompt.txt
    personas.json
)

fail() { printf 'error: %s\n' "$*" >&2; exit 1; }
[[ "${VERSION}" =~ ^[0-9]+\.[0-9]+\.[0-9]+([.-][A-Za-z0-9.-]+)?$ ]] || fail "invalid package version: ${VERSION}"
for output in "${PKG_DIR}" "${ZIP_PATH}" "${COMPAT_DIR}" "${COMPAT_ZIP}" "${CHECKSUMS}" \
              "${BUILD_DIR}/Bad_Apple-${VERSION}-weights.sha256"; do
    [[ ! -e "${output}" && ! -L "${output}" ]] || fail "refusing to replace existing release artifact: ${output}"
done
if compgen -G "${BUILD_DIR}/Bad_Apple-${VERSION}-weights-*.tar.*" >/dev/null; then
    fail "refusing to replace existing weight archive parts"
fi

if [[ "${BADAPPLE_SKIP_BUILD:-0}" != 1 ]]; then
    echo "Building release binaries..."
    cd "${REPO_ROOT}"
    if [[ "${BADAPPLE_NATIVE}" == "1" ]]; then
        cargo build --release --no-default-features --features native-organs
    else
        cargo build --release
    fi

    # The Rust dylibs are FFI surfaces the Swift side loads at runtime.
    # Cargo emits cdylib only when the crate is the primary target —
    # build them explicitly so releases carry from-source libraries,
    # not stale artifacts.
    if [[ "${BADAPPLE_NATIVE}" == "1" ]]; then
        cargo rustc --release --no-default-features --features native-organs --lib --crate-type cdylib
    else
        cargo rustc --release --lib --crate-type cdylib
    fi
    if [[ "${BADAPPLE_NATIVE}" != "1" ]]; then
        COYOTE_DIR="${COYOTE_DIR:-}"
        if [[ -z "${COYOTE_DIR}" ]]; then
            COYOTE_DIR="$(sed -n 's|^coyote = { path = "\(.*\)" }.*|\1|p' "${REPO_ROOT}/Cargo.toml" | head -1)"
        fi
        if [[ -n "${BADAPPLE_ANE_BRIDGE_DYLIB:-}" && -s "${BADAPPLE_ANE_BRIDGE_DYLIB}" ]]; then
            install -m 755 "${BADAPPLE_ANE_BRIDGE_DYLIB}" "${BUILD_DIR}/libBadAppleANEBridge.dylib"
        elif [[ -f "${COYOTE_DIR}/Cargo.toml" ]]; then
            cargo build --release --manifest-path "${COYOTE_DIR}/Cargo.toml" --lib
            install -m 755 "${COYOTE_DIR}/target/release/libcoyote.dylib"             "${BUILD_DIR}/libBadAppleANEBridge.dylib"
        fi
        if [[ ! -s "${BUILD_DIR}/libBadAppleANEBridge.dylib" ]]; then
            for cand in "${BADAPPLE_ANE_BRIDGE_DYLIB:-}" "$HOME/mil_spec/target/release/libBadAppleANEBridge.dylib"; do
                if [[ -n "${cand}" && -s "${cand}" ]]; then
                    install -m 755 "${cand}" "${BUILD_DIR}/libBadAppleANEBridge.dylib"
                    break
                fi
            done
        fi
    fi

    echo "Building Bad Apple.app..."
    BADAPPLE_NO_SIGN=1 "${REPO_ROOT}/src/platform/apple_desktop/build_bad_apple_menu_bar.sh"

    echo "Building Apple bridge..."
    bash "${REPO_ROOT}/src/platform/apple_bridge/build_apple_bridge.sh"
fi

for bin in "${BINS[@]}"; do
    [[ -x "${BUILD_DIR}/${bin}" ]] || fail "required executable missing: ${bin}"
done
for rel in "${LIBS[@]}" mlx.metallib; do
    [[ -s "${BUILD_DIR}/${rel}" ]] || fail "required runtime library missing: ${rel}"
done
for rel in "${BRIDGE_FILES[@]}" "${DESKTOP_FILES[@]}" "${CONFIG_FILES[@]}" src/platform/apple_desktop/first_run_preflight.sh demo_walkthrough.sh MESH_BRAIN.md tokenizer.json tools/mesh14_up.sh; do
    [[ -s "${REPO_ROOT}/${rel}" ]] || fail "required package file missing: ${rel}"
done
APP_SOURCE="${BUILD_DIR}/Bad Apple.app"
[[ -x "${APP_SOURCE}/Contents/MacOS/BadApple" ]] || fail "Bad Apple.app executable missing"
APP_VERSION="$(/usr/libexec/PlistBuddy -c 'Print :CFBundleShortVersionString' "${APP_SOURCE}/Contents/Info.plist")"
[[ "${APP_VERSION}" == "${VERSION}" ]] || fail "app version ${APP_VERSION} does not match package version ${VERSION}"
for rel in Contents/Frameworks/libBadAppleBridge.dylib Contents/Frameworks/libbad_apple.dylib Contents/Libraries/libBadAppleMLX.dylib Contents/Libraries/mlx.metallib Contents/Resources/update_bad_apple.sh Contents/Resources/strip_quarantine.sh Contents/Resources/web/index.html; do
    [[ -s "${APP_SOURCE}/${rel}" ]] || fail "required app resource missing: ${rel}"
done
for helper in badapple badapple-fetch BadAppleScreenCapture BadAppleAmbient BadAppleUI badapple-dashboard; do
    [[ -x "${APP_SOURCE}/Contents/Helpers/${helper}" ]] || fail "required app helper missing: ${helper}"
done
cmp -s "${REPO_ROOT}/src/platform/apple_desktop/update_bad_apple.sh" "${APP_SOURCE}/Contents/Resources/update_bad_apple.sh" || fail "bundled updater is stale; rebuild the app"

mkdir "${PKG_DIR}"
mkdir -p "${PKG_DIR}/bad_apple/target/release"

echo "Copying Bad Apple.app..."
cp -R "${BUILD_DIR}/Bad Apple.app" "${PKG_DIR}/Bad Apple.app"

echo "Copying native binaries..."
for bin in "${BINS[@]}"; do
    install -m 755 "${BUILD_DIR}/${bin}" "${PKG_DIR}/bad_apple/target/release/${bin}"
done

for lib in "${LIBS[@]}"; do
    install -m 755 "${BUILD_DIR}/${lib}" "${PKG_DIR}/bad_apple/target/release/${lib}"
done

# The engine also needs the pre-compiled Metal shader library.
install -m 644 "${BUILD_DIR}/mlx.metallib" "${PKG_DIR}/bad_apple/target/release/mlx.metallib"

copy_file() {
    local src="$1" dst="$2"
    mkdir -p "$(dirname "${dst}")"
    install -m 644 "${src}" "${dst}"
}

echo "Copying install scripts and plists..."
for rel in "${BRIDGE_FILES[@]}" "${DESKTOP_FILES[@]}"; do
    copy_file "${REPO_ROOT}/${rel}" "${PKG_DIR}/bad_apple/${rel}"
    case "${rel}" in
        *.sh) chmod +x "${PKG_DIR}/bad_apple/${rel}" ;;
    esac
done
# Native variant: no .cy organ source — the gatekeeper doesn't need the path.
if [[ "${BADAPPLE_NATIVE}" == "1" ]]; then
    /usr/bin/sed -i '' '/BADAPPLE_ORGANS_CY/,+1d' "${PKG_DIR}/bad_apple/src/platform/apple_bridge/com.badapple.gatekeeper.plist" 2>/dev/null || true
fi

for rel in "${CONFIG_FILES[@]}"; do
    copy_file "${REPO_ROOT}/${rel}" "${PKG_DIR}/bad_apple/${rel}"
done

# Walkthrough demo + mesh doc — sit at the runtime root so `badapple demo
# full` finds the script two dirs above target/release/.
# Organ layer (.cy sources the gatekeeper loads at runtime) —
# skipped in the native variant: organs run through the Rust crates.
if [[ "${BADAPPLE_NATIVE}" != "1" && -d "${REPO_ROOT}/coyote" ]]; then
    mkdir -p "${PKG_DIR}/bad_apple/coyote"
    cp -R "${REPO_ROOT}/coyote/." "${PKG_DIR}/bad_apple/coyote/"
fi

install -m 755 "${REPO_ROOT}/demo_walkthrough.sh" "${PKG_DIR}/bad_apple/demo_walkthrough.sh"
install -m 644 "${REPO_ROOT}/MESH_BRAIN.md" "${PKG_DIR}/bad_apple/MESH_BRAIN.md"
# Grounded code index tokenizer — two dirs above target/release/ so
# `badapple index` / `badapple recall` share the gatekeeper's vector space.
install -m 644 "${REPO_ROOT}/tokenizer.json" "${PKG_DIR}/bad_apple/tokenizer.json"

# Ship the 14B split-mesh launcher so users can start the escalation cortex.
install -d "${PKG_DIR}/bad_apple/tools"
install -m 755 "${REPO_ROOT}/tools/mesh14_up.sh" "${PKG_DIR}/bad_apple/tools/mesh14_up.sh"

# Self-contained Piper neural voice runtime. The voice model itself ships in
# Bad Apple.app/Contents/Resources/voices; this removes the install-time
# Python/uv/network provisioning so speech is never demoted to the robotic
# AVSpeech fallback.
echo "Building bundled Piper neural voice runtime..."
"${REPO_ROOT}/src/platform/apple_desktop/package_piper_runtime.sh" "${PKG_DIR}/bad_apple/runtime/piper"

# Bundle the web dashboard assets so the packaged runtime can serve /control.
if [[ -d "${REPO_ROOT}/web" ]]; then
    mkdir -p "${PKG_DIR}/bad_apple/web"
    cp -R "${REPO_ROOT}/web/." "${PKG_DIR}/bad_apple/web/"
    find "${PKG_DIR}/bad_apple/web" -type f -exec chmod 644 {} + 2>/dev/null || true
    find "${PKG_DIR}/bad_apple/web" -type d -exec chmod 755 {} + 2>/dev/null || true
fi

# Top-level helpers for the manual path.
install -m 755 "${REPO_ROOT}/src/platform/apple_desktop/first_run_preflight.sh" "${PKG_DIR}/first_run_preflight.sh"
install -m 755 "${REPO_ROOT}/src/platform/apple_desktop/strip_quarantine.sh" "${PKG_DIR}/strip_quarantine.sh"

cat > "${PKG_DIR}/README.txt" <<'EOF'
Welcome to Bad Apple!

This is a self-contained, unsigned release. It does not require an Apple
Developer ID and never phones home to Apple for notarization.

Quick install:

    sudo ./install.sh

The installer runs a friendly preflight that checks your Mac (macOS version,
Apple Silicon, RAM, free disk, Xcode tools, and model cache). If anything is
off, it tells you exactly what to do.

What the installer does:
- Copies Bad Apple.app into /Applications.
- Strips the Gatekeeper quarantine flag.
- Installs the native system daemons (no Python venv required).
- Installs the bundled Tri-Brain weights: 4B ANE, 8B GPU, split 14B
  (GPU prefix + ANE tail).
- Installs the bundled Piper neural voice runtime (en_US-amy-medium) so
  speech is natural, not the robotic system voice.
- Tunes the KV cache and memory governor to your Mac's RAM.
- Starts the menu bar.
- Starts the local web Control Center at http://127.0.0.1:8787/control.

Requirements:
- macOS 26.0 or later
- Apple Silicon (M1 or newer)
- 8 GB of unified memory minimum, 16 GB recommended for the Tri-Brain stack.
- 45 GB of free disk space for the OS, bundled weights, and swap.

All three brains' weights ship with the release. The installer downloads
and verifies the split weight archive parts from the same GitHub release
(about 20 GB) and installs them automatically. For an offline install, set
BADAPPLE_WEIGHTS_LOCAL_DIR to a directory holding the weight parts.

To update later, use Bad Apple > Check for Updates in the menu bar.
EOF

cat > "${PKG_DIR}/install.sh" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail

if [[ "$(id -u)" -ne 0 ]]; then
    echo "Please run this installer as root: sudo ./install.sh" >&2
    exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

REPO_ROOT="${SCRIPT_DIR}/bad_apple"
APP="${SCRIPT_DIR}/Bad Apple.app"

if [[ ! -d "${APP}" ]]; then
    echo "Bad Apple.app not found in this package" >&2
    exit 1
fi

if [[ ! -d "${REPO_ROOT}" ]]; then
    echo "bad_apple platform directory not found in this package" >&2
    exit 1
fi

fail() { printf 'error: %s\n' "$*" >&2; exit 1; }
CONSOLE_USER="${CONSOLE_USER:-${SUDO_USER:-$(stat -f %Su /dev/console)}}"
CONSOLE_UID="$(id -u "${CONSOLE_USER}")"
[[ "${CONSOLE_UID}" -ne 0 ]] || fail "install requires a logged-in non-root user; set CONSOLE_USER explicitly"
launchctl print "gui/${CONSOLE_UID}" >/dev/null || fail "no GUI session for ${CONSOLE_USER}"
CONSOLE_HOME="$(dscl . -read "/Users/${CONSOLE_USER}" NFSHomeDirectory | sed 's/^NFSHomeDirectory: //')"
[[ -d "${CONSOLE_HOME}" ]] || fail "cannot resolve home for ${CONSOLE_USER}"
export CONSOLE_USER
run_user() { launchctl asuser "${CONSOLE_UID}" sudo -u "${CONSOLE_USER}" env HOME="${CONSOLE_HOME}" USER="${CONSOLE_USER}" "$@"; }
PLIST="${CONSOLE_HOME}/Library/LaunchAgents/com.badapple.menubar.plist"
stop_menu() {
    run_user launchctl unload "${PLIST}" 2>/dev/null || true
    launchctl bootout "gui/${CONSOLE_UID}/com.badapple.menubar" 2>/dev/null || true
    if run_user launchctl list com.badapple.menubar >/dev/null 2>&1; then
        fail "could not stop menu LaunchAgent; app was not replaced"
    fi
    pkill -u "${CONSOLE_UID}" -x BadApple 2>/dev/null || true
    for _ in {1..30}; do
        pgrep -u "${CONSOLE_UID}" -x BadApple >/dev/null || return 0
        sleep 1
    done
    fail "Bad Apple did not stop; app was not replaced"
}
case "${1:-}" in
    --stop-menu) stop_menu; exit 0 ;;
    "") ;;
    *) fail "unknown installer option: $1" ;;
esac

# Run a friendly preflight that checks RAM, disk, macOS version, and model cache.
HOME="${CONSOLE_HOME}" "${SCRIPT_DIR}/first_run_preflight.sh"

VERSION="$(/usr/libexec/PlistBuddy -c 'Print :CFBundleShortVersionString' "${APP}/Contents/Info.plist")"
[[ "${VERSION}" =~ ^[0-9]+\.[0-9]+\.[0-9]+([.-][A-Za-z0-9.-]+)?$ ]] || fail "invalid package version"
RUNTIME_BASE="/Library/Application Support/Bad Apple"
install -d -o root -g wheel -m 755 "${RUNTIME_BASE}" "${RUNTIME_BASE}/runtimes" "${RUNTIME_BASE}/backups"
RUNTIME="$(mktemp -d "${RUNTIME_BASE}/runtimes/${VERSION}.XXXXXX")"
chmod 755 "${RUNTIME}"
cp -R "${REPO_ROOT}/." "${RUNTIME}/"
chown -R root:wheel "${RUNTIME}"
xattr -dr com.apple.quarantine "${RUNTIME}" 2>/dev/null || true
REPO_ROOT="${RUNTIME}"
# Install the bundled Tri-Brain weights into the console user's caches and
# this runtime (4B ANE, 8B GPU, 14B GPU prefix + ANE tail).
if [[ -f "${SCRIPT_DIR}/install_release_weights.sh" ]]; then
    bash "${SCRIPT_DIR}/install_release_weights.sh" "${VERSION}" "${CONSOLE_HOME}" "${REPO_ROOT}"
fi
BACKUP="$(mktemp -d "${RUNTIME_BASE}/backups/${VERSION}.XXXXXX")"
APP_TARGET="/Applications/Bad Apple.app"
APP_REPLACED=0
APP_BACKED_UP=0
MENU_WAS_LOADED=0
run_user launchctl list com.badapple.menubar >/dev/null 2>&1 && MENU_WAS_LOADED=1
cp -RH "${APP}" "${BACKUP}/incoming.app"
for cli in badapple badapple-fetch; do
    if [[ -e "/usr/local/bin/${cli}" && ! -L "/usr/local/bin/${cli}" ]]; then
        fail "refusing to overwrite non-symlink /usr/local/bin/${cli}"
    fi
    if [[ -L "/usr/local/bin/${cli}" ]]; then
        cp -P "/usr/local/bin/${cli}" "${BACKUP}/${cli}"
    fi
done

rollback_app() {
    local status=$?
    trap - EXIT
    if [[ "${status}" -ne 0 ]]; then
        set +e
        run_user launchctl unload "${PLIST}" 2>/dev/null
        launchctl bootout "gui/${CONSOLE_UID}/com.badapple.menubar" 2>/dev/null
        pkill -u "${CONSOLE_UID}" -x BadApple 2>/dev/null
        if [[ "${APP_REPLACED}" -eq 1 && -d "${APP_TARGET}" ]]; then
            mv "${APP_TARGET}" "${BACKUP}/failed.app"
        fi
        if [[ "${APP_BACKED_UP}" -eq 1 ]]; then
            mv "${BACKUP}/Bad Apple.app" "${APP_TARGET}"
        fi
        for cli in badapple badapple-fetch; do
            if [[ -L "${BACKUP}/${cli}" ]]; then
                cp -Pf "${BACKUP}/${cli}" "/usr/local/bin/${cli}"
            elif [[ "$(readlink "/usr/local/bin/${cli}")" == "${REPO_ROOT}/target/release/${cli}" ]]; then
                rm -f "/usr/local/bin/${cli}"
            fi
        done
        if [[ "${MENU_WAS_LOADED}" -eq 1 && -f "${PLIST}" ]]; then
            run_user launchctl load -w "${PLIST}"
        fi
        echo "Installation failed; previous app/CLI restored where present. Retained diagnostics: ${BACKUP}; runtime: ${RUNTIME}" >&2
    fi
    exit "${status}"
}
trap rollback_app EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
stop_menu

echo "Copying Bad Apple.app to /Applications..."
if [[ -e "${APP_TARGET}" ]]; then
    mv "${APP_TARGET}" "${BACKUP}/Bad Apple.app"
    APP_BACKED_UP=1
fi
APP_REPLACED=1
mv "${BACKUP}/incoming.app" "${APP_TARGET}"

echo "Stripping quarantine flag..."
xattr -dr com.apple.quarantine "${APP_TARGET}" 2>/dev/null || true

# Link the native CLI and fetch helper into a standard PATH directory so
# `badapple --doctor` and `badapple-fetch` work from a fresh Terminal.
echo "Linking CLI into /usr/local/bin..."
install -d /usr/local/bin
ln -sf "${REPO_ROOT}/target/release/badapple" /usr/local/bin/badapple
ln -sf "${REPO_ROOT}/target/release/badapple-fetch" /usr/local/bin/badapple-fetch

echo "Installing platform from ${REPO_ROOT}..."
cd "${REPO_ROOT}"
BADAPPLE_ROOT="${REPO_ROOT}" src/platform/apple_bridge/install_badapple_platform.sh --install --unsigned-install
trap - EXIT

echo "Runtime installed at ${RUNTIME}; app backup retained at ${BACKUP}."
echo "Bad Apple is installed. Launch it from /Applications."
EOF
chmod +x "${PKG_DIR}/install.sh"

if [[ -n "$(find "${PKG_DIR}" -type f \( -name '*.swift' -o -name '*.rs' \) -print -quit)" ]]; then
    fail "source files found in public release staging directory"
fi
if [[ -n "$(find "${PKG_DIR}/bad_apple/src" -type f ! -name '*.sh' ! -name '*.plist' -print -quit)" ]]; then
    fail "unexpected file in public runtime src directory"
fi

# Package all three brains' weights into split tar parts for the same
# GitHub release, or reuse the manifest from an earlier release when the
# weights did not change (BADAPPLE_REUSE_WEIGHTS_FROM=1.1.0).
WEIGHTS_FROM="${BADAPPLE_REUSE_WEIGHTS_FROM:-${VERSION}}"
WEIGHTS_MANIFEST_NAME="Bad_Apple-${WEIGHTS_FROM}-weights.sha256"
if [[ "${WEIGHTS_FROM}" == "${VERSION}" ]]; then
    echo "Packaging all Tri-Brain weights into release parts..."
    "${REPO_ROOT}/src/platform/apple_desktop/package_weights.sh" "${VERSION}" "${BUILD_DIR}"
else
    echo "Reusing Tri-Brain weights from v${WEIGHTS_FROM}..."
    gh release download "v${WEIGHTS_FROM}" \
        --repo "${BADAPPLE_RELEASES_REPO:-savageAZfck/bad-apple-releases}" \
        --pattern "${WEIGHTS_MANIFEST_NAME}" --dir "${BUILD_DIR}" --clobber
fi
install -m 644 "${BUILD_DIR}/${WEIGHTS_MANIFEST_NAME}" "${PKG_DIR}/weights.sha256"
install -m 755 "${REPO_ROOT}/src/platform/apple_desktop/install_release_weights.sh" "${PKG_DIR}/install_release_weights.sh"
printf 'v%s\n' "${WEIGHTS_FROM}" > "${PKG_DIR}/weights.release"

[[ ! -e "${ZIP_PATH}" && ! -L "${ZIP_PATH}" ]] || fail "refusing to replace existing ZIP: ${ZIP_PATH}"
# CycloneDX SBOM: every resolved crate (with registry sha256) plus the
# staged payload binaries/libs hashed as they ship. Emitted before the zips
# so the SBOM covers final artifact bytes, then dropped into the package
# root and target/release/ for the cosign pass.
"${REPO_ROOT}/src/platform/apple_desktop/gen_sbom.sh" \
    "${VERSION}" "${REPO_ROOT}/Cargo.lock" "${PKG_DIR}/sbom.json" \
    "${PKG_DIR}/bad_apple/target/release/"* 2>/dev/null || \
    echo "warning: SBOM generation skipped (python3 unavailable)"

( cd "${BUILD_DIR}" && zip -r -y -9 "${ZIP_PATH}" "$(basename "${PKG_DIR}")" )

cp -R "${PKG_DIR}" "${COMPAT_DIR}"
( cd "${BUILD_DIR}" && zip -r -y -9 "${COMPAT_ZIP}" "$(basename "${COMPAT_DIR}")" )
weight_files=()
for f in "${BUILD_DIR}/Bad_Apple-${VERSION}-weights.sha256" "${BUILD_DIR}/Bad_Apple-${VERSION}-weights-home.tar."?? "${BUILD_DIR}/Bad_Apple-${VERSION}-weights-runtime.tar."??; do
    [[ -f "${f}" ]] && weight_files+=("$(basename "${f}")")
done
( cd "${BUILD_DIR}" && shasum -a 256 "$(basename "${ZIP_PATH}")" "$(basename "${COMPAT_ZIP}")" "${weight_files[@]}" ) > "${CHECKSUMS}"

# Per-artifact SBOM next to the zips so sign_release.sh picks it up for the
# cosign pass alongside checksums.txt.
if [[ -f "${PKG_DIR}/sbom.json" ]]; then
    install -m 644 "${PKG_DIR}/sbom.json" "${BUILD_DIR}/sbom-${VERSION}.json"
fi

echo "Packaged: ${ZIP_PATH}"
echo "Legacy updater compatibility package: ${COMPAT_ZIP}"
echo "Checksums: ${CHECKSUMS}"
echo ""
echo "To publish:"
echo "  1. gh release create v${VERSION} --repo savageAZfck/bad-apple-releases ${ZIP_PATH} ${COMPAT_ZIP} ${BUILD_DIR}/Bad_Apple-${VERSION}-weights.sha256 ${BUILD_DIR}/Bad_Apple-${VERSION}-weights-home.tar.?? ${BUILD_DIR}/Bad_Apple-${VERSION}-weights-runtime.tar.?? ${CHECKSUMS} ${BUILD_DIR}/sbom-${VERSION}.json"
echo "  2. src/platform/apple_desktop/publish_cask.sh   # syncs version+sha and pushes the tap"
