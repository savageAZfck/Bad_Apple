#!/usr/bin/env bash
set -euo pipefail

# Build the Bad Apple menu-bar host app that exposes BadAppleIntent to Siri.

REPO_ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
BUILD_DIR="${CARGO_TARGET_DIR:-${REPO_ROOT}/target}/release"
SCRATCH_DIR="${CARGO_TARGET_DIR:-${REPO_ROOT}/target}/swiftpm-desktop"
APP_DIR="${BUILD_DIR}/Bad Apple.app"
CONTENTS_DIR="${APP_DIR}/Contents"
MACOS_DIR="${CONTENTS_DIR}/MacOS"
FRAMEWORKS_DIR="${CONTENTS_DIR}/Frameworks"

# Derive the bundle version from Cargo.toml so the updater can detect new
# releases.  Falls back to 0.1.0 if parsing fails.
BUNDLE_VERSION="$(awk -F'"' '/^\[package\]/{p=1} p && /^version = /{print $2; exit}' "${REPO_ROOT}/Cargo.toml")"
BUNDLE_VERSION="${BUNDLE_VERSION:-0.1.0}"

resolve_sdk() {
    local active_sdk
    active_sdk=$(xcrun --sdk macosx --show-sdk-path 2>/dev/null || true)
    if [[ -d "${active_sdk}/System/Library/Frameworks/FoundationModels.framework" ]]; then
        echo "${active_sdk}"
        return
    fi
    for sdk in \
        "/Applications/Xcode.app/Contents/Developer/Platforms/MacOSX.platform/Developer/SDKs/MacOSX.sdk" \
        "/Library/Developer/CommandLineTools/SDKs/MacOSX.sdk"
    do
        if [[ -d "${sdk}/System/Library/Frameworks/FoundationModels.framework" ]]; then
            echo "${sdk}"
            return
        fi
    done
    echo "No macOS SDK with FoundationModels.framework found." >&2
    exit 1
}

SDK_PATH=$(resolve_sdk)
# Clean the app bundle so stale code signatures from prior signed runs do not
# leak into unsigned builds.
rm -rf "${APP_DIR}"
mkdir -p "${BUILD_DIR}" "${MACOS_DIR}" "${FRAMEWORKS_DIR}" "${SCRATCH_DIR}/native"

# Build the Apple Intelligence bridge (including the badapple-identity Secure
# Enclave helper) so the resulting app bundle and release package always contain
# the binaries that install_badapple_platform.sh hard-requires.
echo "Building Apple bridge (libBadAppleBridge.dylib + badapple-identity)..."
bash "${REPO_ROOT}/src/platform/apple_bridge/build_apple_bridge.sh"

# Compile directly so this user-session host can be built even when the active
# SwiftPM ManifestAPI predates macOS 26. The bridge module and dylib are emitted
# together, ensuring the AppIntent and voice host use one SLICKS implementation.
rm -rf "${SCRATCH_DIR}/native"
mkdir -p "${SCRATCH_DIR}/native"
SWIFTC=$(xcrun --find swiftc)
TARGET="arm64-apple-macosx26.0"
FRAMEWORK_SEARCH="${SDK_PATH}/System/Library/Frameworks"

# Build the Swift MLX inference module and acquire its matching Metal shaders.
MLX_INFERENCE_DIR="${REPO_ROOT}/src/platform/apple_desktop/MLXInference"
MLX_BUILD_DIR="${MLX_INFERENCE_DIR}/.build/arm64-apple-macosx/release"
MLX_DYLIB="${MLX_BUILD_DIR}/libBadAppleMLX.dylib"
MLX_MODULE_PATH="${MLX_BUILD_DIR}/Modules"
MLX_METAL_VERSION="0.31.1"
MLX_METAL_SHA256="198488eb61359e953580a9c4530400feee1a06dd2f28a930a6ffa58aec66a597"
MLX_METAL_CACHE="${HOME}/.cache/badapple/mlx-metal-${MLX_METAL_VERSION}/mlx.metallib"

echo "Building BadAppleMLX inference module..."
# Resolve dependencies first so the mlx-swift-lm checkout exists, then apply
# the mesh-brain shard accessors (idempotent — skips patched files).
(cd "${MLX_INFERENCE_DIR}" && swift package resolve)
"${REPO_ROOT}/src/platform/apple_desktop/apply_mesh_brain_patch.sh"
(cd "${MLX_INFERENCE_DIR}" && swift build -c release)

if [[ -f "${MLX_METAL_CACHE}" ]] && [[ "$(shasum -a 256 "${MLX_METAL_CACHE}" | awk '{print $1}')" != "${MLX_METAL_SHA256}" ]]; then
    rm -f "${MLX_METAL_CACHE}"
fi

if [[ ! -f "${MLX_METAL_CACHE}" ]]; then
    mkdir -p "$(dirname "${MLX_METAL_CACHE}")"
    "${BUILD_DIR}/badapple-fetch-metallib" "${MLX_METAL_VERSION}" "${MLX_METAL_SHA256}" "${MLX_METAL_CACHE}"
fi

[[ "$(shasum -a 256 "${MLX_METAL_CACHE}" | awk '{print $1}')" == "${MLX_METAL_SHA256}" ]] || {
    echo "MLX Metal shader integrity verification failed." >&2
    exit 1
}

# Provision the Piper runtime the TTS server shells out to. The install is
# native-only apart from this one exception: Piper ships no macOS standalone
# build, and the server discovers the binary at this venv path first.
# CI sets BADAPPLE_SKIP_VOICE_PROVISION=1 to build the app without pulling the
# multi-GB voice toolchain and model downloads (the clean-install test does not
# exercise speech).
PIPER_VENV="${HOME}/.local/share/badapple/venv"
if [[ "${BADAPPLE_SKIP_VOICE_PROVISION:-0}" == "1" ]]; then
    echo "Skipping voice provisioning (BADAPPLE_SKIP_VOICE_PROVISION=1)."
elif ! "${PIPER_VENV}/bin/python3" -c "import kokoro_onnx, piper, transformers" >/dev/null 2>&1; then
    echo "Provisioning Piper/Kokoro runtime (${PIPER_VENV})..."
    # Kokoro's onnxruntime needs Python >= 3.10; the system python3 may be
    # older (Command Line Tools ships 3.9). Prefer a newer interpreter,
    # falling back to a uv-managed 3.12.
    PYBIN=""
    for cand in python3.12 python3.11 python3.10; do
        command -v "${cand}" >/dev/null 2>&1 && { PYBIN="${cand}"; break; }
    done
    rm -rf "${PIPER_VENV}"
    if [[ -n "${PYBIN}" ]]; then
        "${PYBIN}" -m venv "${PIPER_VENV}"
        "${PIPER_VENV}/bin/pip" install --quiet "piper-tts==1.9.1" kokoro-onnx soundfile parler-tts
    else
        curl -LsSf https://astral.sh/uv/install.sh | sh
        export PATH="${HOME}/.local/bin:${PATH}"
        uv python install 3.12
        uv venv --python 3.12 "${PIPER_VENV}"
        uv pip install --python "${PIPER_VENV}/bin/python3" "piper-tts==1.9.1" kokoro-onnx soundfile parler-tts
    fi
fi
# Kokoro model files (fp16 core + voices), sha256-pinned like the others.
KOKORO_DIR="${HOME}/.local/share/badapple/kokoro"
KOKORO_MODEL_SHA256="f3a290d384fbb27966d462905c71a46cef9e5fd00516b40df32a0b4afe77ac96"
KOKORO_VOICES_SHA256="bca610b8308e8d99f32e6fe4197e7ec01679264efed0cac9140fe9c29f1fbf7d"
mkdir -p "${KOKORO_DIR}"
if [[ "${BADAPPLE_SKIP_VOICE_PROVISION:-0}" == "1" ]]; then
    : # voice assets skipped in CI
elif [[ ! -f "${KOKORO_DIR}/kokoro-v1.0.fp16.onnx" || "$(shasum -a 256 "${KOKORO_DIR}/kokoro-v1.0.fp16.onnx" | awk '{print $1}')" != "${KOKORO_MODEL_SHA256}" ]]; then
    echo "Fetching Kokoro model..."
    curl -fL --retry 3 -o "${KOKORO_DIR}/kokoro-v1.0.fp16.onnx" "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.1/kokoro-v1.0.fp16.onnx"
    curl -fL --retry 3 -o "${KOKORO_DIR}/voices-v1.0.bin" "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.1/voices-v1.0.bin"
    [[ "$(shasum -a 256 "${KOKORO_DIR}/kokoro-v1.0.fp16.onnx" | awk '{print $1}')" == "${KOKORO_MODEL_SHA256}" && "$(shasum -a 256 "${KOKORO_DIR}/voices-v1.0.bin" | awk '{print $1}')" == "${KOKORO_VOICES_SHA256}" ]] || {
        echo "Kokoro model integrity verification failed." >&2
        exit 1
    }
fi
# Parler-TTS mini model (described-voice engine), revision-pinned.
PARLER_DIR="${HOME}/.local/share/badapple/parler/parler-tts-mini-v1"
PARLER_REVISION="0392b9451a601e528fd863bbb0598431fee810d9"
if [[ "${BADAPPLE_SKIP_VOICE_PROVISION:-0}" == "1" ]]; then
    : # voice assets skipped in CI
elif [[ ! -f "${PARLER_DIR}/config.json" ]]; then
    echo "Fetching Parler-TTS model..."
    "${PIPER_VENV}/bin/huggingface-cli" download parler-tts/parler-tts-mini-v1 --revision "${PARLER_REVISION}" --local-dir "${PARLER_DIR}"
fi

# Fetch the default Piper voice (en_US-amy-medium) into a cache like the
# Metal shaders above — the repo carries no voice files, and shipping an
# app bundle without one silently demotes speech to the robotic fallback.
PIPER_VOICE_CACHE="${HOME}/.cache/badapple/piper-voices/en_US-amy-medium"
PIPER_VOICE_SHA256="b3a6e47b57b8c7fbe6a0ce2518161a50f59a9cdd8a50835c02cb02bdd6206c18"
mkdir -p "${PIPER_VOICE_CACHE}"
if [[ "${BADAPPLE_SKIP_VOICE_PROVISION:-0}" == "1" ]]; then
    : # voice assets skipped in CI
elif [[ ! -f "${PIPER_VOICE_CACHE}/en_US-amy-medium.onnx" || "$(shasum -a 256 "${PIPER_VOICE_CACHE}/en_US-amy-medium.onnx" | awk '{print $1}')" != "${PIPER_VOICE_SHA256}" ]]; then
    echo "Fetching Piper voice en_US-amy-medium..."
    curl -fL --retry 3 -o "${PIPER_VOICE_CACHE}/en_US-amy-medium.onnx" "https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0/en/en_US/amy/medium/en_US-amy-medium.onnx"
    curl -fL --retry 3 -o "${PIPER_VOICE_CACHE}/en_US-amy-medium.onnx.json" "https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0/en/en_US/amy/medium/en_US-amy-medium.onnx.json"
    [[ "$(shasum -a 256 "${PIPER_VOICE_CACHE}/en_US-amy-medium.onnx" | awk '{print $1}')" == "${PIPER_VOICE_SHA256}" ]] || {
        echo "Piper voice integrity verification failed." >&2
        exit 1
    }
fi

echo "Using BadAppleMLX dylib: ${MLX_DYLIB}"
echo "Using MLX Metal shaders: ${MLX_METAL_CACHE}"

GUARD_OBJ="${SCRATCH_DIR}/native/coreml_crash_guard.o"
xcrun clang -c -O2 -isysroot "${SDK_PATH}" -target "${TARGET}" \
    -o "${GUARD_OBJ}" \
    "${REPO_ROOT}/src/platform/apple_bridge/coreml_crash_guard.c"

"${SWIFTC}" \
    -parse-as-library -swift-version 5 -O \
    -target "${TARGET}" -sdk "${SDK_PATH}" \
    -emit-library -emit-module \
    -module-name BadAppleBridge \
    -emit-module-path "${SCRATCH_DIR}/native/BadAppleBridge.swiftmodule" \
    -o "${BUILD_DIR}/libBadAppleBridge.dylib" \
    -import-objc-header "${REPO_ROOT}/src/platform/apple_bridge/coreml_crash_guard.h" \
    "${GUARD_OBJ}" \
    "${REPO_ROOT}/src/platform/apple_bridge/BadAppleBridge.swift" \
    "${REPO_ROOT}/src/platform/apple_bridge/BadAppleIntent.swift" \
    -F "${FRAMEWORK_SEARCH}" \
    -framework AppIntents -framework CoreML -framework CryptoKit \
    -framework Foundation -framework FoundationModels -framework Security \
    -Xlinker -undefined -Xlinker dynamic_lookup \
    -Xlinker -install_name -Xlinker "@rpath/libBadAppleBridge.dylib"

# On macOS 26, TCC loads privacy usage descriptions from the binary's embedded
# __info_plist section before the bundle's Info.plist is fully mounted. Embed a
# minimal plist now so microphone/speech prompts fire reliably.
EMBED_PLIST="${SCRATCH_DIR}/native/BadAppleMenuBar-Info.plist"
cat > "${EMBED_PLIST}" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleIdentifier</key>
    <string>com.badapple.app</string>
    <key>CFBundleName</key>
    <string>Bad Apple</string>
    <key>LSUIElement</key>
    <true/>
    <key>NSMicrophoneUsageDescription</key>
    <string>Bad Apple listens locally for “hey bad apple”, captures the following prompt, and records meetings you ask it to.</string>
    <key>NSSpeechRecognitionUsageDescription</key>
    <string>Bad Apple uses only Apple’s on-device speech recognizer to transcribe local voice requests and meetings.</string>
    <key>NSSiriUsageDescription</key>
    <string>Bad Apple uses Siri to send spoken requests to its local cognitive substrate.</string>
    <key>NSCalendarsUsageDescription</key>
    <string>Bad Apple reads and creates calendar events when you ask.</string>
    <key>NSRemindersUsageDescription</key>
    <string>Bad Apple lists and creates reminders when you ask.</string>
</dict>
</plist>
PLIST
plutil -lint "${EMBED_PLIST}"

# Build the menu bar app. Logic layer files (Security, Tools, Conversation, RAG)
# are pure Foundation and always included. BadAppleEngine requires the MLX
# dylib, so it's only included when MLX is available.
LOGIC_SOURCES=""
for src in BadAppleSecurity.swift BadAppleIdentityClient.swift BadAppleHumanLayer.swift BadAppleTools.swift BadAppleConversation.swift BadAppleRAG.swift BadAppleNativeRuntime.swift BadAppleAgent.swift BadAppleModelManager.swift BadAppleWorkspaceWatcher.swift BadAppleCouncil.swift BadAppleSentinel.swift BadAppleScheduler.swift BadAppleLookahead.swift BadAppleWatcher.swift BadAppleTape.swift BadAppleProvenance.swift BadAppleConsent.swift BadAppleErasure.swift BadAppleSubjectVault.swift BadAppleAmendment.swift; do
    [[ -f "${REPO_ROOT}/src/platform/apple_desktop/${src}" ]] && LOGIC_SOURCES="${LOGIC_SOURCES} ${REPO_ROOT}/src/platform/apple_desktop/${src}"
done

# SwiftPM layout drift (out/Products/Release, flat modules): resolve the
# dylib wherever this toolchain put it before gating on its existence.
if [[ ! -f "${MLX_DYLIB}" ]]; then
    MLX_DYLIB="$(find "${MLX_INFERENCE_DIR}/.build" -name "libBadAppleMLX.dylib" -not -path "*.dSYM*" 2>/dev/null | sort | head -1)"
    [[ -n "${MLX_DYLIB}" ]] && MLX_BUILD_DIR="$(dirname "${MLX_DYLIB}")"
fi

MLX_SOURCES=""
MLX_FLAGS=""
if [[ -n "${MLX_DYLIB}" && -f "${MLX_DYLIB}" ]]; then
    MLX_SOURCES="${REPO_ROOT}/src/platform/apple_desktop/BadAppleEngine.swift"
    # Swift modules are in Modules/. C module maps are in *.build/include/
    # and in the source checkouts (for C targets like _NumericsShims).
    # Filter out -tool duplicates and Swift module re-exports.
    MLX_INCLUDE_DIRS=$(
        {
            echo "${MLX_BUILD_DIR}/Modules"
            echo "${MLX_BUILD_DIR}"
            find "${MLX_BUILD_DIR}" -name "*.modulemap" -exec dirname {} \; \
                | grep -v -- "-tool" \
                | grep -v "ArgumentParser" \
                | grep -v "ArgumentParserToolInfo" \
                | sort -u
            # C module source include paths (for _NumericsShims, etc.)
            find "${MLX_INFERENCE_DIR}/.build" -name "*.modulemap" -exec dirname {} \; \
                | grep -v -- "-tool" \
                | grep -v "ArgumentParser" \
                | grep -v "ArgumentParserToolInfo" \
                | sort -u
        } | sort -u | tr '\n' ':'
    )
    MLX_FLAGS=""
    # Save the shell field separator in a subshell; we need word splitting on ':'
    # only for the include directory list, but 'swiftc' below must receive each
    # flag as a separate argument.
    MLX_FLAGS=$(
        OLD_IFS="${IFS}"
        IFS=':' read -ra MLX_DIRS <<< "${MLX_INCLUDE_DIRS}"
        out=""
        for dir in "${MLX_DIRS[@]}"; do
            [[ -n "$dir" ]] && out="${out} -I ${dir}"
        done
        IFS="${OLD_IFS}"
        echo "${out}"
    )
    # Per-module modulemaps (yyjson.modulemap, ...) are not auto-discovered
    # by clang in -I dirs — pass each explicitly, once per module
    # (GeneratedModuleMaps copies win over build-intermediate duplicates).
    __mm_seen=" "
    for mm in $(find "${MLX_INFERENCE_DIR}/.build" -path "*GeneratedModuleMaps*" -name "*.modulemap" 2>/dev/null | grep -v -- "-tool" | grep -v "ArgumentParser" | sort -u; find "${MLX_INFERENCE_DIR}/.build" -name "*.modulemap" 2>/dev/null | grep -v -- "-tool" | grep -v "ArgumentParser" | sort -u); do
        mm_mod="$(basename "${mm}" .modulemap)"
        case "${__mm_seen}" in
            *" ${mm_mod} "*) continue ;;
        esac
        __mm_seen="${__mm_seen}${mm_mod} "
        MLX_FLAGS="${MLX_FLAGS} -Xcc -fmodule-map-file=${mm}"
    done
    MLX_FLAGS="${MLX_FLAGS} ${MLX_DYLIB} -Xlinker -rpath -Xlinker @executable_path/../Libraries"
fi

"${SWIFTC}" \
    -parse-as-library -swift-version 5 -O \
    -target "${TARGET}" -sdk "${SDK_PATH}" \
    -I "${SCRATCH_DIR}/native" -L "${BUILD_DIR}" \
    ${MLX_FLAGS} \
    -o "${SCRATCH_DIR}/native/BadAppleMenuBar" \
    "${REPO_ROOT}/src/platform/apple_desktop/BadAppleMenuBar.swift" \
    "${REPO_ROOT}/src/platform/apple_desktop/BadAppleTasksWindow.swift" \
    "${REPO_ROOT}/src/platform/apple_desktop/BadAppleMenuBarChrome.swift" \
    "${REPO_ROOT}/src/platform/apple_desktop/BadAppleEars.swift" \
    "${REPO_ROOT}/src/platform/apple_desktop/BadAppleEyes.swift" \
    "${REPO_ROOT}/src/platform/apple_desktop/BadAppleASR.swift" \
    "${REPO_ROOT}/src/platform/apple_desktop/BadAppleMeeting.swift" \
    "${REPO_ROOT}/src/platform/apple_desktop/BadAppleClipboard.swift" \
    "${REPO_ROOT}/src/platform/apple_desktop/BadAppleUIAccess.swift" \
    "${REPO_ROOT}/src/platform/apple_desktop/BadAppleMenuBarUIResponder.swift" \
    "${REPO_ROOT}/src/platform/apple_desktop/BadAppleControlCenter.swift" \
    "${REPO_ROOT}/src/platform/apple_desktop/BadAppleAquaHelper.swift" \
    ${LOGIC_SOURCES} \
    ${MLX_SOURCES} \
    -lBadAppleBridge -ldl \
    -framework AppKit -framework AVFoundation -framework Speech -framework AudioToolbox -framework ServiceManagement -framework UserNotifications -framework IOKit -framework EventKit \
    -Xlinker -rpath -Xlinker @executable_path/../Frameworks \
    -Xlinker -sectcreate -Xlinker __TEXT -Xlinker __info_plist -Xlinker "${EMBED_PLIST}"

# Copy the MLX runtime and its matching Metal shaders beside one another.
install -d "${CONTENTS_DIR}/Libraries"
install -m 755 "${MLX_DYLIB}" "${CONTENTS_DIR}/Libraries/libBadAppleMLX.dylib"
install -m 644 "${MLX_METAL_CACHE}" "${CONTENTS_DIR}/Libraries/mlx.metallib"
echo "Installed BadAppleMLX runtime and Metal shaders into app bundle Libraries."

install -m 755 "${SCRATCH_DIR}/native/BadAppleMenuBar" "${MACOS_DIR}/BadApple"
install -m 755 "${SCRATCH_DIR}/native/BadAppleMenuBar" "${BUILD_DIR}/BadAppleMenuBar"
install -m 755 "${BUILD_DIR}/libBadAppleBridge.dylib" "${FRAMEWORKS_DIR}/libBadAppleBridge.dylib"
install -m 755 "${BUILD_DIR}/libBadAppleBridge.dylib" "${CONTENTS_DIR}/Libraries/libBadAppleBridge.dylib"

# Build the native badapple-engine daemon that replaces the Python MLX server.
echo "Building badapple-engine daemon..."
"${SWIFTC}" \
    -parse-as-library -swift-version 5 -O \
    -target "${TARGET}" -sdk "${SDK_PATH}" \
    -I "${SCRATCH_DIR}/native" -L "${BUILD_DIR}" \
    ${MLX_FLAGS} \
    -o "${BUILD_DIR}/badapple-engine" \
    "${REPO_ROOT}/src/platform/apple_desktop/BadAppleEngineDaemon.swift" \
    ${LOGIC_SOURCES} \
    ${MLX_SOURCES} \
    -L "${BUILD_DIR}" -lBadAppleBridge \
    -F "${FRAMEWORK_SEARCH}" \
    -framework Foundation -framework CryptoKit -framework Security -framework LocalAuthentication -framework IOKit \
    -Xlinker -rpath -Xlinker @executable_path \
    -Xlinker -rpath -Xlinker @executable_path/../Libraries

# The daemon runs from target/release and needs the MLX dylib and metallib beside it.
install -m 755 "${MLX_DYLIB}" "${BUILD_DIR}/libBadAppleMLX.dylib"
install -m 644 "${MLX_METAL_CACHE}" "${BUILD_DIR}/mlx.metallib"
echo "Installed badapple-engine and MLX runtime into ${BUILD_DIR}."

# badapple-lora: standalone LoRA trainer/generator (restores the lora_* tools).
# Runs as a subprocess of the engine so adapter training never shares memory
# with the resident inference model.
if [[ -n "${MLX_DYLIB}" && -f "${MLX_DYLIB}" ]]; then
    echo "Building badapple-lora trainer..."
    "${SWIFTC}" \
        -parse-as-library -swift-version 5 -O \
        -target "${TARGET}" -sdk "${SDK_PATH}" \
        -I "${SCRATCH_DIR}/native" -L "${BUILD_DIR}" \
        ${MLX_FLAGS} \
        -o "${BUILD_DIR}/badapple-lora" \
        "${REPO_ROOT}/src/platform/apple_desktop/BadAppleLoRA.swift" \
        -L "${BUILD_DIR}" -lBadAppleMLX -lBadAppleBridge \
        -F "${FRAMEWORK_SEARCH}" \
        -framework Foundation -framework CryptoKit -framework Security -framework LocalAuthentication -framework IOKit \
        -Xlinker -rpath -Xlinker @executable_path \
        -Xlinker -rpath -Xlinker @executable_path/../Libraries \
        -Xlinker -rpath -Xlinker @executable_path/../Frameworks
    install -d "${CONTENTS_DIR}/Helpers"
    install -m 755 "${BUILD_DIR}/badapple-lora" "${CONTENTS_DIR}/Helpers/badapple-lora" 2>/dev/null || true
    echo "Installed badapple-lora into ${BUILD_DIR} and app bundle Helpers."
fi

install -d "${CONTENTS_DIR}/Helpers"
install -m 755 "${BUILD_DIR}/badapple" "${CONTENTS_DIR}/Helpers/badapple" 2>/dev/null || true
install -m 755 "${BUILD_DIR}/badapple-fetch" "${CONTENTS_DIR}/Helpers/badapple-fetch" 2>/dev/null || true
if [[ -x "${BUILD_DIR}/badapple-dashboard" ]]; then
    install -m 755 "${BUILD_DIR}/badapple-dashboard" "${CONTENTS_DIR}/Helpers/badapple-dashboard"
    echo "Installed badapple-dashboard into app bundle."
else
    echo "warning: badapple-dashboard not found in ${BUILD_DIR}; dashboard will not be bundled." >&2
fi

# Screen capture helper runs as a child of the Bad Apple bundle so it uses
# Bad Apple's Screen Recording permission instead of the Aqua helper.
"${SWIFTC}" \
    -parse-as-library -swift-version 5 -O \
    -target "${TARGET}" -sdk "${SDK_PATH}" \
    -o "${SCRATCH_DIR}/native/BadAppleScreenCapture" \
    "${REPO_ROOT}/src/platform/apple_desktop/BadAppleScreenCapture.swift" \
    -framework AppKit -framework Foundation -framework ScreenCaptureKit
install -m 755 "${SCRATCH_DIR}/native/BadAppleScreenCapture" "${CONTENTS_DIR}/Helpers/BadAppleScreenCapture"
install -m 755 "${SCRATCH_DIR}/native/BadAppleScreenCapture" "${BUILD_DIR}/BadAppleScreenCapture"

# Ambient context helper reads the frontmost application and focused window.
"${SWIFTC}" \
    -parse-as-library -swift-version 5 -O \
    -target "${TARGET}" -sdk "${SDK_PATH}" \
    -o "${SCRATCH_DIR}/native/BadAppleAmbient" \
    "${REPO_ROOT}/src/platform/apple_desktop/BadAppleAmbient.swift" \
    -framework AppKit -framework ApplicationServices -framework Foundation
install -m 755 "${SCRATCH_DIR}/native/BadAppleAmbient" "${CONTENTS_DIR}/Helpers/BadAppleAmbient"
install -m 755 "${SCRATCH_DIR}/native/BadAppleAmbient" "${BUILD_DIR}/BadAppleAmbient"

# UI automation helper runs as a child of the Bad Apple bundle so it uses
# Bad Apple's Accessibility permission to drive other apps via System Events.
"${SWIFTC}" \
    -parse-as-library -swift-version 5 -O \
    -target "${TARGET}" -sdk "${SDK_PATH}" \
    -o "${SCRATCH_DIR}/native/BadAppleUI" \
    "${REPO_ROOT}/src/platform/apple_desktop/BadAppleUI.swift" \
    "${REPO_ROOT}/src/platform/apple_desktop/BadAppleUIAccess.swift" \
    -framework Foundation
install -m 755 "${SCRATCH_DIR}/native/BadAppleUI" "${CONTENTS_DIR}/Helpers/BadAppleUI"

# Native TTS server (replaces the Python badapple_tts_server.py).
echo "Building badapple-tts..."
"${SWIFTC}" \
    -parse-as-library -swift-version 5 -O \
    -target "${TARGET}" -sdk "${SDK_PATH}" \
    -o "${BUILD_DIR}/badapple-tts" \
    "${REPO_ROOT}/src/platform/apple_desktop/BadAppleTTS.swift" \
    -framework AVFoundation -framework Foundation

echo "Installed badapple-tts into ${BUILD_DIR}."
install -d "${CONTENTS_DIR}/Resources"
# Bundle Piper voices for the native TTS server so the app is self-contained.
install -d "${CONTENTS_DIR}/Resources/voices"
if [[ -d "${REPO_ROOT}/voices" ]]; then
    install -m 644 "${REPO_ROOT}/voices"/*.onnx* "${CONTENTS_DIR}/Resources/voices/" 2>/dev/null || true
elif [[ "${BADAPPLE_SKIP_VOICE_PROVISION:-0}" != "1" ]]; then
    install -m 644 "${PIPER_VOICE_CACHE}"/*.onnx* "${CONTENTS_DIR}/Resources/voices/"
fi
# Bundle the web dashboard (Control Center) and its static assets.
if [[ -d "${REPO_ROOT}/web" ]]; then
    install -d "${CONTENTS_DIR}/Resources/web"
    cp -R "${REPO_ROOT}/web/." "${CONTENTS_DIR}/Resources/web/"
    echo "Bundled web dashboard assets into ${CONTENTS_DIR}/Resources/web."
fi
# Seed personas for the dashboard workshop from the same file the engine uses.
if [[ -f "${REPO_ROOT}/personas.json" ]]; then
    install -m 644 "${REPO_ROOT}/personas.json" "${CONTENTS_DIR}/Helpers/personas.json"
fi
install -m 755 "${REPO_ROOT}/src/platform/apple_desktop/update_bad_apple.sh" "${CONTENTS_DIR}/Resources/update_bad_apple.sh"
install -m 755 "${REPO_ROOT}/src/platform/apple_desktop/strip_quarantine.sh" "${CONTENTS_DIR}/Resources/strip_quarantine.sh"
install -m 755 "${REPO_ROOT}/src/platform/apple_desktop/install_badapple.sh" "${CONTENTS_DIR}/Resources/install_badapple.sh"
install -m 755 "${REPO_ROOT}/src/platform/apple_bridge/install_badapple_platform.sh" "${CONTENTS_DIR}/Resources/install_badapple_platform.sh"
install -m 755 "${REPO_ROOT}/demo_walkthrough.sh" "${CONTENTS_DIR}/Resources/demo_walkthrough.sh" 2>/dev/null || true
install -m 644 "${REPO_ROOT}/MESH_BRAIN.md" "${CONTENTS_DIR}/Resources/MESH_BRAIN.md" 2>/dev/null || true
install -m 644 "${REPO_ROOT}/tokenizer.json" "${CONTENTS_DIR}/Resources/tokenizer.json" 2>/dev/null || true

if [[ -f "${BUILD_DIR}/libbad_apple.dylib" ]]; then
    install -m 755 "${BUILD_DIR}/libbad_apple.dylib" "${FRAMEWORKS_DIR}/libbad_apple.dylib"
    install_name_tool -id "@rpath/libbad_apple.dylib" "${FRAMEWORKS_DIR}/libbad_apple.dylib" 2>/dev/null || true
fi
install_name_tool -add_rpath "@executable_path/../Frameworks" "${MACOS_DIR}/BadApple" 2>/dev/null || true

cat > "${CONTENTS_DIR}/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleDisplayName</key>
    <string>Bad Apple</string>
    <key>CFBundleDevelopmentRegion</key>
    <string>en</string>
    <key>CFBundleExecutable</key>
    <string>BadApple</string>
    <key>CFBundleIdentifier</key>
    <string>com.badapple.app</string>
    <key>CFBundleLocalizations</key>
    <array>
        <string>en</string>
        <string>es-MX</string>
    </array>
    <key>CFBundleInfoDictionaryVersion</key>
    <string>6.0</string>
    <key>CFBundleName</key>
    <string>Bad Apple</string>
    <key>CFBundlePackageType</key>
    <string>APPL</string>
    <key>CFBundleShortVersionString</key>
    <string>${BUNDLE_VERSION}</string>
    <key>CFBundleVersion</key>
    <string>1</string>
    <key>LSMinimumSystemVersion</key>
    <string>26.0</string>
    <key>LSUIElement</key>
    <true/>
    <key>NSMicrophoneUsageDescription</key>
    <string>Bad Apple listens locally for “hey bad apple”, captures the following prompt, and records meetings you ask it to.</string>
    <key>NSSpeechRecognitionUsageDescription</key>
    <string>Bad Apple uses only Apple’s on-device speech recognizer to transcribe local voice requests and meetings.</string>
    <key>NSSiriUsageDescription</key>
    <string>Bad Apple uses Siri to send spoken requests to its local cognitive substrate.</string>
    <key>NSCalendarsUsageDescription</key>
    <string>Bad Apple reads and creates calendar events when you ask.</string>
    <key>NSRemindersUsageDescription</key>
    <string>Bad Apple lists and creates reminders when you ask.</string>
    <key>NSServices</key>
    <array>
        <dict>
            <key>NSMenuItem</key>
            <dict>
                <key>default</key>
                <string>Bad Apple: Rewrite</string>
            </dict>
            <key>NSMessage</key>
            <string>rewriteWithBadApple</string>
            <key>NSSendTypes</key>
            <array>
                <string>public.utf8-plain-text</string>
            </array>
            <key>NSReturnTypes</key>
            <array>
                <string>public.utf8-plain-text</string>
            </array>
        </dict>
        <dict>
            <key>NSMenuItem</key>
            <dict>
                <key>default</key>
                <string>Bad Apple: Summarize</string>
            </dict>
            <key>NSMessage</key>
            <string>summarizeWithBadApple</string>
            <key>NSSendTypes</key>
            <array>
                <string>public.utf8-plain-text</string>
            </array>
            <key>NSReturnTypes</key>
            <array>
                <string>public.utf8-plain-text</string>
            </array>
        </dict>
        <dict>
            <key>NSMenuItem</key>
            <dict>
                <key>default</key>
                <string>Bad Apple: Proofread</string>
            </dict>
            <key>NSMessage</key>
            <string>proofreadWithBadApple</string>
            <key>NSSendTypes</key>
            <array>
                <string>public.utf8-plain-text</string>
            </array>
            <key>NSReturnTypes</key>
            <array>
                <string>public.utf8-plain-text</string>
            </array>
        </dict>
    </array>
</dict>
</plist>
PLIST

plutil -lint "${CONTENTS_DIR}/Info.plist"

SIGN_SCRIPT="${REPO_ROOT}/src/platform/apple_desktop/sign_bad_apple.sh"
if [[ "${BADAPPLE_NO_SIGN:-0}" == "1" ]]; then
    # Stable local identity when available: an ad-hoc signature changes the
    # cdhash on every rebuild, which invalidates every TCC grant keyed to the
    # previous binary (screen recording, mic, accessibility). A stable cert
    # keeps the designated requirement constant so user grants survive builds.
    IDENTITY="${BADAPPLE_SIGN_IDENTITY:-}"
    if [[ -z "$IDENTITY" ]]; then
        IDENTITY="$(security find-identity -v -p codesigning \
            | sed -n 's/.*"\(Bad Apple Dev[^"]*\)".*/\1/p' | head -1)"
    fi
    if [[ -n "$IDENTITY" ]]; then
        codesign --force --deep --sign "$IDENTITY" "${APP_DIR}"
        echo "Applied stable local signature (${IDENTITY}) — TCC grants persist across rebuilds."
    else
        codesign --force --deep --sign - "${APP_DIR}"
        echo "Applied local ad-hoc signature (BADAPPLE_NO_SIGN=1). Note: ad-hoc changes cdhash per build, breaking TCC grants."
    fi
elif [[ -x "${SIGN_SCRIPT}" ]]; then
    if "${SIGN_SCRIPT}"; then
        echo "Signed: ${APP_DIR}"
    else
        rm -rf "${CONTENTS_DIR}/_CodeSignature"
        echo "Warning: code signing failed or no signing identity was available; continuing with unsigned .app bundle." >&2
    fi
else
    rm -rf "${CONTENTS_DIR}/_CodeSignature"
    echo "Warning: signing script not found at ${SIGN_SCRIPT}; continuing with unsigned .app bundle." >&2
fi

echo "Built: ${APP_DIR}"
echo "Install it in /Applications and launch it once so macOS indexes Execute Bad Apple."
