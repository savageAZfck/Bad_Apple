#!/usr/bin/env bash
set -euo pipefail

# Install the bundled Tri-Brain weight parts for a release.
#
# Usage: install_release_weights.sh <version> <console_home> <runtime_dir>
#
# Weight parts live on the GitHub release as split tar streams
# (Bad_Apple-<version>-weights-home.tar.00 ... and -runtime.tar.00 ...)
# with a SHA-256 manifest shipped inside the main package. Set
# BADAPPLE_WEIGHTS_LOCAL_DIR to a directory of pre-downloaded parts for
# offline installs.

VERSION="${1:?version required}"
CONSOLE_HOME="${2:?console home required}"
RUNTIME_DIR="${3:?runtime dir required}"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
# Reuse unchanged weight archives from an earlier release when weights.release
# pins one (for example v1.1.0).
WEIGHTS_RELEASE="${BADAPPLE_WEIGHTS_RELEASE:-$(cat "${SCRIPT_DIR}/weights.release" 2>/dev/null || true)}"
WEIGHTS_RELEASE="${WEIGHTS_RELEASE:-v${VERSION}}"
WEIGHTS_VERSION="${WEIGHTS_RELEASE#v}"
REPO="${BADAPPLE_RELEASES_REPO:-savageAZfck/bad-apple-releases}"
URL_BASE="${BADAPPLE_WEIGHTS_URL_BASE:-https://github.com/${REPO}/releases/download/${WEIGHTS_RELEASE}}"
LOCAL_DIR="${BADAPPLE_WEIGHTS_LOCAL_DIR:-}"
MANIFEST="${BADAPPLE_WEIGHTS_MANIFEST:-${SCRIPT_DIR}/weights.sha256}"

fail() { printf 'error: %s\n' "$*" >&2; exit 1; }
[[ -f "${MANIFEST}" ]] || fail "missing weight manifest: ${MANIFEST}"

weights_present() {
    [[ -f "${CONSOLE_HOME}/.bad_apple/ane/conversion_manifest.json" ]] &&
    [[ -f "${CONSOLE_HOME}/.cache/huggingface/hub/models--mlx-community--Qwen3-8B-4bit/snapshots/main/model.safetensors" ]] &&
    [[ -f "${CONSOLE_HOME}/.cache/huggingface/hub/q14-mesh/model/shard.json" ]] &&
    [[ -f "${RUNTIME_DIR}/ane_artifacts/qwen14b_tail_q8_coreml/tail20_manifest.json" ]]
}

if [[ "${BADAPPLE_FORCE_WEIGHTS:-0}" != "1" ]] && weights_present; then
    echo "Bundled Tri-Brain weights already present; skipping download."
else
    work="$(mktemp -d "${TMPDIR:-/tmp}/badapple-weights.XXXXXX")"
    trap 'rm -rf "${work}"' EXIT
    cp "${MANIFEST}" "${work}/weights.sha256"

    echo "Fetching bundled Tri-Brain weights (4B ANE + 8B GPU + split 14B)..."
    while read -r expected name; do
        [[ -n "${expected:-}" && -n "${name:-}" ]] || continue
        out="${work}/${name}"
        if [[ -n "${LOCAL_DIR}" && -f "${LOCAL_DIR}/${name}" ]]; then
            cp "${LOCAL_DIR}/${name}" "${out}"
        else
            curl -fL --retry 3 -C - -o "${out}" "${URL_BASE}/${name}" ||
                fail "could not download ${name} from ${URL_BASE}"
        fi
        actual="$(shasum -a 256 "${out}" | awk '{print $1}')"
        [[ "${actual}" == "${expected}" ]] || fail "checksum mismatch for ${name}"
    done < "${MANIFEST}"

    mkdir -p "${CONSOLE_HOME}/.bad_apple" "${CONSOLE_HOME}/.cache/huggingface/hub" \
        "${RUNTIME_DIR}/ane_artifacts"

    echo "Extracting bundled home weights..."
    home_parts=()
    for f in "${work}"/Bad_Apple-"${WEIGHTS_VERSION}"-weights-home.tar.??; do
        [[ -f "${f}" ]] && home_parts+=("${f}")
    done
    [[ "${#home_parts[@]}" -gt 0 ]] || fail "no home weight parts were downloaded"
    for f in "${home_parts[@]}"; do cat "${f}"; done | tar -xf - -C "${CONSOLE_HOME}"
    rm -f "${home_parts[@]}"

    echo "Extracting bundled 14B ANE tail weights..."
    runtime_parts=()
    for f in "${work}"/Bad_Apple-"${WEIGHTS_VERSION}"-weights-runtime.tar.??; do
        [[ -f "${f}" ]] && runtime_parts+=("${f}")
    done
    [[ "${#runtime_parts[@]}" -gt 0 ]] || fail "no runtime weight parts were downloaded"
    for f in "${runtime_parts[@]}"; do cat "${f}"; done | tar -xf - -C "${RUNTIME_DIR}"
    rm -f "${runtime_parts[@]}"

    printf '%s\n' "${WEIGHTS_VERSION}" > "${CONSOLE_HOME}/.bad_apple/weights.version"
    echo "Bundled Tri-Brain weights installed."
fi

if [[ -f "${CONSOLE_HOME}/.bad_apple/ane/conversion_manifest.json" ]]; then
    printf '%s\n' "${CONSOLE_HOME}/.bad_apple/ane/conversion_manifest.json" > "${CONSOLE_HOME}/.bad_apple/ane_brain"
fi

# install.sh runs as root; keep user state owned by the console user.
if [[ "$(id -u)" -eq 0 ]]; then
    OWNER="$(stat -f '%Su:%Sg' "${CONSOLE_HOME}")"
    for p in \
        "${CONSOLE_HOME}/.bad_apple/ane" \
        "${CONSOLE_HOME}/.bad_apple/ane_brain" \
        "${CONSOLE_HOME}/.bad_apple/weights.version" \
        "${CONSOLE_HOME}/.cache/huggingface/hub/models--mlx-community--Qwen3-8B-4bit" \
        "${CONSOLE_HOME}/.cache/huggingface/hub/models--BAAI--bge-small-en-v1.5" \
        "${CONSOLE_HOME}/.cache/huggingface/hub/q14-mesh"; do
        if [[ -e "${p}" ]]; then chown -R "${OWNER}" "${p}"; fi
    done
    if [[ -d "${RUNTIME_DIR}/ane_artifacts" ]]; then
        chown -R root:wheel "${RUNTIME_DIR}/ane_artifacts" 2>/dev/null || true
    fi
fi
