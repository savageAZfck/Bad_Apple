#!/usr/bin/env bash
set -euo pipefail

# Package every weight file for the Tri-Brain stack into split tar parts
# (each below GitHub's 2 GiB release-asset limit), plus a SHA-256 manifest.
#
# Two archives are produced so the installer can stream them straight into
# their destinations without a doubled copy on disk:
#   weights-home.tar.*     -> extracted into the console user's home:
#                             .bad_apple/ane (Brain 1 4B ANE)
#                             .cache/huggingface/hub/models--mlx-community--Qwen3-8B-4bit
#                             .cache/huggingface/hub/models--BAAI--bge-small-en-v1.5
#                             .cache/huggingface/hub/q14-mesh (Brain 3 GPU prefix)
#   weights-runtime.tar.*  -> extracted into the installed runtime:
#                             ane_artifacts/qwen14b_tail_q8_coreml (Brain 3 ANE tail)
#
# Usage: package_weights.sh <version> <build_dir>

VERSION="${1:?usage: package_weights.sh <version> <build_dir>}"
BUILD_DIR="${2:?usage: package_weights.sh <version> <build_dir>}"
REPO_ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"

ANE_DIR="${BADAPPLE_4B_ANE_DIR:-$HOME/.bad_apple/ane}"
HF_8B_DIR="${BADAPPLE_8B_HF_DIR:-$HOME/.cache/huggingface/hub/models--mlx-community--Qwen3-8B-4bit}"
HF_BGE_DIR="${BADAPPLE_BGE_HF_DIR:-$HOME/.cache/huggingface/hub/models--BAAI--bge-small-en-v1.5}"
Q14_PREFIX_DIR="${BADAPPLE_Q14_PREFIX_DIR:-$HOME/.cache/huggingface/hub/q14-mesh}"
Q14_TAIL_DIR="${BADAPPLE_Q14_TAIL_DIR:-$REPO_ROOT/ane_artifacts/qwen14b_tail_q8_coreml}"
PART_MB="${BADAPPLE_WEIGHTS_PART_MB:-1800}"

fail() { printf 'error: %s\n' "$*" >&2; exit 1; }

for f in \
    "${ANE_DIR}/conversion_manifest.json" \
    "${HF_8B_DIR}/snapshots/main/model.safetensors" \
    "${Q14_PREFIX_DIR}/model/shard.json" \
    "${Q14_TAIL_DIR}/tail20_manifest.json"; do
    [[ -e "${f}" ]] || fail "missing weight for release packaging: ${f}"
done
# BGE cache may not carry refs/main; require at least one snapshot checkpoint.
compgen -G "${HF_BGE_DIR}/snapshots/*/model.safetensors" >/dev/null || \
    fail "missing BGE embedding weights under ${HF_BGE_DIR}/snapshots"

MANIFEST="${BUILD_DIR}/Bad_Apple-${VERSION}-weights.sha256"
if [[ -e "${MANIFEST}" ]] || compgen -G "${BUILD_DIR}/Bad_Apple-${VERSION}-weights-*.tar.*" >/dev/null; then
    fail "refusing to replace existing weight archive parts"
fi

STAGE="$(mktemp -d "${TMPDIR:-/tmp}/badapple-weights-stage.XXXXXX")"
trap 'rm -rf "${STAGE}"' EXIT
mkdir -p "${STAGE}/home/.bad_apple" "${STAGE}/home/.cache/huggingface/hub" \
    "${STAGE}/runtime/ane_artifacts"

clone_tree() {
    local src="$1" dst="$2"
    cp -cR "${src}" "${dst}" 2>/dev/null || cp -R "${src}" "${dst}"
}

echo "Staging all three brains' weights..."
clone_tree "${ANE_DIR}" "${STAGE}/home/.bad_apple/ane"
clone_tree "${HF_8B_DIR}" "${STAGE}/home/.cache/huggingface/hub/models--mlx-community--Qwen3-8B-4bit"
clone_tree "${HF_BGE_DIR}" "${STAGE}/home/.cache/huggingface/hub/models--BAAI--bge-small-en-v1.5"
clone_tree "${Q14_PREFIX_DIR}" "${STAGE}/home/.cache/huggingface/hub/q14-mesh"
clone_tree "${Q14_TAIL_DIR}" "${STAGE}/runtime/ane_artifacts/qwen14b_tail_q8_coreml"
find "${STAGE}" -name '.DS_Store' -delete 2>/dev/null || true

echo "Creating split weight archives (parts of ${PART_MB} MiB)..."
HOME_BASE="${BUILD_DIR}/Bad_Apple-${VERSION}-weights-home.tar"
RUNTIME_BASE="${BUILD_DIR}/Bad_Apple-${VERSION}-weights-runtime.tar"
( cd "${STAGE}/home" && tar -cf - . ) | split -b "${PART_MB}m" -d -a 2 - "${HOME_BASE}."
( cd "${STAGE}/runtime" && tar -cf - . ) | split -b "${PART_MB}m" -d -a 2 - "${RUNTIME_BASE}."

parts=()
for f in "${HOME_BASE}".?? "${RUNTIME_BASE}".??; do
    [[ -f "${f}" ]] && parts+=("${f}")
done
[[ "${#parts[@]}" -gt 0 ]] || fail "weight archives were not created"
( cd "${BUILD_DIR}" && shasum -a 256 "${parts[@]##*/}" ) > "${MANIFEST}"

echo "Weight archive parts:"
ls -lh "${parts[@]}" | awk '{print "  " $9 " " $5}'
echo "Weight manifest: ${MANIFEST}"
