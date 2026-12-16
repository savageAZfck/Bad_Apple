#!/usr/bin/env bash
set -euo pipefail

# Build a small, self-contained Piper neural TTS runtime from the local
# distribution and copy it into a release package. The runtime holds the
# standalone Python 3.12 build, piper-tts/onnxruntime and the espeak
# phonemizer data; it does not need a system Python or network at install.
#
# Usage: package_piper_runtime.sh <output_dir>

OUT="${1:?usage: package_piper_runtime.sh <output_dir>}"
REPO_ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
VENV="${BADAPPLE_PIPER_SOURCE_VENV:-$HOME/.local/share/badapple/venv}"
PY_SRC="${BADAPPLE_PIPER_PYTHON:-}"

if [[ -z "${PY_SRC}" ]]; then
    for cand in "$HOME"/.local/share/uv/python/cpython-3.12.*-macos-aarch64-none; do
        if [[ -d "${cand}" && -x "${cand}/bin/python3.12" ]]; then
            PY_SRC="${cand}"
            break
        fi
    done
fi

[[ -x "${VENV}/bin/python3" ]] || { echo "missing source piper venv: ${VENV}" >&2; exit 1; }
[[ -n "${PY_SRC}" && -x "${PY_SRC}/bin/python3.12" ]] || { echo "missing standalone python 3.12 runtime" >&2; exit 1; }
SP="${VENV}/lib/python3.12/site-packages"

rm -rf "${OUT}"
mkdir -p "${OUT}/bin" "${OUT}/lib/python3.12/site-packages"
cp -R "${PY_SRC}" "${OUT}/python"

for name in piper_tts piper onnxruntime onnxruntime.libs numpy numpy.libs espeakng_loader pathvalidate; do
    if [[ -e "${SP}/${name}" ]]; then
        cp -R "${SP}/${name}" "${OUT}/lib/python3.12/site-packages/"
    fi
done
for pattern in 'piper_tts-*.dist-info' 'onnxruntime-*.dist-info' 'numpy-*.dist-info' 'espeakng_loader-*.dist-info' 'pathvalidate-*.dist-info'; do
    for item in ${SP}/${pattern}; do
        [[ -e "${item}" ]] && cp -R "${item}" "${OUT}/lib/python3.12/site-packages/"
    done
done

cat > "${OUT}/bin/python3" <<'EOF'
#!/bin/sh
DIR="$(cd "$(dirname "$0")/.." && pwd)"
exec "$DIR/python/bin/python3.12" "$@"
EOF
cat > "${OUT}/bin/piper" <<'EOF'
#!/bin/sh
DIR="$(cd "$(dirname "$0")/.." && pwd)"
export PYTHONPATH="$DIR/lib/python3.12/site-packages${PYTHONPATH:+:$PYTHONPATH}"
exec "$DIR/python/bin/python3.12" -c 'import sys; from piper_tts.__main__ import main; sys.exit(main())' "$@"
EOF
chmod +x "${OUT}/bin/python3" "${OUT}/bin/piper"

# Smoke-test the bundled voice if it is available on the build machine.
VOICE="${BADAPPLE_PIPER_TEST_VOICE:-$HOME/.local/share/badapple/voices/en_US-amy-medium.onnx}"
if [[ -f "${VOICE}" && -f "${VOICE}.json" ]]; then
    test_dir="$(mktemp -d)"
    printf 'Bad Apple voice check.\n' > "${test_dir}/in.txt"
    if ! "${OUT}/bin/piper" -m "${VOICE}" -c "${VOICE}.json" \
        -i "${test_dir}/in.txt" -f "${test_dir}/out.wav" \
        --length-scale 0.93 --sentence-silence 0.2 >/dev/null 2>&1 \
        || [[ ! -s "${test_dir}/out.wav" ]]; then
        rm -rf "${test_dir}"
        echo "bundled Piper runtime failed its voice smoke test" >&2
        exit 1
    fi
    rm -rf "${test_dir}"
fi

du -sh "${OUT}"
