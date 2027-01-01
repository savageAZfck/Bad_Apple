#!/usr/bin/env bash
# Build a single-file Rattle program with the prebuilt aarch64-macos compiler
# and standard-library bundle (punnerud/rattle-macos release).
#   usage: RATTLE=/path/to/rattle RATTLE_LIB=/path/to/rattle-lib-aarch64-macos \
#          build_rattle_mac.sh gemm.rt build/gemm_rattle
set -euo pipefail

src="${1:?source .rt file required}"
out="${2:?output executable required}"
rattle="${RATTLE:?set RATTLE to the rattle-aarch64-macos compiler}"
bundle="${RATTLE_LIB:?set RATTLE_LIB to the unpacked rattle-lib-aarch64-macos folder}"

mkdir -p "$(dirname "$out")"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

flags=(--library-crates core,os,access,heap,global,alloc,std --target aarch64-macos --crate-name app)
deps=()
objs=()
for name in core os access global alloc heap std; do
    deps+=(--interface "$bundle/crates/$name/"*/"$name.interface")
    deps+=(--codegen-interface "$bundle/crates/$name/"*/"$name.codegen-interface")
    objs+=("$bundle/crates/$name/"*/"$name.object")
done
"$rattle" object "${flags[@]}" --baseline --output "$work/app.object" "${deps[@]}" "$src"
"$rattle" link "${flags[@]}" --unproved --output "$out" --executable \
    --native-object "$bundle"/mac-*/shim.o \
    --native-object "$bundle"/mac-*/threads.o \
    "${objs[@]}" "$work/app.object"
