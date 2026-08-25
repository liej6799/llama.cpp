#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd -- "$SCRIPT_DIR/../.." && pwd)"
BUILD_DIR="${BUILD_DIR:-$ROOT_DIR/build-mediatek-aarch64}"
REMOTE_HOST="${REMOTE_HOST:-infinix-lxc-gpu}"
REMOTE_DIR="${REMOTE_DIR:-/root/llama-mediatek}"
CC="${CC:-aarch64-linux-gnu-gcc}"
CXX="${CXX:-aarch64-linux-gnu-g++}"
CPU_ARM_ARCH="${CPU_ARM_ARCH:-armv8.2-a+dotprod+fp16}"

if ! command -v "$CC" >/dev/null 2>&1 || ! command -v "$CXX" >/dev/null 2>&1; then
    printf 'ARM64 cross compiler not found. Install g++-aarch64-linux-gnu.\n' >&2
    exit 1
fi

BUILD_DIR="$BUILD_DIR" BUILD_TARGET="llama-cli ggml-mediatek-sample" "$SCRIPT_DIR/build.sh" \
    -DCMAKE_SYSTEM_NAME=Linux \
    -DCMAKE_SYSTEM_PROCESSOR=aarch64 \
    -DCMAKE_C_COMPILER="$CC" \
    -DCMAKE_CXX_COMPILER="$CXX" \
    -DCMAKE_EXE_LINKER_FLAGS=-static \
    -DBUILD_SHARED_LIBS=OFF \
    -DGGML_CPU_ARM_ARCH="$CPU_ARM_ARCH" \
    -DGGML_OPENMP=OFF \
    -DGGML_STATIC=ON

LOCAL_BINARY="$BUILD_DIR/bin/llama-cli"
LOCAL_SAMPLE="$BUILD_DIR/bin/ggml-mediatek-sample"
REMOTE_BINARY="$REMOTE_DIR/llama-cli"
REMOTE_SAMPLE="$REMOTE_DIR/ggml-mediatek-sample"

printf -v REMOTE_MKDIR 'mkdir -p -- %q' "$REMOTE_DIR"
ssh "$REMOTE_HOST" "$REMOTE_MKDIR"
scp "$LOCAL_BINARY" "$LOCAL_SAMPLE" "$REMOTE_HOST:$REMOTE_DIR/"

RUN_ARGS=("$@")
if [[ ${#RUN_ARGS[@]} -eq 0 ]]; then
    RUN_ARGS=(--list-devices)
fi

printf -v REMOTE_COMMAND 'chmod +x -- %q %q && %q && %q' \
    "$REMOTE_BINARY" "$REMOTE_SAMPLE" "$REMOTE_SAMPLE" "$REMOTE_BINARY"
for ARG in "${RUN_ARGS[@]}"; do
    printf -v QUOTED_ARG ' %q' "$ARG"
    REMOTE_COMMAND+="$QUOTED_ARG"
done

ssh "$REMOTE_HOST" "$REMOTE_COMMAND"
