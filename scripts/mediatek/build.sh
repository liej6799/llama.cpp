#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd -- "$SCRIPT_DIR/../.." && pwd)"
BUILD_DIR="${BUILD_DIR:-$ROOT_DIR/build-mediatek}"
ANDROID_NDK_PATH="${ANDROID_NDK_HOME:-${ANDROID_NDK_ROOT:-${ANDROID_NDK:-}}}"

CMAKE_ARGS=(
    -S "$ROOT_DIR"
    -B "$BUILD_DIR"
    -DCMAKE_BUILD_TYPE=Release
    -DGGML_MEDIATEK=ON
    -DGGML_CPU=ON
    -DGGML_NATIVE=OFF
    -DLLAMA_CURL=OFF
    -DLLAMA_BUILD_EXAMPLES=OFF
    -DLLAMA_BUILD_SERVER=OFF
    -DLLAMA_BUILD_TESTS=OFF
)

if [[ -n "$ANDROID_NDK_PATH" ]]; then
    CMAKE_ARGS+=(
        -DCMAKE_TOOLCHAIN_FILE="$ANDROID_NDK_PATH/build/cmake/android.toolchain.cmake"
        -DANDROID_ABI="${ANDROID_ABI:-arm64-v8a}"
        -DANDROID_PLATFORM="${ANDROID_PLATFORM:-android-30}"
    )
fi

cmake "${CMAKE_ARGS[@]}" "$@"

BUILD_ARGS=(--build "$BUILD_DIR" --config Release -j)
if [[ -n "${BUILD_TARGET:-}" ]]; then
    read -r -a BUILD_TARGETS <<< "$BUILD_TARGET"
    BUILD_ARGS+=(--target "${BUILD_TARGETS[@]}")
fi

cmake "${BUILD_ARGS[@]}"
