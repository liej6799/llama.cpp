#!/usr/bin/env bash

set -euo pipefail

REMOTE_HOST="${REMOTE_HOST:-infinix-lxc-gpu}"
LLAMA_CLI="${LLAMA_CLI:-/tmp/llama-cli}"
MODEL="${MODEL:-/apex/llama-models/gemma-3-270m-it-F16.gguf}"
DEVICE="${DEVICE:-MediaTek}"
THREADS="${THREADS:-4}"

ARGS=(
    /system/bin/linker64
    "$LLAMA_CLI"
    --model "$MODEL"
    --device "$DEVICE"
    --threads "$THREADS"
    --interactive
    --conversation
)
ARGS+=("$@")

printf -v REMOTE_COMMAND '%q ' "${ARGS[@]}"
exec ssh -t "$REMOTE_HOST" "$REMOTE_COMMAND"
