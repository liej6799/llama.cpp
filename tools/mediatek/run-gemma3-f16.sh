#!/usr/bin/env bash

set -euo pipefail

target=${TARGET:-infinix-lxc-gpu}
llama_cli=${LLAMA_CLI:-/tmp/llama-cli}
model=${MODEL:-/apex/llama-models/gemma-3-270m-it-F16.gguf}
device=${DEVICE:-MediaTek}
threads=${THREADS:-4}

args=(
    /system/bin/linker64
    "$llama_cli"
    --model "$model"
    --device "$device"
    --threads "$threads"
    --interactive
    --conversation
)
args+=("$@")

printf -v remote_command '%q ' "${args[@]}"
exec ssh -t "$target" "$remote_command"
