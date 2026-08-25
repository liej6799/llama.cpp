#!/bin/sh
set -eu

if [ "$#" -ne 4 ] && [ "$#" -ne 5 ] && [ "$#" -ne 7 ]; then
    printf 'Usage: %s LABEL M K N [VARIANT | A.u8 B.u8 C.u8]\n' "$0" >&2
    exit 64
fi

label=$1
m=$2
k=$3
n=$4
variant=${5:-0}
service_pid=$(pgrep -f '^/vendor/bin/hw/android.hardware.neuralnetworks-shim-service-mtk$')
destination="/tmp/apusys-captures/$label"

rm -f /tmp/apusys-capture*.bin /tmp/apusys-capture.log
/system/bin/linker64 /tmp/apusys_capture "$service_pid" >/tmp/apusys-capture.log 2>&1 &
tracer_pid=$!
sleep 1

paths=/system/lib64:/system_ext/lib64:/product/lib64:/vendor/lib64
for directory in /apex/*/lib64; do
    paths="$paths:$directory"
done
if [ "$#" -eq 7 ]; then
    LD_LIBRARY_PATH="$paths" timeout 30s /system/bin/linker64 /tmp/neuron_matmul \
        mtk-mdla_shim "$m" "$k" "$n" "$5" "$6" "$7"
else
    MATMUL_VARIANT="$variant" LD_LIBRARY_PATH="$paths" timeout 30s \
        /system/bin/linker64 /tmp/neuron_matmul \
        mtk-mdla_shim "$m" "$k" "$n"
fi
wait "$tracer_pid"

mkdir -p "$destination"
rm -f "$destination"/*
cp /tmp/apusys-capture*.bin /tmp/apusys-capture.log "$destination"/
printf 'Captured %s at %s\n' "$label" "$destination"
