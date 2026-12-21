#!/bin/sh
set -eu

source_map=$1
binary_map=$2
shift 2
for arg do
    if [ "$arg" = -DCOMPILING_HALIDE_RUNTIME ]; then
        exec "$@" "$source_map" "$binary_map"
    fi
done
exec "$@"
