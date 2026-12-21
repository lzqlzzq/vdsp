#!/bin/sh
set -eu

prefix_map=$1
shift
for arg do
    if [ "$arg" = -DCOMPILING_HALIDE_RUNTIME ]; then
        exec "$@" "$prefix_map"
    fi
done
exec "$@"
