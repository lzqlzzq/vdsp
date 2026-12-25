# ADR 0001 — Operator namespaces

Status: Implemented (operator namespace isolation is implemented; `_varlen` / `_` suffixes, `pack_varlen`/`unpack_varlen`, and `sinc_interp` were superseded by `PackedBuffer<T>`, `vdsp::interp::sinc`, and [ADR 0002](0002-expression-template-pipeline-graphs.md) expression templates)

## Context

The unscoped BiquadType enumerators LowPass and HighPass occupy the vdsp
namespace. SincPadding adds ZeroPad, ClampPad, ReflectPad, and CircularPad to
that namespace. A second operator cannot declare the same enumerators there.
Prefixing each verb and each value also makes related APIs harder to discover.

## Decision

Give each new operator a namespace of the form `vdsp::<operator>`. Define a
local `Sample` concept and scoped `Window` and `Boundary` enums for FIR.
Use `vdsp::fir::lowpass`, `highpass`, `bandpass`, and `bandstop` for single
sequences. Append `_varlen` for packed sequences. Append a final underscore
to write the original allocation, as in `lowpass_` and `lowpass_varlen_`.
Keep coefficient construction private. Keep `Backend`, `pack_varlen`, and
`unpack_varlen` in `vdsp`.

## Migration

Defer the existing operators to `refactor/operator-namespaces`. Move biquad
and sinc_interp together because a function and a namespace cannot share
the same name in one scope. Update declarations, symbols, callers, tests,
examples, benchmarks, and documentation atomically. Require consumers to
rebuild. Evaluate a shared `vdsp::Padding` only if the boundary semantics agree.
