# ADR 0002 — Expression-template pipeline graphs

**Superseded by direct operators and [Halide pipelines](../pipelines.md).**

## Context

The original implementation built a runtime expression graph from C++ pipe
and arithmetic operators. It validated the graph, planned intermediate
storage and submitted separate kernels. An installed AOT runtime could only
select precompiled kernels. It could not compile an arbitrary new graph into
one fused kernel.

## Decision

Use direct function calls for FIR, biquad and interpolation. Each call owns
its validation, temporary storage and synchronization. The caller controls
destination reuse through named functions. Remove the expression executor,
pipe closures and pointwise arithmetic subsystem.

Define custom fusion as a Halide Func graph. Use the same registered Generator
for build-time AOT compilation and cached development JIT compilation.
Keep the compiler headers opt-in. A standard AOT consumer needs only the
installed package.

## Consequences

Rebuild callers and replace every lazy evaluation with a direct call.
Separate GPU calls synchronize separately. Preserve filter grid boundaries,
sequence resets and the biquad state scan when composing algorithms.
Recalculate output starts and lengths at each interpolation clock change.
