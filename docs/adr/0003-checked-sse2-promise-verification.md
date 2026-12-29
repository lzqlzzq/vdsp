# ADR 0003 — Checked baseline-ISA promise verification

Status: Implemented

## Context

Initial `-check_unsafe_promises` builds targeted `AVX2+FMA` (`lanes = 4` for `double`).
Enabling `x86-64-linux-check_unsafe_promises` (`SSE2`, `lanes = 2` for `double`)
exposed two lowering defects:

1. **Two-lane scalar tails.** On two-lane CPU targets (`SSE2` and ARM64 `NEON`
   `double`), `RDom(0, extent % lanes)` runs at most once. Halide folds the
   one-trip loop and hoists `unsafe_promise_clamped` above the odd-count guard,
   failing with bounds error `-27` on even tap counts.
2. **Biquad `float32` non-FMA recurrence.** Wrapping `cast<double>(x(unsafe_promise_clamped(...)))`
   inside `strict_float` produces a `strict_cast` over a checked `require(...)`
   index. During two-lane `float32` to `float64` widening, parallel closure
   lowering drops the local vector index binding (`CodeGen_LLVM.cpp:1530`).

## Decision

Require CPU pipelines to pass `-check_unsafe_promises` on both wide SIMD
(`AVX2+FMA`) and two-lane baseline targets (`SSE2`):

- Guard single-element `lanes == 2` residuals with `select` and `clamp(...)`
  instead of `RDom(0, extent % lanes)` with `unsafe_promise_clamped`, as in
  [FIR](../../src/ops/fir/kernel.cpp) and [interpolation](../../src/ops/interp/kernel.cpp).
- Define an inlined `Func rerunSample` (`rerunSample(n) = cast<AccT>(x(n))`)
  ahead of `strict_float` in [biquad](../../src/ops/biquad/kernel.cpp) so exact
  sample widening stays outside `strict_float` without allocating a buffer or
  altering unchecked machine code.
- Apply `-check_unsafe_promises` to CPU targets only; upstream Halide GPU
  backends do not implement `halide_error_requirement_failed` with `-user_context`.
