# ADR 0003 — Checked baseline-ISA promise verification

Status: Accepted

## Context

Earlier `Check-Release` runs configured `-check_unsafe_promises` only on
`x86-64-linux-avx-avx2-fma` (`lanes = 8` for `float`, `lanes = 4` for `double`).
Adding `x86-64-linux-check_unsafe_promises` and forcing baseline `SSE2`
dispatch through `vdsp_rt_set_custom_can_use_target_features` during
[FIR](../operators/fir.md) verification exposed two pre-existing defects in
unchanged operators:

1. **`biquad` float32 checked SSE2 code generation failure.** Compiling the
   `biquad` float32 `direct`, `gather`, and `varlen` variants for
   `x86-64-linux-check_unsafe_promises` aborts AOT lowering in Halide
   `CodeGen_LLVM.cpp:1530` with unresolved internal let symbols (`t14400`,
   `t14462`, `t25820`; standalone checked SSE2 fails at `t6963`). Checked AVX2
   and all float64 targets succeed. The failure occurs only when
   `-check_unsafe_promises` instruments the non-FMA `strict_float` recurrence
   path (`!target.has_feature(Target::FMA) && !target.has_gpu_feature()`).
2. **`sinc_interp` double forced checked SSE2 bound assertion.** On two-lane
   CPU targets (`SSE2` and ARM64 `NEON` `double`, `lanes = 2`),
   `RDom tail(0, taps % lanes)` in `src/sinc_interp/pipeline.hpp` has maximum
   extent `1`. Halide folds the one-trip loop into a conditional expression and
   hoists `unsafe_promise_clamped((taps / 2) * 2, 0, taps - 1)` above the
   `taps % 2 != 0` guard. Forced checked SSE2 execution of `sinc_interp_test`
   and `sinc_interp_varlen_test` therefore fails with runtime error `-27`
   (`floor(weights.extent.0 / 2) * 2 <= weights.extent.0 - 1`) whenever the tap
   count is even, even though unchecked builds guard the load.

## Decision

Require every new or modified CPU pipeline to pass `-check_unsafe_promises` on
both native wide SIMD (`AVX2+FMA`) and forced two-lane baseline `SSE2`
(`x86-64-linux-check_unsafe_promises` with runtime feature denial).

Do not place `unsafe_promise_clamped` inside `RDom(0, extent % lanes)` when
`lanes == 2`. Guard the single residual element with `select` and clamped
scalar indexing (`clamp(...)`) on two-lane CPU targets while retaining the
unclamped `RDom` reduction for `lanes > 2`, as implemented in
`src/fir/pipeline.hpp`. Keep `3rdparty/Halide` unmodified.

## Follow-Up Remediation

Address the two existing operators in dedicated branches without bundling
unrelated changes into `feat/fir`:

1. `fix/sinc_interp-checked-sse2`: Replace the `lanes == 2` scalar tail
   `unsafe_promise_clamped` path in `src/sinc_interp/pipeline.hpp`
   (`src/sinc_interp/` was subsequently renamed to `src/interp/`, where this
   `lanes == 2` scalar tail fix is applied) with a
   guarded clamped `select`, covering both `SSE2` and ARM64 `NEON` `double`
   even-tap execution under `-check_unsafe_promises`.
2. `fix/biquad-checked-sse2`: Isolate and rewrite the non-FMA `strict_float`
   recurrence expression in `src/biquad/pipeline.hpp` so float32
   `x86-64-linux-check_unsafe_promises` lowers cleanly without patching
   `3rdparty/Halide`, then enable checked baseline `SSE2` across the full
   repository test matrix.
