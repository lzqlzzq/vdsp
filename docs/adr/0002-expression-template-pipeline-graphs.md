# ADR 0002 — Expression-template pipeline graphs

Status — Tier 1 partially implemented. Tier 2 deferred.

## Constraint

C++20 expression templates can capture an operator chain through `operator|`
or a future `vdsp::graph` builder. The C++ compiler can specialize a traversal
of the resulting syntax tree. The installed AOT package contains runtime
headers and a fixed set of compiled kernels. It has no Halide compiler or LLVM
to generate fused machine code for an arbitrary new tree.

## Tier 1 — Execution graph for AOT and JIT

The executor validates a typed DAG and plans sequence boundaries before
dispatch. It tracks last use and reuses compatible temporary allocations
within one evaluation. Cross-call allocation reuse and shared uploads of
common sequence metadata are deferred. Operators prepare metadata per stage.

The framework retains arguments on an ordered device queue and performs
one terminal device synchronization. Large [FIR](../operators/fir.md) calls
can drain earlier between waves. The biquad scan also has internal GPU-to-host
dependencies. On failure the frame drains before releasing retained storage.
Standalone synchronous invocation remains available.

Preserve the per-piece cutoff grid and sequence isolation of [FIR](../operators/fir.md).

Consider folding scalar gains into FIR taps or biquad numerator coefficients.
Combine two linear time-invariant FIR stages by convolving their taps only
when intermediate truncation, delay, and boundary extension are equivalent.
Check rounding budgets and observable in-place writes before each rewrite.

## Tier 2 — Kernel fusion

In development, compose eligible buildAlgorithm subgraphs as Halide Func
expressions. Schedule the resulting graph in JIT mode. For known graphs,
offer an optional consumer CMake generator at build time. Ship its compiled
AOT artifacts with the consumer. Cache by graph structure, type and target.

Preserve global synchronization across the two-pass biquad affine chunk scan
and between large-filter overlap-save Stockham stages. Treat variable-rate
sinc_interp as a clock-domain crossing. Recompute lengths, sample locations
and sequence starts before scheduling downstream stages. These boundaries
limit fusion even when the graph planner can reuse storage.
