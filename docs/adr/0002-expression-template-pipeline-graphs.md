# ADR 0002 — Expression-template pipeline graphs

Status: Proposed (Deferred — Not Implemented)

## Constraint

C++20 expression templates can capture an operator chain through `operator|`
or a future `vdsp::graph` builder. The C++ compiler can specialize a traversal
of the resulting syntax tree. The installed AOT package contains runtime
headers and a fixed set of compiled kernels. It has no Halide compiler or LLVM
to generate fused machine code for an arbitrary new tree.

## Tier 1 — Execution graph for AOT and JIT

Build a typed directed acyclic graph. Validate shapes, residency, backend,
and aliasing before execution. Plan sequence boundaries. Upload common
varlen indices once per compatible clock domain. Compute the last use of each
temporary. Alternate two arena buffers in linear chains. Reserve extra
slots for live branches. Reuse host and device allocations across executions.

Submit dependent work to an ordered device queue. Keep buffers and metadata
alive through one terminal device_sync. On failure, drain outstanding work
before recycling storage. Keep the existing synchronous API independent.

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
