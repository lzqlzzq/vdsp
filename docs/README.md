# Documentation

This directory documents the public contracts and shared internal architecture
of `vdsp`.

## Shared Runtime, Buffers, and Expressions

- [Runtime and backends](runtime.md) — `<vdsp/backend.hpp>`, host and GPU buffer
  residency, explicit transfers, single terminal synchronization, AOT
  multi-target dispatch, JIT caching, thread-safe error contexts, and internal
  `src/runtime/` helpers.
- [Buffers and packed batches](buffer.md) — `<vdsp/buffer.hpp>`, `vdsp::Buffer<T>`
  and `vdsp::PackedBuffer<T>`, copy-first vs zero-copy rvalue/inplace semantics,
  sequence-start `indices` conventions, `unpack(inplace)`, and allocation
  lifetime (`src/buffer/`).
- [Expression-template pipelines](expr.md) — `<vdsp/expr.hpp>`, concrete
  `Expr<T>` and `PackedExpr<T>` handles, pipe chaining (`|`, `|=`), 1D elementwise arithmetic, DAG
  deduplication, affine linear-combination folding, and alias-safe evaluation
  (`src/expr/`, `src/pointwise/`).

## Operator Contracts

- [Blockwise time-varying FIR filters](operators/fir.md) (`vdsp::fir`)
- [Blockwise RBJ biquad filters](operators/biquad.md) (`vdsp::biquad`)
- [Kaiser-windowed sinc interpolation](operators/interp.md) (`vdsp::interp`)

## Architecture Decisions

- [Operator namespaces](adr/0001-operator-namespaces.md)
- [Expression-template pipeline graphs](adr/0002-expression-template-pipeline-graphs.md)
- [Checked baseline-ISA promise verification](adr/0003-checked-sse2-promise-verification.md)

## Project Guides

- [Build, presets, and installation](../README.md) — CMake presets, build
  options, and `find_package(vdsp)` consumption.
- [Runnable examples](../example/) — standalone CPU, GPU, and packed `varlen`
  programs organized as `example/<operator>/`.
- [Contributor guide](../CONTRIBUTING.md) — architecture invariants, portability
  rules, operator checklist, verification matrix, and Git/PR workflow.
- [Agent guidelines](../AGENTS.md) — autonomous multi-agent workflow rules and
  decision gates.
