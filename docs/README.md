# Documentation

This directory documents the public contracts and shared internal architecture
of `vdsp`.

## Shared Runtime, Buffers, and Pipelines

- [Runtime and backends](runtime.md) — `<vdsp/backend.hpp>`, host and GPU buffer
  residency, explicit transfers, single terminal synchronization, AOT
  multi-target dispatch, JIT caching, thread-safe error contexts, and internal
  `src/core/runtime/` helpers.
- [Buffers and packed batches](buffer.md) — `<vdsp/buffer.hpp>`, `vdsp::Buffer<T>`
  and `vdsp::PackedBuffer<T>`, `Signal` and `CompatibleBuffer`, copy and zero-copy semantics,
  sequence-start `indices` conventions, `unpack(inplace)`, and allocation
  lifetime (`src/core/buffer/`).
- [Custom pipelines](pipelines.md) — build Halide functions in AOT or JIT mode
  and pass a `vdsp::kernels` selector to `vdsp::run_pipeline` from
  [`<vdsp/pipeline.hpp>`](../include/vdsp/pipeline.hpp).

## Operator Contracts

Each [operator](../src/ops/) has a host implementation and a `kernel.cpp`
translation unit shared between AOT and JIT.

- [Blockwise time-varying FIR filters](operators/fir.md) (`vdsp::fir`)
- [Blockwise RBJ biquad filters](operators/biquad.md) (`vdsp::biquad`)
- [Time-invariant IIR filters](operators/iir.md) (`vdsp::iir`)
- [Interpolation and integer resampling](operators/interp.md) (`vdsp::interp`)

## Architecture Decisions

- [Checked baseline-ISA promise verification](adr/0003-checked-sse2-promise-verification.md)

## Project Guides

- [Operator roadmap](roadmap.md) — planned extensions to existing operator
  families and future DSP candidates.

- [Build, presets, and installation](../README.md) — CMake presets, build
  options, and `find_package(vdsp)` consumption.
- [Runnable examples](../example/) — standalone CPU, GPU, and packed `varlen`
  programs organized as `example/<operator>/`.
- [Contributor guide](../CONTRIBUTING.md) — architecture invariants, portability
  rules, operator checklist, verification matrix, and Git/PR workflow.
- [Agent guidelines](../AGENTS.md) — autonomous multi-agent workflow rules and
  decision gates.
