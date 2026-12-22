# Documentation

This directory documents the public contracts and shared internal architecture
of `vdsp`.

## Shared Runtime and Utilities

- [Runtime and backends](runtime.md) — `<vdsp/backend.hpp>`, host and GPU buffer
  residency, explicit transfers, synchronization, AOT multi-target dispatch, JIT
  caching, thread-safe error contexts, and internal `src/runtime/` helpers.
- [Shared utilities](utils.md) — `<vdsp/varlen.hpp>` variable-length batch
  packing and unpacking (`pack_varlen`, `unpack_varlen`), sequence-start
  `indices` conventions, zero-copy rvalue views, alignment, aliasing, and
  allocation lifetime (`src/utils/`).

## Operator Contracts

- [Blockwise time-varying FIR filters](operators/fir.md)

- [Operator contracts](operators/) — per-operator specifications
  (`docs/operators/<operator>.md`) defining supported types, mathematical
  equations, boundary and padding modes, residency rules, accuracy thresholds,
  and benchmark protocols.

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
