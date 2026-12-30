# Agent Guidelines for vdsp

Read [CONTRIBUTING.md](CONTRIBUTING.md) before inspecting or modifying this
repository. `CONTRIBUTING.md` is the single source of truth for `vdsp`
architecture, C++20 and Halide portability, repository layout, operator
checklists, verification evidence, and Git/PR conventions.

Also consult:

- [README.md](README.md) — build presets, CMake options, usage, and installation
- [docs/README.md](docs/README.md) — shared [runtime](docs/runtime.md),
  [buffer](docs/buffer.md), and [custom pipelines](docs/pipelines.md) contracts plus
  per-operator specifications under [docs/operators/](docs/operators/)
- [.agents/skills/vdsp-operator-workflow/SKILL.md](.agents/skills/vdsp-operator-workflow/SKILL.md)
  — multi-agent operator design, Roofline optimization, and verification workflow

## Operator Orchestration Workflow

Activate [.agents/skills/vdsp-operator-workflow/SKILL.md](.agents/skills/vdsp-operator-workflow/SKILL.md)
whenever designing, implementing, migrating, optimizing, or benchmarking a
`vdsp` operator. Enforce strict role separation across multi-agent runs:

- **Isolate empirical experiments.** Run exploratory Halide schedule, IR
  (`.stmt`), disassembly, and Roofline labs (including OpenScale DeepSeek ACP
  runs) inside disposable child Git worktrees (`--worktree new-child`). Never
  run exploratory edits in the primary integration worktree, and never push
  disposable experiment branches to `origin`.
- **Keep author and final verifier separate (`Author != Verifier`).** Always
  execute final exit-gate verification (`CTest` matrix, `audit_operator.py`,
  relocated `/tmp` install + `test/consumer`, multi-target ISA fallback parity,
  and interleaved `A-B-B-A` paired Release benchmarks) in a fresh verifier
  context independent of the authoring and integration tasks.
- **Run a final readability and maintainability scan (`T5`).** After all
  correctness, codegen, package, and performance exit gates pass, run a
  dedicated readability scan covering public header simplicity, runtime
  boilerplate encapsulation (`src/core/runtime/operator.hpp`), domain naming,
  ASD-STE100 comments, dead code removal, and `clang-tidy` cleanliness. If `T5`
  modifies code, re-run independent verification (`T4`) before `Gate 2`.

## Decision Gates and Authorization

Respect three explicit user decision gates:

1. **Gate 0 — Public API and contract approval:** Do not create or modify public
   headers under [include/vdsp/](include/vdsp/) or change declared contracts
   under [docs/](docs/) before the user approves the exact function signatures
   and mathematical contract.
2. **Gate 1 — Material trade-offs:** Pause and request a user decision whenever
   an optimization introduces precision, memory, binary-size, compile-time, or
   variant-count trade-offs.
3. **Gate 2 — Git commit, push, and PR:** Keep code changes uncommitted until
   verification gates pass and you present the evidence report. Create branches
   (`<type>/<topic>` off `main`), commit, push, or open/merge pull requests only
   when the user explicitly instructs you to do so.

## Non-Negotiable Agent Guardrails

- **No upstream or unportable shortcuts:** Never modify `3rdparty/Halide`. Never
  introduce CPU intrinsics, inline assembly, compiler-specific vector extensions,
  OS headers, file/clock I/O, or environment reads into `include/` or `src/`.
- **No silent fallbacks:** Never mask unsupported `Backend`/dtype requests or
  device failures with implicit CPU execution, JIT fallback, or lower-precision
  casts.
- **Honest hardware reporting:** Never claim GPU, ARM64, or macOS runtime
  verification from cross-compilation alone. Report skipped GPU tests (`exit 77`)
  and missing device/driver failures explicitly, distinguishing environment
  restrictions from code defects.
- **Clean workspace hygiene:** Keep temporary reports, frozen baseline binaries,
  and scratch logs inside `build/` (or conversation scratch directories) so
  untracked artifacts never pollute Git commits or installed packages.
