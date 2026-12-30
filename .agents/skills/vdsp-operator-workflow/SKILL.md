---
name: vdsp-operator-workflow
description: >-
  Orchestrates end-to-end implementation, Roofline optimization, cross-target
  audit, and AGENTS.md-compliant delivery of vdsp Halide DSP operators using
  Orca multi-agent Task DAGs, decision gates, isolated experiment worktrees,
  and an iterative T4-to-T2 verification loop. Activate when designing,
  implementing, migrating, optimizing, or benchmarking a vdsp operator.
---

# vdsp Operator Orchestration Workflow

Use this workflow to deliver or optimize any `vdsp` operator through an Orca
multi-agent Task DAG (`orca orchestration`) with strict separation between
author, experimental optimizer, and independent verifier.

Read [CONTRIBUTING.md](../../../CONTRIBUTING.md) and
[AGENTS.md](../../../AGENTS.md) before starting. Load the active Orca
orchestration guide once per session (`ORCA skills get orchestration`, resolving
`ORCA` from `ORCA_CLI_COMMAND`, `orca-ide`, or `orca` per the `orchestration`
skill).

## Architecture and Role Separation

```mermaid
flowchart TD
    T0["T0: Contract & Boundary Probe\n(Read-only subagent / worker)"] --> G0{"Gate 0: User Approves\nPublic Header & Contract"}
    G0 --> T1["T1: Baseline Implementation & Independent Reference\n(codex / gpt-6.3-astra, worktree: current)"]
    T1 --> T2A["T2a_rK: OpenScale DeepSeek Experimental Lab\n(dsh / openscale, worktree: new-child)"]
    T1 --> T2B["T2b_rK: Cross-Target & ABI Static Audit\n(Verifier worker, read-only)"]
    T2A --> G1{"Gate 1 (Conditional):\nMaterial Trade-off Decision"}
    T2B --> G1
    G1 --> T3["T3_rK: Schedule & Kernel Integration\n(codex / gpt-6.3-astra, current or parallel new-child race)"]
    T3 --> T4["T4_rK: Independent Verifier (Author != Verifier)\n(Fresh worker: 4x CTest + Consumer + Paired A/B & Reference Bench)"]
    T4 --> LOOP{"All 6 Exit Gates Pass?"}
    LOOP -- "No (k < max_rounds)" --> T2A
    LOOP -- "No (k < max_rounds)" --> T2B
    LOOP -- "Yes" --> T5["T5: Readability & Maintainability Scan\n(Independent cleanup: headers, boilerplate, naming, clang-tidy)"]
    T5 --> T5CHG{"Code Edited?"}
    T5CHG -- "Yes" --> T4FIN["T4_final: Independent Post-Cleanup Verification\n(Fresh worker: CTest + audit + Consumer + Paired Bench)"]
    T5CHG -- "No" --> G2{"Gate 2: User Reviews Report\n& Authorizes Commit/Push"}
    T4FIN --> G2
```

Enforce four invariants across every Run:

1. **Zero premature edits**: Do not modify repository source files before the
   user resolves `Gate 0` on the public header signature and mathematical
   contract.
2. **Isolated experimentation**: Give OpenScale DeepSeek (`T2a`) its own
   disposable `--worktree new-child` Git worktree so it can freely edit Halide
   pipelines, inspect `.stmt` and disassembly, and compile/time micro-benchmarks
   without touching the main workspace.
3. **Author is never final verifier**: Always run `T4` (and `T4_final` if `T5`
   edits code) in a fresh worker dispatch separate from `T1`, `T3`, and `T5`.
4. **Final readability gate**: Never open `Gate 2` without completing `T5`
   (readability, boilerplate encapsulation, layout, and `clang-tidy` scan).

## Execution Procedure

### Stage 0: Contract Design and `Gate 0`

1. Run `T0` (read-only `research`/`self` subagent or read-only Orca worker) to:
   - Survey established DSP libraries (`libsoxr`, `libsamplerate`, `SpeexDSP`,
     `FFmpeg`, Audio Toolbox, SciPy) for semantic conventions.
   - Prototype IEEE-754 floating-point and `INT32_MAX` boundary arithmetic in
     Python to expose ULP rounding or index overflow edge cases.
   - Draft `include/vdsp/<operator>.hpp` (self-contained C++20 + Halide runtime
     headers only; operator arguments first; operator-agnostic framing/device
     arguments such as `indices` and `backend` at the tail; `double` scalar
     controls to prevent `Buffer<float>` template deduction conflicts).
2. Create the Orca Run, create `T1`, and block `T1` behind `Gate 0`:
   ```sh
   ORCA orchestration run-create --environment local --objective "Deliver vdsp::<operator>" --json
   ORCA orchestration task-create --environment local --task-title "T1: Baseline <operator> and reference tests" --spec-file <t1_spec.md> --json
   ORCA orchestration gate-create --environment local --task <T1_id> --question "Approve include/vdsp/<operator>.hpp signatures and contract?" --options '["Approve","Revise"]' --json
   ```
3. Present the proposed header and contract to the user. Wait for confirmation,
   then resolve `Gate 0` (`ORCA orchestration gate-resolve`).

### Stage 1: Baseline Implementation (`T1`)

1. Start `T1` in `--worktree current` with `--agent codex --model gpt-6.3-astra --effort high`
   using the `T1` template in [references/task-specs.md](./references/task-specs.md)
   and rules in [references/halide-playbook.md](./references/halide-playbook.md).
2. Require `T1` to:
   - Implement the shared Halide graph, CPU/GPU schedules, Generator, `JitCache<Key>`,
     and host validation without committing to Git.
   - Compare against SciPy or NumPy under the
     [numerical reference rules](../../../CONTRIBUTING.md#numerical-references).
     Cover `AOT`/`JIT` × `Debug`/`Release` and `-check_unsafe_promises`.
   - Freeze baseline benchmark binaries and `libvdsp.so` under
     `build/<run>/baseline/` with `sha256` checksums.
3. End your turn and wait for `T1` `worker_done`.

### Stages 2–4: Closed-Loop Optimization and Verification (`Round k = 1..3`)

Run `T2 -> T3 -> T4` iteratively. Start at `k = 1` with `--deps '["<T1_id>"]'`.
On later rounds (`k > 1`), set `--deps '["<T4_r(k-1)_id>"]'` and feed the prior
round's `report-r<k-1>.md`, `.stmt`, and failing metrics into `T2`.

#### Step A — Parallel Diagnostic Fan-Out (`T2a_rk` ‖ `T2b_rk`)

Create and launch both tasks in parallel from one shell command (follow
`ORCA skills get orchestration --reference references/parallel-start.md`):

- **`T2a_rk` (OpenScale DeepSeek Experimental Lab, `--worktree new-child --name dsh-exp-rk`)**:
  - Attempt native Orca ACP worker launch first using OpenScale:
    ```sh
    ORCA orchestration worker-start --environment local --task <T2a_id> \
      --worktree new-child --name dsh-exp-r<k> \
      --agent dsh --model '["openscale","deepseek/deepseek-v4.1-flash"]' --effort high --json
    ```
  - If Orca is in Terminal tab mode and returns `not_installed` for `dsh`,
    start `--agent codex` (or `--agent antigravity`) in `--worktree new-child --name dsh-exp-r<k>`
    whose spec runs [scripts/run_dsh_lab.py](./scripts/run_dsh_lab.py) (which
    defaults to `'["openscale","deepseek/deepseek-v4.1-flash"]'`) inside that
    isolated child worktree. In that child worktree, OpenScale DeepSeek has
    full permission to modify `src/ops/<operator>/kernel.cpp`, compile
    generators, inspect `.stmt` and disassembly, compute FMA/cache Roofline
    bounds, and benchmark candidate schedules empirically.
- **`T2b_rk` (Portability and ABI Static Auditor, `--worktree current`, read-only)**:
  - Runs [scripts/audit_operator.py](./scripts/audit_operator.py) to verify
    cross-target codegen (`x86-64` Linux/macOS, `arm-64` Linux/macOS, `CUDA sm_70`,
    `OpenCL`, `arm-64-macos-metal`), `0` CPU kernel `malloc`, `0` hot-loop
    integer divides (where required), branch-free vectorized `.stmt` loops,
    `0` Metal `double`/64-bit integer types, `0` unprefixed `halide_*` dynamic
    exports, and clean `ldd` dependencies.

When `T2a_rk` settles, archive its report and winning diff under
`build/<run>/dsh-r<k>/` and release its disposable worker terminal
(`ORCA orchestration worker-release --dispatch <T2a_dispatch>`).

#### Step B — Conditional `Gate 1` and Optimization Integration (`T3_rk`)

1. If `T2a_rk` identifies a material contract, precision, or variant-count
   trade-off (or `< 3%` diminishing returns across rounds), block `T3_rk` with
   `gate-create` (`Gate 1`) and ask the user to choose.
2. Launch `T3_rk` (`--agent codex --model gpt-6.3-astra --effort high`):
   - For a single winning schedule, run in `--worktree current`.
   - When two candidate schedules compete closely, run `T3a_rk` and `T3b_rk` in
     parallel `--worktree new-child` branches, benchmark them head-to-head, and
     integrate only the faster clean candidate into `current`.

#### Step C — Fresh Independent Verification (`T4_rk`) and Loop Predicate

1. Launch `T4_rk` as a **new** worker dispatch (`--deps '["<T3_rk_id>"]'`).
2. `T4_rk` executes the full verification matrix and writes
   `build/<run>/report-r<k>.md` using the schema in
   [references/task-specs.md](./references/task-specs.md):
   - `AOT-Debug`, `AOT-Release`, `JIT-Debug`, `JIT-Release`, baseline-ISA
     `Release`, and `-check_unsafe_promises` CTest + runnable examples.
   - Reproduce the SciPy or NumPy comparisons and verify the declared error limits.
   - [scripts/audit_operator.py](./scripts/audit_operator.py) across all CPU
     and GPU targets, plus fresh-prefix `cmake --install` and standalone Clang
     `test/consumer` with `-Wall -Wextra -Wpedantic -Werror`.
   - Multi-target fallback callback check (forcing baseline ISA matches
     standalone baseline output).
   - 5-to-9 round interleaved `A-B-B-A` paired Release benchmarks at 1 thread
     and multiple threads against `build/<run>/baseline/` and the external
     reference library (such as `libsoxr` for resampling and comparable DSP
     operators) for both execution speed and numerical accuracy.
3. Evaluate the **6 Exit Gates** when `T4_rk` reports:
   - **Gate C1 (Correctness & Bounds)**: Zero test/example failures across all
     configurations; max error strictly below declared thresholds.
   - **Gate C2 (Codegen & IR Hygiene)**: `audit_operator.py` exits `0` (`0`
     kernel `malloc`, clean SIMD `.stmt` loops, `0` Metal 64-bit/`double` ops,
     all CPU/GPU cross-targets generated).
   - **Gate C3 (Package & ABI Hygiene)**: Fresh install + standalone `consumer`
     pass; `0` exported `halide_*` symbols; `0` compiler/LLVM/benchmark-lib
     dependencies in `libvdsp`; `0` leaked source paths; `3rdparty/Halide` clean.
   - **Gate C4 (Roofline & External Reference)**: Meets 1-thread and
     multi-thread performance and precision targets vs Roofline and external
     reference (`libsoxr` where applicable).
   - **Gate C5 (Batching & Non-Regression)**: Multi-block `varlen` speedup
     `> 1.0x` over per-sequence loops on non-trivial batches; no unapproved
     regressions vs `baseline/`.
   - **Gate C6 (Documentation & Evidence)**: Docs, examples, links, and
     `report-r<k>.md` satisfy every reporting field in
     [CONTRIBUTING.md](../../../CONTRIBUTING.md).
4. **Loop or Advance to Stage 5**:
   - **Any gate fails (`k < 3`)**: Append Round `k + 1` tasks (`T2a_r(k+1)`,
     `T2b_r(k+1)`, `T3_r(k+1)`, `T4_r(k+1)`) depending on `T4_rk`, passing the
     exact failure diagnosis back into `T2`.
   - **All 6 gates pass**: Advance to **Stage 5 (`T5`: Readability &
     Maintainability Scan)**.

### Stage 5: Readability & Maintainability Scan (`T5`) and `Gate 2`

1. Launch `T5` (`--deps '["<T4_rk_id>"]'`) using the `T5` template in
   [references/task-specs.md](./references/task-specs.md) to audit and clean up
   readability and maintainability across all touched files:
   - Public headers in `include/vdsp/`: macro-free, pure C++20 declarations with
     `Signal` / `CompatibleBuffer` concepts, zero Halide headers in
     `<vdsp/vdsp.hpp>`, clear parameter order and concise doc comments.
   - Runtime boilerplate encapsulation: hoist repeated residency checks,
     scratch-pool handling, GPU descriptor retention, wave cropping, aliasing
     copy-back, or explicit instantiations into
     `src/core/runtime/operator.hpp` so `src/ops/<operator>/` focuses purely on
     DSP planning and Halide algorithms.
   - Layout, naming, and comments: keep `src/ops/<operator>/{CMakeLists.txt,kernel.cpp,<op>.cpp,...}`
     flat and idiomatic, use explicit domain names, keep comments concise in
     ASD-STE100 English, remove dead code/unused helpers/temporary scaffolding,
     and ensure `clang-tidy` and strict compiler warnings are clean.
   - Documentation and examples: verify `docs/operators/<operator>.md`,
     `docs/README.md`, `example/<operator>/`, and `test/consumer/` match the
     final code verbatim.
2. **Conditional Post-Cleanup Verification (`T4_final`)**:
   - If `T5` makes zero source modifications (`git diff` unchanged), proceed
     directly to `Gate 2`.
   - If `T5` edits any source, header, CMake, or test file, launch a fresh
     independent verifier (`T4_final`, `Author != Verifier`) to confirm zero
     correctness, ABI, codegen, or benchmark regressions before opening `Gate 2`.
3. **Gate 2**: Present the concise verification + readability summary and open
   `Gate 2` (user review before `git commit` / `git push`). Never commit or
   push without explicit user instruction.
