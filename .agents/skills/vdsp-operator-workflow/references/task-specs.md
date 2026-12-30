# Orca Task Spec Templates and Verification Report Schema

Write each spec to its own file (for example in the coordinator scratch
directory or `build/<run>/specs/`) and pass `--spec-file`. End every new Task
spec with the Orca placement footer line.

---

## `T0`: Contract and Boundary Probe (Read-Only Subagent / Worker)

```markdown
Survey reference implementations and verify numerical edge cases for `vdsp::<operator>` without modifying any repository files.

1. Compare semantic conventions (parameter units, direction, padding, statefulness, batching) across established DSP references (such as `libsoxr`, `libsamplerate`, `SpeexDSP`, `FFmpeg`, SciPy).
2. Run Python boundary probes for IEEE-754 float32/float64 ULP rounding and 31-bit (`INT32_MAX`) index limits.
3. Return a concise design brief containing:
   - Exact self-contained `include/vdsp/<operator>.hpp` declarations (operator parameters first; `indices` and `backend` at the tail; `double` scalar controls).
   - Mathematical definition, domain/range constraints, empty/edge behavior, residency rules, in-place vs allocating-only rationale, and proposed CPU/GPU accuracy limits.

Placement: this machine (local), coordinator pre-gate research.
```

---

## `T1`: Baseline Implementation and Independent Reference (`codex / gpt-6.3-astra`)

```markdown
Implement the approved baseline for `vdsp::<operator>` in `/path/to/workspace` without committing to Git.

## Rules
- Follow `CONTRIBUTING.md`, `AGENTS.md`, and `.agents/skills/vdsp-operator-workflow/references/halide-playbook.md`.
- Keep `3rdparty/Halide` unchanged. Put scratch/build logs under `build/<run>/`.
- Match the approved `include/vdsp/<operator>.hpp` declarations verbatim.

## Deliverables
1. `include/vdsp/<operator>.hpp` and `src/ops/<operator>/{CMakeLists.txt,kernel.cpp,<operator>.cpp,...}` sharing one Halide algorithm graph across AOT and JIT through `src/core/runtime/operator.hpp` and `cmake/VdspPipelines.cmake`.
2. SciPy or NumPy comparisons in `test/<operator>/` following the numerical reference rules in `CONTRIBUTING.md`. Cover parameter extremes, identity/DC invariants, `varlen` per-sequence equivalence, pre-allocation `INT32_MAX` overflow checks, multi-thread concurrency, residency/dirty flags, and `--gpu` skip code `77`.
3. Runnable examples (`example/<operator>/`), benchmark target (`benchmark/<operator>/`), `test/consumer/main.cpp` integration, and `docs/operators/<operator>.md`.
4. Verify `AOT-Debug`, `AOT-Release`, `JIT-Debug`, `JIT-Release`, and `-check_unsafe_promises` CTest (`0` failures), then freeze copies of `libvdsp.so*` and `<operator>_bench` with `sha256sum` under `build/<run>/baseline/`.
5. Attach `build/<run>/t1-baseline-report.md` via `--report-path` in `worker_done`.

Placement: this machine (local), user-authorized workflow.
```

---

## `T2a_rk`: OpenScale DeepSeek Experimental Performance Lab (`--worktree new-child`)

```markdown
Run empirical Roofline diagnosis and Halide kernel/schedule experiments for `vdsp::<operator>` (Round <k>) inside this isolated child worktree.

## Context
- Prior verification report and timings: `/path/to/main/workspace/build/<run>/report-r<k-1>.md` (or `t1-baseline-report.md` on Round 1).
- Read `.agents/skills/vdsp-operator-workflow/references/halide-playbook.md` and `src/ops/<operator>/kernel.cpp`.

## Experimental Objectives
You are in an isolated disposable child Git worktree: you may freely edit `src/ops/<operator>/`, compile the Generator, emit `.stmt` and `.o` files, disassemble hot loops, and run micro-benchmarks against `libsoxr` / the frozen baseline.

1. Compute the single-core FMA and L1/L2 load-port Roofline lower bound for the primary benchmark shapes.
2. Inspect lowered `.stmt` and disassembly to quantify bottlenecks: runtime integer divisions (`idiv`), single-accumulator FMA latency chains, duplicated inlined `Expr`s, unhoisted `varlen` inner-loop predicates, per-task heap allocations, or redundant kernel variants.
3. Prototype and time candidate schedule/algorithm improvements in this worktree (1-thread and multi-thread, portable baseline ISA and AVX2/NEON).
4. Save your quantitative findings, before/after timings, any trade-offs requiring user decision, and the exact verified diff to `/path/to/main/workspace/build/<run>/dsh-r<k>/report.md` and `patch.diff`, then report via `worker_done`.

Placement: this machine (local), isolated child worktree experiment.
```

*(Note: Launch native `--agent dsh --model '["openscale","deepseek/deepseek-v4.1-flash"]' --effort high`. When Orca is in Terminal tab mode and `--agent dsh` returns `not_installed`, dispatch `--agent codex` in the `new-child` worktree to invoke `python3 .agents/skills/vdsp-operator-workflow/scripts/run_dsh_lab.py --model '["openscale","deepseek/deepseek-v4.1-flash"]' --cwd "$PWD" --prompt-file <spec> --out-dir /path/to/main/workspace/build/<run>/dsh-r<k>`.)*

---

## `T2b_rk`: Cross-Target and ABI Static Audit (Read-Only Verifier Worker)

```markdown
Run static code-generation, symbol, IR, and package hygiene audits for `vdsp::<operator>` (Round <k>) without modifying repository source files.

1. Run `.agents/skills/vdsp-operator-workflow/scripts/audit_operator.py` against the built `<operator>_generator` and installed `libvdsp.so`, outputting to `build/<run>/audit-r<k>/`.
2. Verify all CPU targets (`x86-64` Linux/macOS multi-target and baseline SSE2, `arm-64` Linux/macOS NEON) and supported GPU `float32` targets (`CUDA sm_70`, `OpenCL`, `arm-64-macos-metal`).
3. Report every failing assertion (kernel `malloc`, unexpected `idiv`, inner-loop `.stmt` branches/clamps, Metal 64-bit/`double` types, exported `halide_*` symbols, forbidden `ldd` dependencies) in `build/<run>/audit-r<k>/report.md` via `worker_done`.

Placement: this machine (local), user-authorized workflow.
```

---

## `T3_rk`: Schedule and Kernel Optimization Integration (`codex / gpt-6.3-astra`)

```markdown
Integrate Round <k> optimizations and static-audit fixes for `vdsp::<operator>` without committing to Git.

1. Read `build/<run>/dsh-r<k>/report.md` (`patch.diff`) and `build/<run>/audit-r<k>/report.md`.
2. Apply the validated Halide graph/schedule, runtime, and documentation updates cleanly while preserving `CONTRIBUTING.md` portability rules (pure C++20 and public Halide APIs only).
3. Run quick local sanity tests + `audit_operator.py` to confirm zero regressions before handing off to independent verification (`T4_rk`).
4. Summarize integrated changes in `build/<run>/t3-r<k>-summary.md` via `worker_done`.

Placement: this machine (local), user-authorized workflow.
```

---

## `T4_rk`: Fresh Independent Compliance & Paired Benchmark Verifier (`Author != Verifier`)

```markdown
Independently verify `vdsp::<operator>` (Round <k>) against every `CONTRIBUTING.md` and `AGENTS.md` requirement without modifying repository source files.

1. Build and run `ctest` + `<operator>_example_*` across `AOT-Debug`, `AOT-Release`, `JIT-Debug`, `JIT-Release`, standalone baseline-ISA `Release` (`SSE2`), and `-check_unsafe_promises` `Release`.
2. Run `.agents/skills/vdsp-operator-workflow/scripts/audit_operator.py` across all CPU/GPU targets and run a fresh-prefix `cmake --install` + standalone Clang `test/consumer` build with `-Wall -Wextra -Wpedantic -Werror`. Verify multi-target fallback parity against standalone baseline ISA, zero source-tree paths in installed exports, and `git submodule status` cleanliness.
3. Run 5-to-9 rounds of interleaved `A-B-B-A` paired Release benchmarks comparing `build/<run>/baseline/` vs current `Release` (both baseline ISA and multi-target) at `HL_NUM_THREADS=1` and `HL_NUM_THREADS=4`, covering single-sequence, `varlen` batch speedup over per-block loops, stage-only kernel harness, and external reference (`libsoxr` where applicable) speed and accuracy.
4. Write `build/<run>/report-r<k>.md` containing the required sections below and evaluate all 6 Exit Gates (`PASS` / `FAIL` per gate), attaching `--report-path` in `worker_done`.

Placement: this machine (local), independent verification gate.
```

---

## `T5`: Readability & Maintainability Scan (Post-`T4`, Pre-`Gate 2`)

```markdown
Perform a readability, architecture-hygiene, and maintainability scan for `vdsp::<operator>` after `T4` passes all 6 exit gates, without changing public contracts or regressing performance.

## Review Checklist
1. **Public headers (`include/vdsp/`)**: Keep declarations macro-free, concise, and concept-constrained (`Signal`, `CompatibleBuffer`). Keep `<vdsp/vdsp.hpp>` free of Halide headers. Verify consistent parameter ordering and concise doc comments.
2. **Boilerplate encapsulation**: Move repeated `BufferStorage`, residency, scratch-pool, GPU-retention, wave-cropping, aliasing copy-back, or explicit-instantiation boilerplate into `src/core/runtime/operator.hpp` so `src/ops/<operator>/` contains only DSP planning and Halide algorithms.
3. **File layout, naming, and comments**: Maintain the flat `src/ops/<operator>/{CMakeLists.txt,kernel.cpp,<operator>.cpp,...}` structure. Replace cryptic names or leftover experiment scaffolding with clear domain identifiers and concise ASD-STE100 English comments. Remove dead code and unused helpers.
4. **Static cleanliness & docs**: Run `clang-tidy` (when available) and verify strict warnings, docs (`docs/operators/<operator>.md`, `docs/README.md`), runnable examples, and `test/consumer/` match the final code.
5. **Report**: Write `build/<run>/t5-readability-report.md` listing findings, applied refactors (or explicitly stating `no source edits`), and whether `T4_final` independent re-verification is required, then report via `worker_done`.

Placement: this machine (local), final readability gate.
```

---

## Required `report-r<k>.md` Schema (`AGENTS.md` Compliance)

1. **Exit Gate Verdict Table**: Explicit `PASS`/`FAIL` for Gates `C1` (Correctness & Bounds), `C2` (Codegen & IR Hygiene), `C3` (Package & ABI Hygiene), `C4` (Roofline & External Reference), `C5` (Batching & Non-Regression), and `C6` (Documentation & Evidence).
2. **Environment & Configuration**: CPU/GPU hardware, OS, compiler version & flags, CMake/Ninja versions, Halide commit, AOT targets exercised, skipped tests, and unverified platforms/devices.
3. **Correctness & Accuracy Matrix**: Reproduce the SciPy or NumPy comparison. Record library versions, functions, dtypes, input signals, and parameter ranges. Report measured errors across `AOT`/`JIT` × `Debug`/`Release` × `float`/`double` × modes against the declared limits.
4. **Codegen, Symbol & Package Audit**: Results from `audit_operator.py`, multi-target fallback check, `nm -D`, `ldd`, and standalone `test/consumer`.
5. **Paired Statistical Benchmarks & External Reference Comparison**: Interleaved median and min–max range tables (`1-thread` and `multi-thread`, single and `varlen` speedup, stage-only timings), explicitly recording timing boundaries and external reference metadata (`libsoxr` version, quality recipe, engine name, control granularity, and thread count).
