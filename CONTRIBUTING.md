# Contributing to vdsp

`vdsp` is a portable C++20 DSP library built on Halide. Before making changes,
review the [build and installation guide](README.md), the
[documentation index](docs/README.md) ([runtime](docs/runtime.md),
[buffers and batches](docs/buffer.md), [custom pipelines](docs/pipelines.md), and
[operator contracts](docs/operators/)),
and the [autonomous agent guidelines](AGENTS.md).

Write all code, comments, documentation, diagrams, commit messages, and pull
requests in English following ASD-STE100 principles: use direct imperative
sentences, one action per procedural step, and consistent terminology.

## Architecture

- Use AOT for production and JIT for development. Both modes expose the same
  public API and the same CMake target, `vdsp::vdsp`. Install only AOT packages.
- Keep the umbrella header and direct operator declarations free of Halide
  headers. Include [`<vdsp/pipeline.hpp>`](include/vdsp/pipeline.hpp) to call
  `vdsp::run_pipeline` with a selector from `vdsp::kernels`. Keep compiler APIs
  in private implementation files and custom Generator sources.
- Respect the selected `vdsp::Backend`. Infer the backend from the signal. GPU
  packages include CPU support. Reject unsupported backend or type combinations
  explicitly. Prohibit implicit CPU or JIT fallback, silent precision changes,
  and environment overrides of the selected device.
- Keep callers in control of external host-device data transfers. Validate input
  residency on entry and document algorithm-internal metadata transfers,
  synchronization, completion, and allocation lifetime.
- Keep backend selection, JIT cache locking, error handling, and device
  synchronization in [src/core/runtime/](src/core/runtime/). Keep buffer storage in
  [src/core/buffer/](src/core/buffer/) and shared validation and divider helpers in
  [src/core/utils/](src/core/utils/). Keep parameter validation and host planning
  in `src/ops/<operator>/<operator>.cpp`. Put the algorithm, schedule and Generator
  in `src/ops/<operator>/kernel.cpp`. Compile this translation unit directly
  for the AOT Generator and the JIT shared library. Share graph builders with
  stage benchmarks through [halide_ir.hpp](src/core/runtime/halide_ir.hpp).
  Keep `buffer_storage.hpp` private to [src/core/](src/core/).
- Migrate every affected caller and remove obsolete entry points, forwarding
  headers, and CMake aliases in the same change. Organize files by
  responsibility. Keep hot paths free of redundant edge-case checks while
  enforcing declared contracts at the boundary.

## Repository Layout and Portability

- Place public headers in [include/vdsp/](include/vdsp/). Maintain shared
  operator build policy in [cmake/VdspOperators.cmake](cmake/VdspOperators.cmake).
  List sources explicitly and keep compiler-only sources out of the AOT library.
- Register subdirectories in the root `CMakeLists.txt` for tests, examples, and
  benchmarks. Define targets in their owning subdirectory. Name example targets
  `<operator>_example_<name>`.
- Place operator tests in [test/](test/) (`test/<operator>/`), shared runtime
  tests in [test/runtime/](test/runtime/), the standalone installed package
  check in [test/consumer/](test/consumer/), runnable examples in
  [example/](example/) (`example/<operator>/`), public API and stage benchmarks
  in [benchmark/](benchmark/) (`benchmark/<operator>/`), shared runtime and
  utility guides in [docs/](docs/), and per-operator contracts in
  [docs/operators/](docs/operators/) (`docs/operators/<operator>.md`).
- Keep `experiments/` untracked outside Git. All standard presets in
  [CMakePresets.json](CMakePresets.json) must configure and build without it.
  Enable local experiments explicitly with `-DVDSP_BUILD_EXPERIMENTS=ON`.
- Keep the upstream `3rdparty/Halide` submodule clean and unmodified. Exclude
  build trees, compile databases, caches, and generated kernels from Git.
- Use standard C++20 and public Halide APIs in library code (`include/` and
  `src/`). Keep OS APIs, file and network I/O, environment access, clocks, CPU
  intrinsics, inline assembly, and manual ISA dispatch outside the library. Set
  platform, architecture, ISA, and backend options in CMake and presets. Build
  the JIT host target in `src/core/runtime/`.
- Package by platform, architecture, and backend. Record the ABI compatibility
  baseline and verify GPU driver requirements. Keep compiler flags conditional
  by toolchain and platform. Ensure installed binaries and archives leak zero
  build-tree or workspace paths. Windows support is deferred.
- Use standard C++ mutexes and lock guards. Let Halide manage worker threads.
  Link tests and benchmarks that spawn standard threads against
  `Threads::Threads`.

## Operator Development Checklist

1. **Define the contract first.** Specify supported sample types, buffer layout,
   dimensions, parameter units, empty-input and boundary behavior, statefulness,
   aliasing, device residency, exception types, and backends in
   `docs/operators/<operator>.md`. Put operator-specific parameters first and
   framing or execution arguments (such as `indices` and `backend`) at the end.
   Set accuracy metrics, strict thresholds, reference formulas, and valid input
   ranges separately for each operator.
2. **Implement the CPU baseline and supported GPU variants.** Validate GPU AOT
   variants alongside CPU AOT. Provide allocating and in-place (`<operator>_`)
   entry points for shape- and type-preserving operators, or document why the
   operator is allocating-only. Write the caller's original allocation on
   in-place calls and document partial-write behavior on failure. Add `varlen`
   or streaming entry points only when required.
3. **Share one algorithm graph.** Reuse a single Halide algorithm definition
   across the AOT Generator, JIT execution, and stage benchmarks. Keep the
   algorithm separate from its schedule.
4. **Use shared runtime primitives.** Declare `Signal` and `CompatibleBuffer`
   constraints in the public header. Instantiate the supported layouts in the
   implementation. Choose `runtime::run_same_length` or `runtime::run_resizing`.
   Use `CallContext` for host controls, output ownership and kernel submission
   (see [docs/runtime.md](docs/runtime.md)).
   Use the [pipeline template](cmake/VdspPipelines.cmake) to generate AOT selectors
   and a separate JIT cache for each variant, sample type and backend.
5. **Register CMake variants declaratively.** Declare operators and variants
   with `vdsp_add_operator` and `vdsp_add_variant` in `src/ops/<operator>/CMakeLists.txt`.
   Supply `CPU_TYPES`, optional `GPU_TYPES`, and operator `PARAMS`. Register the
   Halide Generator as `vdsp_<name>` with a `sample_type` `GeneratorParam`, and
   keep generated headers and objects inside the build directory.
6. **Preserve the prefixed AOT runtime.** Share the single `vdsp_rt_` /
   `vdsp_rt_internal_` AOT runtime with per-call `-user_context` error contexts.
   Maintain thread-safe concurrent error handling without swapping global
   handlers or invoking Halide's abort handler. Extend single-output invocation
   only when an operator produces multiple device outputs.
7. **Deliver tests, examples, docs, and benchmarks.** Update all callers,
   runnable examples, `test/consumer/`, and documentation under `docs/`. Follow
   the [numerical reference rules](#numerical-references) for accuracy tests.
   Add public and stage benchmarks when performance is a requirement.
   Compare resampling and comparable DSP operators against SoX (`libsoxr`) for
   both numerical precision and execution speed.

## Numerical References

- Compare operator outputs with SciPy or NumPy in at least `float64` precision.
  Cover typical inputs and numerical edge cases. Match the documented units,
  normalization, padding, state resets, and chunk and sequence boundaries.
- Prefer an equivalent library function. If it cannot match the contract or
  meet the required precision, compose independent SciPy or NumPy operations.
  Document the reason for this choice.
  Keep production code, tables, and indexing helpers out of the reference.
  Use mathematical invariants and independent C++ tests for additional coverage.
- Check ill-conditioned cases with a second method or higher precision before
  changing expected values. Keep the declared error metric and threshold.
  Never derive expected values from the implementation under test.
- Store reproducible inputs and expected outputs with the tests. Include the
  generator, pinned library versions, and regeneration command for saved data.
  See the [reference generator](test/numerical.py). MATLAB results can provide
  an additional cross-check when available.

## Verification and Reporting

Run local builds, tests, static cross-target audits, and isolated package
checks before opening a pull request:

```sh
cmake --preset linux-x64-release -UCMAKE_SYSTEM_NAME -DCMAKE_CXX_SCAN_FOR_MODULES=OFF -DVDSP_GPU_BACKENDS=
cmake --build --preset linux-x64-release -j
ctest --test-dir build/linux-x64-release --output-on-failure

# Pass repeatable --variant '<params>' flags when an operator defines custom GeneratorParams.
python3 .agents/skills/vdsp-operator-workflow/scripts/audit_operator.py \
    --operator <operator> \
    --generator-bin build/linux-x64-release/src/ops/<operator>/<operator>_generator \
    --shared-lib build/linux-x64-release/libvdsp.so \
    --out-dir build/audit-<operator>
```

| Change category | Required verification evidence |
|---|---|
| Numerical behavior | Verify against the [numerical references](#numerical-references) in Debug and Release (AOT and JIT). Run an extended precision matrix covering `float`, ill-conditioned parameter regimes, or new topologies. Compare accuracy against SoX (`libsoxr`) where applicable. |
| Algorithm or schedule | Pass correctness and `-check_unsafe_promises` tests, pass `audit_operator.py` across CPU and GPU targets, and compare interleaved Release benchmarks (1 thread and multi-thread) before and after the change, including speed and accuracy against SoX (`libsoxr`) where applicable. |
| Backend, runtime, or ownership | Exercise AOT and JIT in Debug and Release on CPU and real supported GPUs. Verify dirty flags, buffer lifetime, in-place aliasing, synchronization, concurrent error recovery, multi-target ISA fallback parity, and JIT cache isolation. |
| Build or package exports | Build affected preset combinations, install AOT into a fresh `/tmp` prefix, and compile and run [test/consumer/](test/consumer/) with strict warnings and without Halide/LLVM compiler paths. Verify zero unprefixed `halide_*` exports and zero embedded workspace paths. |
| Documentation or navigation | Verify every file path, command, relative link, code snippet, and technical claim against the current implementation. |

Include these details in every verification and benchmark report:

- **Scope and skips:** List every configuration exercised, skipped tests (such
  as `exit 77` when a GPU backend is excluded), and unverified platforms.
  Cross-compilation verifies code generation only; a configured GPU backend
  requires physical hardware for runtime verification. Distinguish missing
  device or driver access from implementation failures.
- **Measurement metadata:** State the CPU/GPU model, target ISA, input signal
  distribution and parameter range, timing boundary (public API call versus
  stage kernel), thread count, and error tolerance.
- **External reference metadata:** Record the SciPy or NumPy versions, functions,
  dtypes, parameters, and measured errors. For `libsoxr` comparisons, record
  the version, quality recipe, engine, control granularity, and thread count.
  If `libsoxr` has no equivalent operator API, state this limitation and
  identify the reference implementation.

## Git, Branching, and Pull Request Workflow

### Branching

Branch all work from `main` and target pull requests to `main`. Do not push
directly to `main`. Name topic branches `<type>/<topic>` in lowercase (`kebab-case`
or operator `snake_case`) aligned with Conventional Commits:

| Branch prefix | Purpose | Pattern |
|---|---|---|
| `feat/<topic>` | New operator, public API capability, or backend | `feat/<operator>` |
| `perf/<topic>` | Algorithm, Halide schedule, or runtime performance optimization | `perf/<operator>` |
| `fix/<topic>` | Bug, numerical precision, bounds, or residency fix | `fix/<topic>` |
| `docs/<topic>` | Contracts, guides, and repository documentation | `docs/<topic>` |
| `build/<topic>` | CMake, presets, packaging, or toolchain updates | `build/<topic>` |
| `refactor/<topic>` | Internal cleanup with unchanged behavior and performance | `refactor/<topic>` |
| `test/<topic>` | Test suites, consumer checks, or benchmark harnesses | `test/<topic>` |
| `chore/<topic>` | Repository maintenance, agent skills, or scripts | `chore/<topic>` |

Keep disposable experiment worktrees and scratch branches local; do not push
them to `origin`.

### Commits

Format commit messages according to Conventional Commits in English:

```text
<type>(<optional-scope>): <imperative summary under 72 characters>

<concise explanation of what changed, why, and key verification scope>
```

Allowed `<type>` values match the branch prefixes (`feat`, `perf`, `fix`,
`docs`, `build`, `refactor`, `test`, `chore`, `revert`). Keep commits focused
and atomic. Verify `git status` and `git submodule status` before committing so
build artifacts, scratch files, and `3rdparty/Halide` modifications never enter
version history.

### Pull Requests and Merging

1. Rebase or verify your topic branch cleanly against `origin/main` before
   opening a pull request.
2. Title the pull request with the same Conventional Commit format used for its
   landing commit.
3. Include in the pull request description:
   - Summary of contract, algorithm, schedule, or build changes.
   - Verification matrix exercised, skipped tests, and unverified hardware.
   - Paired before/after performance and accuracy tables (for `feat` and `perf`
     changes).
4. Merge into `main` with a linear history using **squash merge** by default (one
   pull request produces one clean Conventional Commit on `main`), or
   **rebase merge** when preserving separate logical commits is deliberate.
   Delete the remote topic branch after merging.
