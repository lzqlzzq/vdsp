# Working on vdsp

vdsp is a portable C++20 DSP library built on Halide. See the [build and
installation guide](README.md), the [biquad contract](docs/operators/biquad.md),
the [sinc resampling contract](docs/operators/sinc_resample.md) and the
[operator orchestration workflow](.agents/skills/vdsp-operator-workflow/SKILL.md).

## Architecture

- Use AOT for production and JIT for development. Both modes expose the same
  public API and the same CMake target, `vdsp::vdsp`. Install only AOT packages.
- Keep public headers self-contained. They may depend on the C++ standard
  library and Halide runtime headers. Keep Halide compiler types and arbitrary
  targets internal. Installed consumers must work without Halide or LLVM compilers.
- Respect the selected `vdsp::Backend`. CPU is the default. GPU packages
  include CPU support. Reject unsupported combinations. Avoid implicit CPU or
  JIT fallback, precision changes and environment overrides of the selected device.
- Callers control external data transfers. Validate input residency and document
  algorithm-internal transfers, completion and allocation lifetime.
- Keep backend selection, JIT cache locking, error handling and synchronization
  in `src/runtime/`. Keep parameters, preparation, output ownership, binding,
  algorithms, schedules and Generators in `src/<operator>/`. Add shared
  abstractions only when an actual caller requires them.
- Migrate all callers and remove obsolete entry points, forwarding headers and
  CMake aliases. Organize files by responsibility. Keep hot paths free of
  unnecessary edge-case checks while enforcing their declared contracts.

## Operator changes

1. Define types, layout, dimensions, units, empty-input behavior, state,
   aliasing, device residency, errors and supported backends. Set accuracy
   metrics, thresholds, reference and input range separately for each operator.
2. Implement the CPU baseline. Validate supported GPU variants alongside CPU
   AOT. Provide allocating and in-place entry points for shape- and
   type-preserving operators, or document the exception. In-place operations
   must write the original allocation. Document partial writes on failure.
   Add varlen or streaming only when required.
3. Share one algorithm graph across Generator, JIT and stage experiments.
   Keep the algorithm separate from its schedule.
4. Use `runtime::require_input`, `runtime::require_host` and `runtime::invoke`.
   Give each operator its own `JitCache<Key>`. The shared cache includes the
   backend. Isolate dtype and other compiled variants through keys or templates.
5. Declare sources and variants through `vdsp_add_operator` and
   `vdsp_add_variant` in the operator's CMake file. Supply `CPU_TYPES`, optional
   `GPU_TYPES` and operator-specific `PARAMS`. Register `vdsp_<name>` with the
   `sample_type` parameter. Keep generated bindings in the build directory.
6. Use the single AOT runtime with the `vdsp_rt_` prefix and per-call error
   contexts. Preserve concurrent error handling without swapping global
   handlers or invoking the Halide default abort handler. Extend the shared
   single-output invocation only when an operator requires it.
7. Update affected callers, tests, examples and contracts. Use an independent
   reference or a verifiable mathematical property. Add benchmarks when
   performance is a delivery requirement. Benchmark resampling and comparable
   DSP operators against SoX (`libsoxr`) for both numerical precision and
   execution speed.

## Layout and portability

- Keep public headers in `include/vdsp/`. Maintain shared build policy in
  `cmake/VdspOperators.cmake`. List sources explicitly and keep compiler-only
  sources out of the AOT runtime library.
- Register subdirectories in the root CMake files for tests, examples and
  benchmarks. Define targets in their owning subdirectory. Use
  `<operator>_example_<name>` for example targets.
- Keep operator tests in `test/<operator>/`, shared runtime tests in
  `test/runtime/`, and the standalone installed consumer in `test/consumer/`.
  Put public API and stage measurements in `benchmark/<operator>/`.
- Keep `experiments/` outside Git. Standard presets must work without it.
  Enable local experiments with `-DVDSP_BUILD_EXPERIMENTS=ON`.
- Keep the upstream Halide submodule unchanged. Exclude build outputs,
  compile databases, caches and generated kernels from Git.
- Use C++20 and public Halide APIs in library code. Keep OS APIs, file and
  network I/O, environment access, clocks, intrinsics, assembly and manual ISA
  dispatch outside the library. Set platform, architecture, ISA and backend
  options in CMake and presets. Build the JIT host target in the shared layer.
- Package by platform, architecture and backend. Record the compatibility
  baseline and verify driver requirements. Keep compiler flags conditional
  where needed. Windows is deferred.
- Use standard mutexes and lock guards. Halide manages worker threads. Link
  tests and measurements that use standard threads with `Threads::Threads`.

## Verification

| Change | Required evidence |
|---|---|
| Numerical behavior | Check the independent reference in Debug and Release. Run a precision matrix for float, low cutoff or a new topology. Compare accuracy against SoX (`libsoxr`) where applicable. |
| Algorithm or schedule | Run correctness tests and compare Release stage benchmarks before and after the change, including speed and accuracy against SoX (`libsoxr`) where applicable. |
| Backend, runtime or ownership | Exercise AOT and JIT in Debug and Release on CPU and real supported GPUs. Check dirty flags, lifetime, in-place storage, synchronization, error recovery and cache isolation. |
| Build or package exports | Build affected combinations, install into a fresh prefix and compile the standalone consumer. Check for compiler and source-path dependencies. |
| Documentation or navigation | Check paths, commands, links and claims against the implementation. |

Report the configuration exercised, skipped tests and unverified platforms.
Cross-generation verifies code generation only. A configured GPU requires a
real device. Distinguish device access restrictions from implementation
failures. State the device, target, data range, timing boundary and tolerance
when reporting performance or precision, and record the SoX (`libsoxr`) version,
quality recipe, engine, control granularity and thread count in comparative
reports.
