# Runtime and Backends

Public backend selection lives in [`<vdsp/backend.hpp>`](../include/vdsp/backend.hpp).
Internal execution, residency validation, JIT compilation caching, device
synchronization, and error translation live in [`src/core/runtime/`](../src/core/runtime/).

## Public Backend API

```cpp
#include <vdsp/backend.hpp>

const bool has_cpu = vdsp::backend_enabled(vdsp::Backend::Cpu);
const halide_device_interface_t *cpu_dev = vdsp::device_interface(vdsp::Backend::Cpu);
```

- Each direct operator infers the backend from the input allocation. CPU is
  always available. An explicit final backend overrides inference. A CPU call
  can read an uploaded signal when the host copy is current.
- `backend_enabled(backend)` reports whether `vdsp` was built with support for
  `backend` (configured via `VDSP_GPU_BACKENDS`). It is a build-time capability
  query, not a hardware or driver probe.
- `device_interface(backend)` returns the Halide runtime device interface used
  by `vdsp` for explicit device operations. It returns `nullptr` for
  `Backend::Cpu` and throws `std::invalid_argument` when `backend` was excluded
  from the build.

Never substitute an arbitrary `halide_*_device_interface()` from outside `vdsp`;
AOT packages bind buffers against the internal `vdsp_rt_*` runtime symbols
returned by `vdsp::device_interface(backend)`.

## Buffer Layout and Residency Model

Public operators operate on `vdsp::Buffer<T>` and `vdsp::PackedBuffer<T>` (see
[buffer.md](buffer.md)), which guarantee nonempty, contiguous, zero-based 1D
storage with length in `[1, INT32_MAX]`.

`vdsp` performs **no implicit host-device signal transfers** and **no silent
backend, JIT, or precision fallbacks**:

| Buffer role | Selected `Backend::Cpu` | Selected GPU (`Metal`, `Cuda`, `OpenCL`) |
|---|---|---|
| Primary signal input | Non-null host storage and `!device_dirty()` | Active device allocation on `device_interface(backend)` and `!host_dirty()` |
| Host-read control buffer (cutoff, ratios) | Non-null host storage and `!device_dirty()` | Non-null host storage and `!device_dirty()` |
| Reused destination | Host storage with no attached device or pending device edits | Existing allocation on the selected device interface |
| Allocated output | Host only | Current on the selected GPU (`device_dirty() == true`), not downloaded |

Callers manage external uploads and downloads explicitly via
`Buffer::copy_to_device(backend)` and `Buffer::copy_to_host()` so chained GPU
calls keep intermediate signals on the device:

```cpp
#include <vdsp/vdsp.hpp>

void transfer_roundtrip(vdsp::Backend backend) {
    vdsp::Buffer<float> x(4096, 0.25f);
    if (backend != vdsp::Backend::Cpu && vdsp::backend_enabled(backend)) {
        x.copy_to_device(backend);
        auto y = vdsp::interp::sinc(x, 1.5, 32);
        y.copy_to_host();
    }
}
```

## Synchronization and Lifetime

- Each operator and [`vdsp::run_pipeline` call](pipelines.md) completes before return.
  `runtime::ExecutionScope` retains GPU buffer descriptors and a separate error
  context per submission in stable deques. It checks asynchronous errors after
  `runtime::finish` synchronizes the output. On failure it drains pending work
  before releasing resources.
- Large [FIR waves](operators/fir.md) can require an earlier synchronization.
  FIR in-place calls and overlapping interpolation calls also complete the
  device copy back to the original allocation before return.
- Reuse or destroy arguments after the call. A kernel or copy failure can
  leave a destination partially written. Restore the data before reuse.
- Dirty flags reflect shared sample ranges in the root allocation. A view
  spanning incompatible edits must be synchronized through its slices.
  Callers modifying host memory of a GPU-resident buffer directly through
  `data()` / `operator[]` must call `set_host_dirty()` and `copy_to_device()`.

## Compilation Modes and Multi-Target Dispatch

`VDSP_COMPILATION` selects `AOT` (default, installable) or `JIT` (development)
behind the same public headers and `vdsp::vdsp` CMake target:

- **AOT runtime isolation:** AOT builds generate one shared Halide runtime
  (`vdsp_runtime`) with `runtime_prefixes.export=vdsp_rt_` and
  `runtime_prefixes.internal=vdsp_rt_internal_`. `libvdsp` exports zero
  unprefixed `halide_*` symbols. Multi-target CPU wrappers resolve ISA features
  through a hidden `halide_can_use_target_features` forwarder into
  `vdsp_rt_can_use_target_features`.
- **Multi-target CPU selection:** Standard x86-64 presets compile `AVX2+FMA`
  ahead of the `SSE2` baseline (`x86-64-{linux,osx}-avx-avx2-fma;x86-64-{linux,osx}`);
  arm64 presets target NEON. Always place the baseline CPU target last in
  `VDSP_AOT_TARGETS`.
- **JIT compilation cache** — A `vdsp::kernels` selector keeps a
  `runtime::JitGeneratorSlot` per variant and sample type. The slot serializes
  compilation and caches successful callables by backend. It uses the host
  CPU features and the requested GPU feature.

## Error Handling and Concurrency

- Invalid buffer dimensions, domain violations, mixed backends, stale dirty
  flags, and unsupported `(Backend, dtype)` combinations throw
  `std::invalid_argument`.
- JIT compilation errors, kernel execution errors, device allocation/copy
  failures, and device synchronization errors throw `std::runtime_error`.
- AOT kernels use `-user_context`. CPU invocation uses a stack context.
  GPU submissions keep separate mutex-protected error contexts at stable
  addresses until synchronization. JIT submissions use an explicit
  `Halide::JITUserContext` with the same error handling. Concurrent calls
  on independent buffers are thread-safe.

## Internal Operator Primitives (`src/core/runtime/`)

[operator.hpp](../src/core/runtime/operator.hpp) adapts [signals and controls](buffer.md)
to the runtime. Use `run_same_length` for filters and `run_resizing` for
interpolation. The dispatcher validates the input and creates a
`CallContext<T>`. It commits the result after the callback returns.

1. Use `ctx.require_host_input` to validate each control. Read its host span.
2. Plan the output. For resizing calls, pass the new starts to
   `ctx.set_output_indices` before calling `ctx.ensure_output`.
3. Call `ctx.enqueue` with the output, typed selector and remaining arguments.
   The context supplies the signal. It preserves the flags of buffer arguments.
4. Use `ctx.sync_wave` when an intermediate metadata limit requires completion.

Each call to `ctx.scratch_buffer<U>(width, height)` returns a host-dirty buffer.
CPU requests of up to 4,194,304 elements use separate thread-local slots,
including repeated requests for the same type. Fill each view before use.
Finish all reads and writes before `ctx.sync_wave()` or the end of the call.
The next wave reuses the slots without allocating if their capacity suffices.
Larger requests and GPU metadata use owned storage. CPU vector views borrow
the vector through the synchronous kernel call. GPU submissions retain
metadata through completion. The context writes directly when the operator permits
aliasing or the destination is disjoint. Otherwise it copies back a temporary.
Custom pipelines use [`<vdsp/pipeline.hpp>`](../include/vdsp/pipeline.hpp)
and pass a `vdsp::kernels` selector to `vdsp::run_pipeline`. The destination
must be disjoint from all inputs.

| Helper | Responsibility |
|---|---|
| `runtime::require_host(op, input, buf)` | Enforce `buf.host != nullptr && !buf.device_dirty()` or throw `std::invalid_argument`. |
| `runtime::require_input(op, backend, buf)` | Verify `backend_enabled(backend)` and enforce host residency on CPU or matching `device_interface(backend)` residency with `!buf.host_dirty()` on GPU. |
| `runtime::buffer_backend(op, buf)` | Infer and validate the active `Backend` of `buf` from its `device` handle and `device_interface`. |
| `runtime::resolve` | Select and validate the backend for a signal. |
| `runtime::require_destination` | Check destination residency before dispatch. |
| `runtime::ExecutionScope::enqueue` | Submit a kernel with a per-call context and retain GPU resources. |
| `runtime::invoke_device(op, backend, fn)` | Run low-level `halide_device_interface_t` operations under a per-call error handler. |
| `runtime::finish(op, backend, out)` | Verify GPU output residency and run `device_sync` without downloading device data. |
