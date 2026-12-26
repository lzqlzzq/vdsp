# Runtime and Backends

Public backend selection lives in [`<vdsp/backend.hpp>`](../include/vdsp/backend.hpp).
Internal execution, residency validation, JIT compilation caching, device
synchronization, and error translation live in [`src/runtime/`](../src/runtime/).

## Public Backend API

```cpp
#include <vdsp/backend.hpp>

const bool has_cpu = vdsp::backend_enabled(vdsp::Backend::Cpu);
const halide_device_interface_t *cpu_dev = vdsp::device_interface(vdsp::Backend::Cpu);
```

- `Backend::Cpu` is the default backend for every operator and is always
  compiled into `vdsp::vdsp`.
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
| Returned output buffer | Current on host | Current on the selected GPU (`device_dirty() == true`), not downloaded |

Callers manage external uploads and downloads explicitly via
`Buffer::copy_to_device(backend)` and `Buffer::copy_to_host()` so chained GPU
expressions keep intermediate signals on the device:

```cpp
#include <vdsp/vdsp.hpp>

void transfer_roundtrip(vdsp::Backend backend) {
    vdsp::Buffer<float> x(4096, 0.25f);
    if (backend != vdsp::Backend::Cpu && vdsp::backend_enabled(backend)) {
        x.copy_to_device(backend);
        auto y = (x * 2.0f + 0.5f).eval();  // stays resident on backend
        y.copy_to_host();
    }
}
```

## Synchronization and Lifetime

- Expression evaluation submits all dependent stages onto Halide's ordered
  device stream via `ExecutionFrame::enqueue(...)`, retains per-stage uploaded metadata
  and temporary device buffers in an `ExecutionFrame`, and executes **one
  terminal `device_sync`** (`runtime::finish`) on the final output before
  returning. Large [FIR waves](operators/fir.md) can require an earlier drain.
- If an intermediate stage fails on GPU, the `ExecutionFrame` destructor drains
  outstanding device work via `device_sync` before releasing retained buffers.
- Because device execution finishes before `.eval()` / `.eval_into()` / `|=`
  returns, caller input buffers may be destroyed or reused immediately after
  return without racing asynchronous kernels.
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
- **JIT compilation cache:** JIT builds construct the native host target in
  `src/runtime/` and cache compiled `Halide::Callable` pipelines per
  `(Backend, Key)`.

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

## Internal Operator Primitives (`src/runtime/`)

| Helper | Responsibility |
|---|---|
| `runtime::require_host(op, input, buf)` | Enforce `buf.host != nullptr && !buf.device_dirty()` or throw `std::invalid_argument`. |
| `runtime::require_input(op, backend, buf)` | Verify `backend_enabled(backend)` and enforce host residency on CPU or matching `device_interface(backend)` residency with `!buf.host_dirty()` on GPU. |
| `runtime::buffer_backend(op, buf)` | Infer and validate the active `Backend` of `buf` from its `device` handle and `device_interface`. |
| `runtime::enqueue(op, backend, out, kernel, args...)` | Enqueue an AOT or JIT kernel onto Halide's ordered stream without syncing. |
| `runtime::invoke(op, backend, out, kernel, args...)` | Execute `enqueue` followed by `finish`. |
| `runtime::invoke_device(op, backend, fn)` | Run low-level `halide_device_interface_t` operations under a per-call error handler. |
| `runtime::finish(op, backend, out)` | Verify GPU output residency and run `device_sync` without downloading device data. |
| `runtime::JitCache<Key>` | Thread-safe per-operator cache mapping `(Backend, Key)` to compiled `Halide::Callable` instances. |
