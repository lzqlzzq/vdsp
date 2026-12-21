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
  by `vdsp` for explicit caller-managed allocations and transfers. It returns
  `nullptr` for `Backend::Cpu` and throws `std::invalid_argument` when `backend`
  was excluded from the build.

Never substitute an arbitrary `halide_*_device_interface()` from outside `vdsp`;
AOT packages bind buffers against the internal `vdsp_rt_*` runtime symbols
returned by `vdsp::device_interface(backend)`.

## Buffer Layout and Residency Model

Unless an operator contract states otherwise, 1D signal and control buffers use
`Halide::Runtime::Buffer<T>` and must be:

- one-dimensional (`dimensions == 1`),
- nonempty with extent in `[1, INT32_MAX]`,
- contiguous (`stride(0) == 1`), and
- zero-based (`min(0) == 0`).

`vdsp` performs **no implicit host-device signal transfers** and **no silent
backend, JIT, or precision fallbacks**:

| Buffer role | Selected `Backend::Cpu` | Selected GPU (`Metal`, `Cuda`, `OpenCL`) |
|---|---|---|
| Primary signal input | Non-null `host` pointer and `!device_dirty()` | Active `device` allocation on `device_interface(backend)` and `!host_dirty()` |
| Host-read control buffer (when specified by an operator) | Non-null `host` pointer and `!device_dirty()` | Non-null `host` pointer and `!device_dirty()` |
| Returned output buffer | Current on host | Current on the selected GPU (`device_dirty() == true`), not downloaded |

Callers manage external uploads and downloads explicitly so chained GPU calls
keep intermediate signals on the device:

```cpp
#include <vdsp/backend.hpp>
#include <HalideBuffer.h>
#include <stdexcept>

void transfer_roundtrip(vdsp::Backend backend) {
    Halide::Runtime::Buffer<float> x(4096);
    x.fill(0.25f);

    if (backend != vdsp::Backend::Cpu) {
        if (x.copy_to_device(vdsp::device_interface(backend))) {
            throw std::runtime_error("device upload failed");
        }
        // Pass x to GPU operators here; outputs stay resident on backend.
        if (x.copy_to_host()) {
            throw std::runtime_error("host download failed");
        }
    }
}
```

## Synchronization and Lifetime

- GPU operators upload small internal metadata tables or grids when required by
  an algorithm and call `device_sync` on the output buffer before returning.
- Because device execution finishes before the function returns, temporary host
  preparations and caller input buffers may be destroyed or reused immediately
  after return without racing asynchronous kernels.
- Halide dirty flags (`host_dirty`, `device_dirty`) live on each `Buffer`
  descriptor independently. When multiple `Buffer` views alias the same host or
  device storage, callers must coordinate dirty flags across those aliases.

## Compilation Modes and Multi-Target Dispatch

`VDSP_COMPILATION` selects `AOT` (default, installable) or `JIT` (development)
behind the same public headers and `vdsp::vdsp` CMake target:

- **AOT runtime isolation:** AOT builds generate one shared Halide runtime
  (`vdsp_runtime`) with `runtime_prefixes.export=vdsp_rt_` and
  `runtime_prefixes.internal=vdsp_rt_internal_`. `libvdsp` exports zero
  unprefixed `halide_*` symbols, preventing collisions with applications that
  link another Halide library. Multi-target CPU wrappers resolve ISA features
  through a hidden `halide_can_use_target_features` forwarder into
  `vdsp_rt_can_use_target_features`.
- **Multi-target CPU selection:** Standard x86-64 presets compile `AVX2+FMA`
  ahead of the `SSE2` baseline (`x86-64-{linux,osx}-avx-avx2-fma;x86-64-{linux,osx}`);
  arm64 presets target NEON. Always place the baseline CPU target last in
  `VDSP_AOT_TARGETS`: Halide selects the first supported target at run time, and
  GPU AOT kernels bind their host wrapper to the final baseline CPU target.
- **JIT compilation cache:** JIT builds construct the native host target in
  `src/runtime/` (`Halide::get_host_target()` plus the requested GPU feature)
  and cache compiled `Halide::Callable` pipelines per `(Backend, Key)`.

## Error Handling and Concurrency

- Invalid buffer dimensions, domain violations, stale dirty flags, and
  uncompiled or unsupported `(Backend, dtype)` combinations throw
  `std::invalid_argument`.
- JIT compilation errors, kernel execution errors, device allocation/copy
  failures, and device synchronization errors throw `std::runtime_error`.
- Every AOT kernel is compiled with `-user_context` and invoked with a
  stack-local, mutex-protected `runtime::ErrorContext` (`Halide::JITUserContext`
  in JIT mode). Concurrent calls on independent buffers are thread-safe and
  never swap process-wide Halide error handlers or trigger Halide's default
  `abort` handler.

## Internal Operator Primitives (`src/runtime/`)

Operator implementations under `src/<operator>/` share these internal helpers
from [`src/runtime/runtime.hpp`](../src/runtime/runtime.hpp) and
[`src/runtime/jit.hpp`](../src/runtime/jit.hpp):

| Helper | Responsibility |
|---|---|
| `runtime::require_host(op, input, buf)` | Enforce `buf.host != nullptr && !buf.device_dirty()` or throw `std::invalid_argument`. |
| `runtime::require_input(op, backend, buf)` | Verify `backend_enabled(backend)` and enforce host residency on CPU or matching `device_interface(backend)` residency with `!buf.host_dirty()` on GPU. |
| `runtime::buffer_backend(op, buf)` | Infer and validate the active `Backend` of `buf` from its `device` handle and `device_interface`. |
| `runtime::invoke(op, backend, out, kernel, args...)` | Execute an AOT kernel with a per-call `ErrorContext` or a JIT `Halide::Callable`, translate non-zero statuses into `std::runtime_error`, and call `finish`. |
| `runtime::invoke_device(op, backend, fn)` | Run low-level `halide_device_interface_t` operations under a per-call error handler. |
| `runtime::finish(op, backend, out)` | Verify GPU output residency and run `device_sync` without downloading device data. |
| `runtime::JitCache<Key>` | Thread-safe per-operator cache mapping `(Backend, Key)` to compiled `Halide::Callable` instances. |
