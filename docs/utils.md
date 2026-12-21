# Shared Utilities

Shared non-operator utilities live in [`<vdsp/varlen.hpp>`](../include/vdsp/varlen.hpp)
and [`src/utils/`](../src/utils/). They pack batches of variable-length 1D
buffers into one contiguous buffer for `<operator>_varlen` calls and unpack
packed outputs back into per-sequence buffers or zero-copy views.

## Supported Types and Signatures

```cpp
#include <vdsp/varlen.hpp>

std::vector<Halide::Runtime::Buffer<float>> sequences;
sequences.emplace_back(1024);
sequences.emplace_back(2048);
sequences[0].fill(0.5f);
sequences[1].fill(-0.5f);

auto [packed, indices] = vdsp::pack_varlen(sequences);
auto copied = vdsp::unpack_varlen(packed, indices);
auto views = vdsp::unpack_varlen(std::move(packed), indices);
auto repacked = vdsp::pack_varlen(std::move(views));
```

`VarlenSample` restricts `T` at compile time to 4- and 8-byte scalar types with
explicit library instantiations:

- Floating-point: `float`, `double`
- Signed integers: `std::int32_t`, `std::int64_t`
- Unsigned integers: `std::uint32_t`, `std::uint64_t`

All other element types are rejected at compile time.

## Sequence-Start Indexing (`indices`)

Every packed batch represents sequence boundaries with
`std::vector<std::size_t> indices` containing zero-based start offsets:

- `indices` must be nonempty and strictly increasing (`indices[i] > indices[i - 1]`).
- `indices.front()` must equal `0`.
- `indices.back()` must be strictly less than the packed buffer extent.
- No trailing end sentinel is stored; sequence `i` spans
  `[indices[i], indices[i + 1])`, and the final sequence extends to the packed
  buffer extent.
- The total packed length must fit within `[1, INT32_MAX]`.

All `<operator>_varlen` entry points consume and produce this exact `indices`
format.

## Copy versus Move (`&&`) Semantics

| Overload | Storage behavior | Input state on success |
|---|---|---|
| `pack_varlen(const std::vector<Buffer<T>> &x)` | Allocates a new contiguous buffer on the input backend and copies every sequence | Unchanged |
| `pack_varlen(std::vector<Buffer<T>> &&x)` | Moves `x[0]` without copying when `x.size() == 1`; allocates and copies when `x.size() > 1` | `x` is cleared (`x.empty()`) |
| `unpack_varlen(const Buffer<T> &x, indices)` | Allocates independent zero-based buffers and copies each slice on the input backend | Unchanged |
| `unpack_varlen(Buffer<T> &&x, indices)` | Moves `x` directly when `indices.size() == 1`; otherwise creates disjoint zero-based cropped views without copying samples | `x` is reset (`!x.data() && !x.has_device_allocation()`) |

If validation or a device operation fails, all overloads throw and leave the
caller's input container or buffer intact.

## Residency and Device Execution

- Inputs must be nonempty, contiguous, zero-based 1D buffers.
- The active backend is inferred from each input buffer (`runtime::buffer_backend`):
  a buffer with a device allocation must have a current device copy on an
  enabled GPU backend (`!host_dirty()`); otherwise it must have a current host
  copy (`host != nullptr && !device_dirty()`).
- All buffers passed to `pack_varlen` must reside on the same backend.
- Outputs remain on that backend. GPU copies execute device-to-device and
  synchronize before returning, with no host uploads or downloads.
- Rvalue GPU `unpack_varlen` invokes `halide_device_interface_t::device_crop`
  under a per-call error context (`src/utils/varlen.cpp`). Cropping failures
  throw `std::runtime_error` rather than falling back to copies or host memory.

## Alignment, Aliasing, and Lifetime

- **Alignment:** Input buffers must satisfy natural element alignment
  (`alignof(T)`). Cropped views preserve `alignof(T)` (the supported 4- and
  8-byte element sizes satisfy macOS Metal's 4-byte copy offset and length
  rules), but views at arbitrary offsets do not preserve wider SIMD alignment.
  Backend-specific sub-buffer alignment constraints (such as OpenCL kernel
  sub-buffer offset alignment) remain the caller's responsibility when passing
  views directly to GPU kernels.
- **Allocation retention:** Zero-copy views returned by rvalue `unpack_varlen`
  retain reference-counted ownership of the underlying host and device
  allocations even after the packed parent `Buffer` is reset or destroyed. Keeping
  one small view alive keeps the full packed allocation alive.
- **External storage:** If the packed buffer wrapped externally owned memory,
  that external allocation must outlive every view derived from it.
- **Dirty-flag coordination:** Existing aliases observe writes made through a
  view, but Halide dirty flags are tracked per `Buffer` descriptor. Callers must
  coordinate host/device dirty flags across overlapping aliases and never upload
  stale parent host data over device writes performed through views.

## Exceptions

- Throws `std::invalid_argument` on empty batches or sequences, non-1D /
  non-contiguous / non-zero-based buffers, invalid `indices`, mixed backends,
  stale residency copies, unknown device interfaces, or packed extents above
  `INT32_MAX`.
- Throws `std::runtime_error` when a GPU allocation, device crop, buffer copy,
  or synchronization call fails.
