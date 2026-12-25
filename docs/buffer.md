# Buffers and Packed Batches

Public 1D storage types live in [`<vdsp/buffer.hpp>`](../include/vdsp/buffer.hpp)
and are implemented in [`src/buffer/`](../src/buffer/). They hide
`<HalideBuffer.h>` completely from public headers and installed packages.

## Supported Element Types

- `BufferElement<T>`: `float`, `double`, `std::int32_t`, `std::uint32_t`,
  `std::int64_t`, `std::uint64_t`.
- `Sample<T>`: `float`, `double` (required for DSP expressions and arithmetic).
- `ArithmeticScalar<S>`: any arithmetic scalar except `bool`.

Every `Buffer<T>` is nonempty, 1D, contiguous, and zero-based with length in
`[1, INT32_MAX]`.

## Copy-First vs Zero-Copy Construction

```cpp
#include <vdsp/buffer.hpp>

vdsp::Buffer<float> owned(1024, 0.5f);              // owned allocation
vdsp::Buffer<float> copy(owned);                    // deep copy on active backend
std::vector<float> vec(1024, 1.0f);
vdsp::Buffer<float> adopted(std::move(vec));        // zero-copy rvalue vector adoption
vdsp::Buffer<float> view(owned.data(), 512, true);  // zero-copy external view (inplace = true)
```

| Constructor / Operation | Behavior |
|---|---|
| `Buffer(const Buffer &)` | Deep-copies on the active backend (host memcpy on CPU, device-to-device copy on GPU) |
| `Buffer(Buffer &&)` | O(1) move; leaves source moved-from |
| `Buffer(std::vector<T> &&)` | Zero-copy adoption into shared root storage |
| `Buffer(T *data, size, bool inplace = false)` | Copies when `inplace == false`; wraps external memory when `inplace == true` |
| `PackedBuffer(sequences, bool inplace = false)` | Allocates and copies when `inplace == false`; zero-copy adopts adjacent slices in O(k) when `inplace == true` |
| `PackedBuffer(Buffer<T> &&contiguous, indices)` | Zero-copy move of contiguous storage |
| `PackedBuffer::unpack(bool inplace = false)` | Allocates independent copies when `inplace == false`; returns zero-copy cropped views sharing root storage when `inplace == true` |

If validation or a device call fails, constructors and `unpack()` throw without
mutating the caller's input containers or buffers.

## Sequence-Start Indexing (`indices`)

Every `PackedBuffer<T>` stores a contiguous `Buffer<T>` and a strictly
increasing `std::vector<std::size_t>` of zero-based sequence starts:

- `indices` is nonempty with `indices.front() == 0` and `indices.back() < size()`.
- No trailing end sentinel is stored; sequence `i` spans
  `[indices[i], indices[i + 1])` (and the last sequence extends to `size()`).
- Structured bindings unpack `(buffer, indices)`: `auto &[buf, idx] = packed;`.

## Device Residency and Transfers

- `backend()` infers and validates the active backend (`Cpu`, `Metal`, `Cuda`, `OpenCL`).
- `copy_to_device(backend)` explicitly uploads host data to the requested GPU backend.
- `copy_to_host()` downloads device-dirty data back to host storage.
- `device_free()` releases device memory on the active backend.
- `set_host_dirty(bool dirty = true)` marks host modifications made through
  `data()` / `operator[]` before re-uploading to a GPU backend.
