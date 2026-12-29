# Buffers and Packed Batches

Public 1D storage types live in [`<vdsp/buffer.hpp>`](../include/vdsp/buffer.hpp)
and are implemented in [`src/core/buffer/`](../src/core/buffer/). Both the buffer header
and `<vdsp/vdsp.hpp>` use a forward declaration for the Halide device interface.
The opt-in [`<vdsp/pipeline.hpp>`](pipelines.md) uses the packaged Halide
runtime headers for `vdsp::run_pipeline`.

## Supported Element Types

- `BufferElement<T>`: `float`, `double`, `std::int32_t`, `std::uint32_t`,
  `std::int64_t`, `std::uint64_t`.
- `Sample<T>`: `float`, `double` (required for the three DSP operators).

Every `Buffer<T>` is nonempty, 1D, contiguous, and zero-based with length in
`[1, INT32_MAX]`.

## Operator constraints

`Signal<S>` accepts a `Buffer<T>` or `PackedBuffer<T>` with a `Sample<T>`
element type. The concept ignores cv and reference qualifiers.
`CompatibleBuffer<C, S>` requires the same sample type for control and signal.

| Signal `S` | Valid control `C` |
|---|---|
| `Buffer<T>` | `Buffer<T>` |
| `PackedBuffer<T>` | `Buffer<T>` or `PackedBuffer<T>` |

Supply one control value per input sample. Packed controls must have the same
sequence starts as the signal. The runtime checks lengths and starts before
dispatch. These constraints apply independently to both FIR band cutoffs.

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
| `PackedBuffer(sequences, bool inplace = false)` | Moves the sole element of an rvalue vector for either flag. Otherwise copies by default or shares adjacent slices in O(k) with `inplace == true` |
| `PackedBuffer(Buffer<T> &&contiguous, indices)` | Zero-copy move of contiguous storage |
| `PackedBuffer::unpack(bool inplace = false)` | Allocates independent copies when `inplace == false`; returns zero-copy cropped views sharing root storage when `inplace == true` |

Validation and device failures leave input sample buffers and sequence lists
intact. A moved vector of starts can already be consumed when the by-value
`indices` parameter is constructed. Keep external memory alive through the
last use of every view that refers to it. An rvalue batch
returns its buffer and starts by value. Transfer calls on rvalues also
return by value.

## Sequence-Start Indexing (`indices`)

Every `PackedBuffer<T>` stores a contiguous `Buffer<T>` and a strictly
increasing `std::vector<std::size_t>` of zero-based sequence starts:

- `indices` is nonempty with `indices.front() == 0` and `indices.back() < size()`.
- No trailing end sentinel is stored; sequence `i` spans
  `[indices[i], indices[i + 1])` (and the last sequence extends to `size()`).
- Structured bindings unpack `(buffer, indices)`: `auto &[buf, idx] = packed;`.

When replacing the mutable buffer, preserve the validity of all sequence
starts. `sequence_length()` throws `std::invalid_argument` if the replacement
is too short and `std::out_of_range` for an unknown sequence.

## Device Residency and Transfers

- `backend()` infers and validates the active backend (`Cpu`, `Metal`, `Cuda`, `OpenCL`).
- `copy_to_device(backend)` explicitly uploads host data to the requested GPU backend.
- `copy_to_host()` downloads device-dirty data back to host storage.
- `device_free()` does nothing without a device allocation. It throws
  `std::invalid_argument` for a crop or a shared allocation. On a unique
  full buffer it discards device edits and marks host storage current.
  Call `copy_to_host()` first to preserve device edits.
- `set_host_dirty(bool dirty = true)` marks host modifications made through
  `data()` / `operator[]` before re-uploading to a GPU backend.


Derived views share host and device dirty ranges. A transfer updates only
the covered samples. Download pending device edits before writing host data.
If a view spans both host and device edits, dirty queries, operator calls and
transfers throw `std::invalid_argument`. Synchronize the modified slices
separately before using the combined view. Independently wrapped pointers
do not share this tracking.


## Destination reuse

Use FIR and biquad functions ending in `_` to write the input allocation.
Use `interp::sinc_into` with an output of the planned size and sequence starts.
Each function returns the destination by reference. The write updates only
the destination range. Validation precedes execution. A device failure can
leave a partial write. See [runtime](runtime.md) for residency rules.
