# Blockwise RBJ biquad

Include [`<vdsp/biquad.hpp>`](../../include/vdsp/biquad.hpp). Use `vdsp::biquad::lowpass`,
`vdsp::biquad::highpass`, and `vdsp::biquad::filter` with `vdsp::biquad::Type`
(`Type::LowPass`, `Type::HighPass`). All biquad stages preserve length
(`preserves_length = true`) and accept both `vdsp::Buffer<T>` and
`vdsp::PackedBuffer<T>`. AOT and JIT share the same algorithm and API.

```cpp
#include <vdsp/biquad.hpp>

auto y = (x | vdsp::biquad::lowpass(cutOff, 48000.0, 0.707, 256)).eval();
x |= vdsp::biquad::highpass(cutOff, 48000.0, 0.707, 256);
```

## Inputs and outputs

Provide `vdsp::Buffer<T>` or `vdsp::PackedBuffer<T>` signals (`float` or
`double`) and matching-length host-resident cutoff controls (`Buffer<T>` or
`PackedBuffer<T>` with matching `indices()`). Every cutoff value is a finite
positive frequency in Hz. Sample rate `sf` and `Q` must be finite and positive.
Chunk size must be in `[1, INT32_MAX - 1]` and the padded extent must fit in a
signed 32-bit index.

Each evaluation starts from zero state. Out-of-place `.eval()` uses the direct
2D flattened kernel when no crossing chunks occur. In-place `|=` and `.eval_into()`
use the alias-safe gather kernel (`biquad_gather` / `biquad_varlen`), preserving
the caller's allocation without reallocating.

## Coefficients and state

The global chunk index is `floor(n / chunkSize)`. Each chunk uses the geometric
mean of its cutoff values (floored at `1e-30` Hz per sample, clamped to
`[sf * 1e-9, sf * 0.5 * (1 - 1e-6)]`) and the RBJ equations.

The transposed direct-form II recurrence computes each sample:

```
y       = b0*x + d1
d1_next = b1*x - a1*y + d2
d2_next = b2*x - a2*y
```

Each chunk yields an affine map of its entering state to its final state. A
double-precision scan computes chunk boundary states, and each chunk reruns in
parallel from its boundary state. For `PackedBuffer<T>`, sequence starts split
chunks into independent pieces and reset filter state at every sequence start.

## Precision and device residency

CPU accepts `float` and `double` signals and runs double recursion. GPU accepts
`float` signals and runs float recursion. Both run host double coefficient
design and boundary scans. CPU reference tests require relative RMS error below
`1e-12` for `double` and `1e-6` for `float` (`1e-4` for GPU `float` at 48 kHz,
`Q = 0.707`, 200–3000 Hz).

Supply a current host signal for CPU or a device-resident `float` signal on the
selected GPU. Every backend reads the cutoff buffer on the host. Invalid inputs
raise `std::invalid_argument`; execution or synchronization failures raise
`std::runtime_error`. See [expr.md](../expr.md) and [runtime.md](../runtime.md).
