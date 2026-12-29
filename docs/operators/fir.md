# Blockwise time-varying FIR filters

Include [`<vdsp/fir.hpp>`](../../include/vdsp/fir.hpp). Use functions in `vdsp::fir`
for both `vdsp::Buffer<T>` and `vdsp::PackedBuffer<T>`. Each preserves length.

| Function | Cutoff arguments | Tap count |
|---|---|---|
| `lowpass` | `cutOff` | Odd or even |
| `highpass` | `cutOff` | Odd |
| `bandpass` | `lowCutOff, highCutOff` | Odd or even |
| `bandstop` | `lowCutOff, highCutOff` | Odd |

```cpp
#include <vdsp/fir.hpp>

auto y = vdsp::fir::lowpass(x, cutOff, 48000.0, 63, 256);
vdsp::fir::highpass_(x, cutOff, 48000.0, 63, 256,
                         vdsp::fir::Window::Hann, vdsp::fir::Boundary::ReflectPad);
```

Defaults are `Window::Kaiser` and `Boundary::Causal`. The optional final
backend defaults to the signal backend. Append `_` to any function name to
update the signal and return it by reference. Parallel convolution reads
neighboring samples. The function computes a temporary result and copies it
back to the original host or device allocation. A cutoff can overlap the
signal. For packed signals, each band cutoff can independently use flat or packed storage.

## Input contract

Use `vdsp::Buffer<T>` or `vdsp::PackedBuffer<T>` with `Sample<T>` (`float` or
`double`) and length `N` in `[1, INT32_MAX]`. Supply finite positive Hz values
for all cutoffs and the sample rate `sf`. Half the sample rate must remain
positive. For two cutoffs, require `low < high` at every sample before clamping.
Use `3` through `16384` taps and `1` through `INT32_MAX` samples per chunk.
Packed signals accept either a flat `Buffer<T>` control of matching total length
or a `PackedBuffer<T>` control with matching `indices()`.

Supply current host cutoff data for every backend. Supply current host signal
data on CPU, or a device-resident `float` signal on GPU. Invalid arguments raise
`std::invalid_argument`. Execution failures raise `std::runtime_error`.
See [buffer.md](../buffer.md) and [runtime.md](../runtime.md)
for residency, in-place aliasing, and synchronization guarantees.

## Coefficient grid

Use global chunks with index `floor(o / chunkSize)`. Truncate the last chunk at
`N`. Split each chunk at every internal sequence start.

For each segment and each cutoff, compute the geometric mean `F` in binary64.
Floor each sample at `1e-30` Hz before taking its natural logarithm. Full
64-sample tiles combine mantissa products and exponent sums with the biquad
Estrin logarithm polynomial. Reuse the first segment's normalized frequencies when
every supplied cutoff buffer is constant over the entire input.

- Single cutoff: `fc = clamp(F, sf * 1e-9, sf * 0.5 * (1 - 1e-6))`.
- Band cutoffs: `fcLow = clamp(FLow, sf * 1e-9, sf * 0.5 * (1 - 2e-6))`,
  `fcHigh = clamp(FHigh, max(fcLow * (1 + 1e-6), sf * 2e-9), sf * 0.5 * (1 - 1e-6))`.

Normalize to `w = 2 fc / sf`. Share equal rows within each wave, limiting the
coefficient table to 16 MiB per wave. A packed plan has three fields per
sample. Split waves at or before `floor(INT32_MAX / 3) = 715827882` samples
so the plan extent product fits in signed 32 bits. A split inside a segment
preserves the mean of the entire segment.

On GPU, count the bytes of coefficient tables and plans retained by this FIR
call. Once the total reaches 64 MiB, synchronize and release completed work
before preparing another wave. The last wave can exceed the threshold by
its own metadata size. A single wave requires no intermediate synchronization.
This limit excludes signal storage and device copies of the metadata.

## Half-kernel design and convolution

Let `K = taps`, `u = m - (K - 1)/2`, `a = 2*pi*m/(K - 1)`, and `r = 2*u/(K - 1)`.
Store the first `ceil(K/2)` symmetric coefficients.

| Window | Weight |
|---|---|
| `Window::Kaiser` | `I0(beta * sqrt(1 - r^2)) / I0(beta)`, `beta = clamp(0.15 K - 0.5, 3, 14.5)` |
| `Window::Hann` | `0.5 - 0.5 cos(a)` |
| `Window::Hamming` | `0.54 - 0.46 cos(a)` |
| `Window::Blackman` | `0.42 - 0.5 cos(a) + 0.08 cos(2a)` |

For each sequence of length `L`, sum `h[k] x[n + D - k]` for `k` in `[0, K)`:

| Boundary | `D` | Extension at index `i` |
|---|---|---|
| `Boundary::Causal` | `0` | Zero |
| `Boundary::ZeroPad` | `floor((K - 1)/2)` | Zero |
| `Boundary::ClampPad` | `floor((K - 1)/2)` | Nearest endpoint |
| `Boundary::ReflectPad` | `floor((K - 1)/2)` | `min(q, P - q)`, `P = max(2(L - 1), 1)`, `q = abs(i) mod P` |
| `Boundary::CircularPad` | `floor((K - 1)/2)` | Nonnegative residue of `i` modulo `L` |

## Verification and measurement

Compare against [full direct convolution](../../test/fir/reference.hpp) in
`long double`. Require maximum absolute error below `1e-12` for CPU `double` and
`1e-5` for CPU or GPU `float`. Run `fir_bench` and `fir_stages` in Release to
measure packed speedup and stage throughput. `libsoxr` has no equivalent
time-varying FIR API.

## Implementation

The public declarations use [`Signal` and `CompatibleBuffer`](../buffer.md).
The [host](../../src/ops/fir/fir.cpp) groups `FilterSegment` entries in
`SegmentScratch`. It uses [design.hpp](../../src/ops/fir/design.hpp) to
synthesize symmetric tap rows. Each CPU wave uses separate
[scratch buffers](../runtime.md) for the tap table and the plan.
The [kernel](../../src/ops/fir/kernel.cpp) contains the Halide algorithm,
schedule and Generator. AOT and JIT use the same graph.
