# Sinc interpolation

Include [`<vdsp/interp.hpp>`](../../include/vdsp/interp.hpp). Use
`vdsp::interp::sinc` with
`vdsp::interp::Padding` (`ZeroPad`, `ClampPad`, `ReflectPad`, `CircularPad`).
Each rate is the number of **output samples per input sample**. Apply a low-pass
filter before downsampling when the input contains energy above the local output
Nyquist limit.

Use `sinc` to allocate the result. Use `sinc_into` to write an existing destination
and return it by reference. Both accept a final optional backend. They infer
the backend from the signal by default. Supply the exact planned size and,
for packed results, the exact output starts. The function validates destination
residency before dispatch. If the destination overlaps the signal or ratios,
it copies a temporary result back to the original allocation. A batch with
one start at zero uses the single-sequence kernel.

```cpp
#include <vdsp/interp.hpp>

vdsp::Buffer<float> x(48000, 0.25f);
constexpr double ratio = 44100.0 / 48000.0;
vdsp::Buffer<float> dst(vdsp::interp::calc_output_length(x.size(), ratio));
vdsp::interp::sinc_into(dst, x, ratio, 64, vdsp::interp::Padding::ReflectPad);
```

See the [CPU example](../../example/interp/cpu.cpp) and
[batch example](../../example/interp/varlen.cpp).

## Clocks and length planning

Use `calc_output_length(N, ratio)` or `calc_output_length(ratios)` for one
sequence. For a packed batch, supply sequence starts as the last argument
or pass a `PackedBuffer<T>` of ratios. These overloads return the total and
the output starts. Round each sequence up separately before summing. Use
`ceil(N * ratio)` for a fixed rate and the ceiling of the compensated clock
for varying rates. Tap count and padding do not affect the length.

Only a single sequence has prefix helpers. Use `calc_input_length(M, ratio)`
or `calc_input_length(ratios, M)` for the shortest input prefix whose clock
exceeds `M - 1`. Apply the helper separately to each sequence in a batch.

### Fixed rate

A bounded continued-fraction search recognizes a reduced fraction `num/den` only
when `num, den` are in `[1, 4096]` and `double(num) / den` reproduces `ratio` exactly.
When recognized and `num * taps <= 4,000,000`, **Table** mode uses a normalized
polyphase table of shape `(taps, num)` with division-free indexing. Otherwise,
**Farrow** mode computes host center/phase grids and evaluates a degree-5
piecewise Chebyshev-Lobatto polynomial across 16 subintervals.

### Variable rate

Pass a host-resident `Buffer<T>` or `PackedBuffer<T>` of finite positive
per-sample ratios matching the signal length (and `indices()` when packed).
The host computes a nondecreasing clock with Neumaier compensated double
summation and executes the Farrow filter.

## Interpolation and padding

Supply an odd or even tap count in `[2, 16384]`. Phase zero copies `x[i]`
bit-for-bit. Otherwise, tap weights use a symmetric Kaiser window
(`beta = clamp(0.15 * taps - 0.5, 3, 14.5)`) times normalized `sinc`.

| Mode | Sample outside the sequence |
|---|---|
| `Padding::ZeroPad` (default) | Zero |
| `Padding::ClampPad` | Nearest endpoint |
| `Padding::ReflectPad` | Reflection with period `max(2 * (L - 1), 1)` |
| `Padding::CircularPad` | Periodic repetition with period `L` |

## Packed sequences, residency, and errors

Passing a `PackedBuffer<T>` restarts the resampling clock and applies boundary
padding independently for each sequence, returning a `PackedBuffer<T>` with
updated output `indices()`. CPU supports `float` and `double`; GPU supports
`float` only. Ratio buffers must remain host-resident on all backends. Invalid
arguments raise `std::invalid_argument`; execution or synchronization errors
raise `std::runtime_error`.

## Accuracy and benchmarks

[Single-sequence tests](../../test/interp/single.cpp) compare against direct
double-precision Kaiser-sinc evaluation. Relative RMS error must be below
`1e-5` (CPU `float`), `1e-9` (CPU `double`), and `1e-4` (GPU `float`).
[Packed tests](../../test/interp/varlen.cpp) compare each sequence with a
separate CPU call. Maximum absolute difference must be at most `1e-6` for
CPU `float` and `1e-12` for CPU `double`, and below `1e-4` for GPU `float`. Run
`interp_bench` in Release to benchmark fixed, variable, packed, and optional
`libsoxr` HQ/VR comparisons.

## Implementation

The public declarations use [`Signal` and `CompatibleBuffer`](../buffer.md).
The [host](../../src/ops/interp/interp.cpp) uses `RationalRate` or
`PhaseAccumulator` to plan a `SampleGrid`. The [weight caches](../../src/ops/interp/weights.hpp)
mark newly built polyphase tables, Farrow coefficients and normalization
buffers host-dirty before device use.
The [kernel](../../src/ops/interp/kernel.cpp) contains the Halide algorithm,
schedule and Generator. AOT and JIT use the same graph.
