# Sinc interpolation

Include [`<vdsp/interp.hpp>`](../../include/vdsp/interp.hpp). Use
`vdsp::interp::sinc` as a pipe stage closure or direct builder with
`vdsp::interp::Padding` (`ZeroPad`, `ClampPad`, `ReflectPad`, `CircularPad`).
Each rate is the number of **output samples per input sample**. Apply a low-pass
filter before downsampling when the input contains energy above the local output
Nyquist limit.

Because resampling changes sequence length, `vdsp::interp::sinc` sets
`preserves_length = false` and is rejected by `operator|=` at compile time. Use
`.eval()`, value assignment `y = expr`, or `.eval_into(preallocated)` with
`calc_output_length`.

```cpp
#include <vdsp/interp.hpp>

auto y = (x | vdsp::interp::sinc(44100.0 / 48000.0, 64, vdsp::interp::Padding::ReflectPad)).eval();
const auto outLen = vdsp::interp::calc_output_length(x.size(), 44100.0 / 48000.0);
```

See the [CPU example](../../example/interp/cpu.cpp) and
[batch example](../../example/interp/varlen.cpp).

## Clocks and length planning

Use `vdsp::interp::calc_output_length` and `vdsp::interp::calc_input_length`
(single and packed overloads) to plan exact output and prefix lengths before
evaluation. Tap count and padding never change output length.

### Fixed rate

A bounded continued-fraction search recognizes a reduced fraction `p/q` only
when `p, q` are in `[1, 4096]` and `double(p) / q` reproduces `ratio` exactly.
When recognized and `p * taps <= 4,000,000`, **Table** mode uses a normalized
polyphase table of shape `(taps, p)` with division-free indexing. Otherwise,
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

[Single-sequence](../../test/interp/single.cpp) and
[packed](../../test/interp/varlen.cpp) tests compare against direct
double-precision Kaiser-sinc evaluation, requiring relative RMS error below
`1e-5` (CPU `float`), `1e-9` (CPU `double`), and `1e-4` (GPU `float`). Run
`interp_bench` in Release to benchmark fixed, variable, packed, and optional
`libsoxr` HQ/VR comparisons.
