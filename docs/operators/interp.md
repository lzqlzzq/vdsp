# Interpolation and integer rate conversion

Include [`<vdsp/interp.hpp>`](../../include/vdsp/interp.hpp).
All functions are stateless and belong to `vdsp::interp`.

| Function | Rate control | Filter |
|---|---|---|
| `linear` | Fixed or per input sample | Two-point linear |
| `cubic` | Fixed or per input sample | Four-point Catmull-Rom |
| `sinc` | Fixed or per input sample | Kaiser-windowed sinc |
| `decimate` | Integer divisor | Symmetric anti-aliasing FIR |
| `upsample` | Integer multiplier | Polyphase anti-imaging FIR |

For `linear`, `cubic`, and `sinc`, specify **output samples per input sample**.
Apply a low-pass filter before downsampling with these functions if the signal
contains energy above the local output Nyquist limit.

Each function allocates its result. Append `_into` to write an existing first
argument and return it by reference. The functions accept a final optional backend and infer
the backend from the signal by default. Supply the exact planned size and,
for packed results, the exact output starts. The function validates destination
residency before dispatch. If the destination overlaps the signal or ratios,
the function copies a temporary result back to the original allocation.
A failed direct write can leave partial results. A batch with one start at zero
uses the single-sequence kernel.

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
For `linear` and `cubic`, split each local output position `o * den` into the
quotient `c` and remainder `row` modulo `num`. The kernel uses a precomputed
integer divider and sets `mu = row / num`. Other fixed rates use the host
center and phase grid.

For `sinc`, when recognized and `num * taps <= 4,000,000`, **Table** mode uses a normalized
polyphase table of shape `(taps, num)` with division-free indexing. Otherwise,
**Farrow** mode computes host center/phase grids and evaluates a degree-5
piecewise Chebyshev-Lobatto polynomial across 16 subintervals.

### Variable rate

Pass a host-resident `Buffer<T>` or `PackedBuffer<T>` of finite positive
per-sample ratios matching the signal length (and `indices()` when packed).
The host computes a nondecreasing clock with Neumaier compensated double
summation. For each output index `o`, use the first input interval with
`end > o`. Its input index is `c` and `mu = (o - base) / ratios[c]`.
The host supplies the grid to all three interpolators. Only `sinc` uses Farrow.

## Interpolation and padding

At `mu == 0`, all three interpolators copy `x[c]` bit-for-bit. For other
phases, let `p, x, y, q` denote the padded samples at `c-1, c, c+1, c+2`.

- `linear` computes `(1 - mu) * x + mu * y`.
- `cubic` uses the C1 Catmull-Rom interpolant (Keys parameter `-0.5`).
  Evaluate `((a0 * mu + a1) * mu + a2) * mu + x` with
  `a0 = -0.5*p + 1.5*x - 1.5*y + 0.5*q`,
  `a1 = p - 2.5*x + 2*y - 0.5*q`, and `a2 = (y - p)/2`.
- `sinc` accepts odd or even tap counts in `[2, 16384]`. It multiplies a
  symmetric Kaiser window by the normalized sinc function.

All five functions use the same padding modes.

| Mode | Sample outside the sequence |
|---|---|
| `Padding::ZeroPad` (default) | Zero |
| `Padding::ClampPad` | Nearest endpoint |
| `Padding::ReflectPad` | Reflection with period `max(2 * (L - 1), 1)` |
| `Padding::CircularPad` | Periodic repetition with period `L` |

## Integer factors

Use `calc_decimate_output_length(L, factor)` to compute `1 + (L - 1) / factor`
with integer division. Use `calc_upsample_output_length(L, factor)` to compute
`L * factor`. Pass packed input starts as the third argument to obtain the
total and output starts. Decimation rounds each sequence up separately.
Upsampling multiplies each start by the factor. The input length, factor, and
total output length must each be in `[1, INT32_MAX]`. Length queries are
independent of the FIR limits.

For either conversion, specify `taps` in `[2, 16384]` (default 64). Factor one
copies the signal bit-for-bit after validation. For larger factors `F`, set
`B = clamp(0.15 * taps - 0.5, 3, 14.5)`, `H = ceil(taps / 2)`, and
`K(v) = I0(B * sqrt(1 - v*v)) / I0(B)`. Use
`sinc(u) = sin(pi*u)/(pi*u)` with `sinc(0) = 1`.

- `upsample` requires `taps * F <= 4,000,000`. Output `i*F` copies `x[i]`
  bit-for-bit. Other phases `r = 1..F-1` use `taps` consecutive input samples
  starting at `i - floor((taps - 1)/2)`. For zero-based tap `t`, use
  `u = t - floor((taps - 1)/2) - r/F` and weight `K(u/H) * sinc(u)`.
  Normalize each row to unit DC gain. The continuous window follows the phase.
- `decimate` specifies taps per output period. Center output `o` at input
  `o*F` with zero group delay. Set `D = floor(taps*F/2)` and subtract one
  for even `taps`. Require `2*D + 1 <= 16384`. At offsets `n = -D..D`,
  use `K(n/(F*H)) * sinc(n/F)`. Normalize the entire symmetric FIR to unit
  DC gain. The kernel combines samples at opposite offsets.

## Packed sequences, residency, and errors

Passing a `PackedBuffer<T>` restarts the resampling clock and applies boundary
padding independently for each sequence, returning a `PackedBuffer<T>` with
updated output `indices()`. CPU supports `float` and `double`. GPU supports
`float` only. Ratio buffers must remain host-resident on all backends. Invalid
arguments raise `std::invalid_argument`. Execution or synchronization errors
raise `std::runtime_error`.

The runtime uploads internal metadata and coefficients for GPU execution.
It synchronizes before return. The caller controls signal transfers.

## Accuracy and benchmarks

[Single-sequence tests](../../test/interp/single.cpp) compare against direct
double-precision Kaiser-sinc evaluation. Relative RMS error must be below
`1e-5` (CPU `float`), `1e-9` (CPU `double`), and `1e-4` (GPU `float`).
[Packed tests](../../test/interp/varlen.cpp) compare each sequence with a
separate CPU call. Maximum absolute difference must be at most `1e-6` for
CPU `float` and `1e-12` for CPU `double`, and below `1e-4` for GPU `float`. Run
`interp_bench` in Release to benchmark fixed, variable, packed, and optional
`libsoxr` HQ/VR comparisons.

[Extension tests](../../test/interp/extensions.cpp) compare against a direct
double-precision Hermite or linear reference and full two-sided FIR convolution.
Maximum absolute error on the test inputs must be at most `1e-12` for CPU
`double`, `1e-5` for CPU `float`, and `1e-4` for GPU `float`. For 64 taps
and circular padding, the test requires at least 90 dB of alias rejection,
image rejection, and round-trip SNR at the specified tones. The passband tone
has 1/8 cycle per low-rate sample. The stopband tone has 7/8 cycle per low-rate
sample. These checks exclude the transition band.

Run `interp_bench --smoke` for all five functions, packed comparisons, and
optional fixed-rate `libsoxr` HQ measurements.

## Implementation

The public declarations use [`Signal` and `CompatibleBuffer`](../buffer.md).
The [host](../../src/ops/interp/interp.cpp) uses `RationalRate` or
`PhaseAccumulator` to plan a `SampleGrid`. The [weight caches](../../src/ops/interp/weights.hpp)
mark newly built polyphase tables, decimation coefficients, Farrow coefficients
and normalization buffers host-dirty before device use.
The [kernel](../../src/ops/interp/kernel.cpp) contains the Halide algorithm,
schedule and Generator. AOT and JIT use the same graph.

The [build configuration](../../src/ops/interp/CMakeLists.txt) registers
six pairs of variants. Use the single variant for one sequence, including
a packed buffer with one sequence. The packed variant handles multiple
sequences. All pairs support CPU `float` and `double`. Only the first five
pairs support GPU `float`.

| Single | Packed | Selection |
|---|---|---|
| `table` | `table_varlen` | Fixed-rate `sinc` within the polyphase limit, either integer conversion with factor one, and the upsampling cases below |
| `farrow` | `farrow_varlen` | All other `sinc` calls |
| `polynomial` | `polynomial_varlen` | `linear` or `cubic` with a recognized fixed rational rate |
| `grid` | `grid_varlen` | All other `linear` and `cubic` calls |
| `decimate` | `decimate_varlen` | `decimate` with factor greater than one |
| `upsample` | `upsample_varlen` | CPU `upsample` with factor greater than one, subject to the packed limits below |

GPU upsampling always uses the table variant on the selected device.
For CPU upsampling with factor `F > 1`, the single variant uses one padded
input row. For a batch of `B` sequences with `N` input samples in total,
round the longest sequence length up to a multiple of `64 / sizeof(T)`
samples to get the row width `W`. Use `upsample_varlen` only if all three
conditions hold.

- The dense input has at most twice the original sample count (`B * W <= 2 * N`).
- The padded input (`B * (W + taps - 1)` samples) uses at most 64 MiB.
- The dense output (`B * W * F` samples) uses at most 64 MiB.

If any condition fails, the host selects `table_varlen` on the same CPU
with the same upsampling coefficients. The limits apply separately to
the two temporary buffers.
