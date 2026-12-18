# Sinc resampling

Include [`<vdsp/sinc_resample.hpp>`](../../include/vdsp/sinc_resample.hpp).
Use `sinc_resample(x, rate, taps, padding, backend)` for a single sequence.
Each rate is the number of **output samples per input sample**. A rate
above one upsamples. A rate below one downsamples. Apply a low-pass filter
before downsampling if the input contains energy above the local output
Nyquist limit. This interpolator does not adapt the cutoff to the rate.

Use a nonempty, contiguous, zero-based 1D signal of length `L`. Supply a
finite positive `double` or a buffer of finite positive rates of the same
type, layout and length as the signal. All input and output lengths,
including the requested counts for planning, must be in `[1, INT32_MAX]`.
Every call starts a new clock at zero. The [CPU example](../../example/sinc_resample/cpu.cpp)
uses both rate forms.

## Clocks and length planning

The host-only helpers and the operator use the same clock. The tap count
and padding never change output length. For an output clock `Phi`, the
count is `M = ceil(Phi[L])`. Output index `o` in `[0, M)` belongs to the
interval with `Phi[i] <= o < Phi[i + 1]`. The input position is `i + mu`,
where `mu` is the fraction of the interval up to `o`. The shortest prefix
for `outputs` satisfies `Phi[prefix] > outputs - 1`. Truncating a signal
can change samples near the new padding boundary.

### Fixed rate

Call `sinc_resample_output_length(L, ratio)` or
`sinc_resample_input_length(outputs, ratio)`. A bounded continued fraction
search recognizes a reduced fraction `p/q` only when both factors are in
`[1, 4096]` and their double quotient equals the supplied value exactly.
For example, `48000.0 / 44100` gives `160/147` and 44100 inputs give
48000 outputs. The rational clock uses integer arithmetic.

```
Phi[i] = i * p / q
M      = floor((L * p + q - 1) / q)
prefix = floor((outputs - 1) * q / p) + 1
i      = floor(o * q / p)
mu     = ((o * q) mod p) / p
```

Other ratios use the exact binary64 value. The host checks the sign of
`L * ratio - k` with `std::fma` to resolve rounding at integer boundaries.
The position is `o / ratio`. Use the floor for `i` and the fractional part
for `mu`, bounded below one.

For a recognized fraction with `p * taps <= 4,000,000`, **Table** mode uses
a normalized polyphase table with shape `(taps, p)` and contiguous taps.
The host supplies an integer multiplier and shift for exact division
by `p`. The kernel splits the local output index before multiplying by
`q` when the product can exceed 31 bits. No center or phase grid is
allocated or uploaded. CPU kernels accumulate four independent vectors
of taps and process any remaining full vectors before a scalar tail.

For a larger table or any other ratio, **Farrow** mode builds a grid of
centers and phases on the host. Recognized fractions still use the integer
formulas above. For other ratios, the host checks the estimated center
with the fused residual `o - i * ratio` and corrects the interval at
rounded boundaries. It divides the residual by the ratio and limits the
phase to the largest sample value below one. Exact hits have zero phase.
The two modes use the same length rules.

### Variable rate

Call `sinc_resample_output_length(ratios)` or
`sinc_resample_input_length(ratios, outputs)`. Both helpers validate the
entire buffer. The second rejects requests above its output capacity.
The host computes a nondecreasing clock with Neumaier compensated double
summation of `ratios[0..i)`. For each output it records the center and
`mu = (o - Phi[i]) / ratios[i]` in a grid with phases in the sample type.
Variable rates always use the Farrow filter. Rounded per-input rates can
produce a different length from a fixed rational clock.

## Interpolation and padding

Supply an odd or even tap count in `[2, 16384]`. Let
`left = floor((taps - 1) / 2)` and `right = floor(taps / 2)`. The
window spans `i - left` through `i + right`. At phase zero the kernel
copies `x[i]` bit for bit. Otherwise tap `t` uses the symmetric Kaiser
window with `beta = clamp(0.15 * taps - 0.5, 3, 14.5)` times
`sinc(t - left - mu)`, where `sinc(u) = sin(pi*u)/(pi*u)` and
`sinc(0) = 1`. Weights are normalized to unit sum before padding.

The Farrow filter divides the phase into 16 equal intervals. A degree-5
polynomial interpolates each windowed tap at six Chebyshev-Lobatto nodes.
The kernel accumulates six moments with the same input sample for each
tap. It then evaluates the numerator and denominator once per output
with Estrin's scheme.
The denominator table contains the tap sums of the coefficients.
CPU kernels keep the six SIMD reductions separate from the final
numerator so that single and packed calls use the same order of
polynomial operations.

```
s = min(floor(16 * mu), 15)
z = 2 * (16 * mu - s) - 1
moment[j] = sum_t coef(t, j, s) * sample[t]
y[o] = (sum_j moment[j] * z^j) / (sum_j den(j, s) * z^j)
```

The arrays have shapes `coef(taps, 6, 16)` and `den(6, 16)`, with the
first dimension contiguous. Padding applies separately to each sequence.

| Mode | Sample outside the sequence |
|---|---|
| `ZeroPad` (default) | Zero |
| `ClampPad` | Nearest endpoint |
| `ReflectPad` | Reflection about endpoints with period `max(2 * (L - 1), 1)` |
| `CircularPad` | Periodic repetition with period `L` |

## Packed sequences

Pass starts after the operator arguments. Omit padding for `ZeroPad`.

```cpp
auto [y, starts] = vdsp::sinc_resample_varlen(x, 1.5, 63, indices);
auto [z, offsets] = vdsp::sinc_resample_varlen(x, ratios, 64, vdsp::ClampPad, indices);
```

Supply a nonempty, strictly increasing vector of input starts. Begin at
zero and end below the packed input length. Omit the end sentinel. A
packed ratio buffer uses the same starts. Each clock restarts independently.
The operator checks the total of all individually rounded lengths before
allocating the output or grid. The result contains packed samples and
output starts for `unpack_varlen`. See the [batch example](../../example/sinc_resample/varlen.cpp).

## Backend, lifetime and errors

CPU is the default and supports float and double. GPU supports float only.
Supply a current copy of the signal on the selected backend. Keep a current
host copy of the ratio buffer even for GPU calls. The caller transfers
external data explicitly. No backend or precision fallback occurs.
Each call allocates its own output because the length can change. Both
inputs are read-only and may share storage. Calls can run concurrently.

Each sample type has separate eight-entry LRU caches for polyphase and
Farrow tables. Threads reuse host scratch for at most 4,194,304 outputs.
CPU calls borrow metadata and grids until completion. GPU calls upload
the coefficient tables, the grid for every Farrow call and sequence
metadata for packed calls. The grid stores an int32 center and a
sample-type phase per output. Both packed modes use one int32 sequence
ID per output. Kernels handle padding without copying the entire signal.
Device work completes before return.
The output stays on the selected backend until the caller transfers it.
Invalid inputs and unsupported combinations raise `std::invalid_argument`.
Compilation, execution and synchronization failures raise `std::runtime_error`.

## Accuracy and benchmarks

The [single-sequence tests](../../test/sinc_resample/single.cpp) compare
against direct double-precision Kaiser-sinc evaluation. They include
noisy tones at 0.031 and 0.077 cycles per input sample, audio rate pairs,
irrational rates, variable sweeps and steps from 0.45 to 2.15, and short
inputs with up to 16384 taps. Relative RMS error must be below 1e-5 for
CPU float, 1e-9 for CPU double and 1e-4 for GPU float on the tested cases.

Enable `VDSP_BUILD_BENCHMARKS` and build `sinc_resample_bench`. Run it
without arguments for CPU or with `--gpu` for configured GPU backends.
The best warm timing includes planning, allocation, execution, completion
and output release. It excludes input generation, packing and external
transfers. Packed timings include comparison with a loop of single calls.

If CMake finds `soxr.h` and `libsoxr`, the CPU benchmark compares 64 taps
against SoX HQ in both modes. Set `HL_NUM_THREADS=1` for one thread on
each side. The input is a half-amplitude sine with period 64. Fixed rate
uses `soxr_oneshot` at 48000 to 44100 Hz. The variable stream uses
`SOXR_HQ` with `SOXR_VR`. The output/input ratio alternates between 0.75
and 1.25 every 4096 inputs for 12 blocks. SoX receives the reciprocal at
each corresponding output boundary with zero slew. Timings include stream
creation and deletion.

For accuracy only, omit 480 outputs at each end of the fixed signal or
each variable block. `rawRMS` measures relative RMS error against the
analytic tone without phase alignment. It includes filter phase differences.
`gainErr` is the largest absolute deviation from unity RMS gain. These tone
measurements have a different reference from the kernel accuracy tests.
