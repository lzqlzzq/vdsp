# Time-invariant IIR filters

Include [`<vdsp/iir.hpp>`](../../include/vdsp/iir.hpp) or
[`<vdsp/vdsp.hpp>`](../../include/vdsp/vdsp.hpp). All functions preserve the
sample type, length and packed sequence starts. Use a nonempty
[`Buffer<T>` or `PackedBuffer<T>`](../buffer.md). The CPU accepts `float` and
`double`. CUDA, Metal and OpenCL accept `float` when built.

```cpp
#include <vdsp/vdsp.hpp>

vdsp::Buffer<double> x(1024, 1.0);
constexpr double lowpass[]{0.25, 0, 0, 1, -0.75, 0};
auto causal = vdsp::iir::sosfilt(x, lowpass);
auto zeroPhase = vdsp::iir::filtfilt(x, lowpass);
vdsp::iir::dc_blocker_(x);
```

## State and coefficients

Start each causal call from zero state. Reset the state at every sequence
start. Each sample belongs to exactly one sequence. No state persists
between calls.

| Function | Recurrence | Parameter |
| --- | --- | --- |
| `preemphasis` | `y[n] = x[n] - coef*x[n-1]` | Finite `coef`, default 0.97 |
| `deemphasis` | `y[n] = x[n] + coef*y[n-1]` | Finite `abs(coef) <= 1`, default 0.97 |
| `dc_blocker` | `y[n] = x[n] - x[n-1] + r*y[n-1]` | `0 <= r < 1`, default 0.995 |

Use zero for `x[-1]` and `y[-1]`. Deemphasis inverts preemphasis for the same
coefficient in exact arithmetic. Rounding can accumulate near a unit pole.

For `sosfilt` and `filtfilt`, supply a host span with at least one complete
row of six finite doubles per section. Use row-major order
`[b0, b1, b2, a0, a1, a2]`. Each row must have nonzero `a0`. Divide all
coefficients by `a0` in double precision. The normalized coefficients and
the chunk transition matrix must be finite. For causal filtering, require
`abs(a2) <= 1` and `abs(a1) <= 1 + a2`. Marginal poles are valid.
Each section sends its output to the next section in row order.

```text
y  = b0*x + d1
d1 = b1*x - a1*y + d2
d2 = b2*x - a2*y
```

## Forward and backward filtering

`filtfilt` uses the SciPy `sosfiltfilt` steady-state convention. Require
`abs(a2) < 1`, `abs(a1) < 1 + a2` and `1 + a1 + a2 != 0` for each row.
The cascade DC gain `G = product((b0+b1+b2)/(1+a1+a2))` must be finite.

Set `padlen` to the number of samples to add at each end of each sequence.
For K rows the default is `3 * (2*K + 1 - min(count(b2 == 0), count(a2 == 0)))`.
For a sequence of length L, let `i` range from 1 to `padlen`.

| Padding | Left at `-i` | Right at `L-1+i` | Requirement |
| --- | --- | --- | --- |
| `Odd` (default) | `2*x[0]-x[i]` | `2*x[L-1]-x[L-1-i]` | `L > padlen` |
| `Even` | `x[i]` | `x[L-1-i]` | `L > padlen` |
| `Constant` | `x[0]` | `x[L-1]` | Any nonempty sequence |
| `None` | No extension | No extension | Omit `padlen` or set it to zero |

For each padded sequence u, compute `sosfilt(u - u[0]) + G*u[0]`.
Reverse the result. Apply the same rule with the new first sample.
Reverse again and remove both extensions. This initialization also applies
when `padlen` is zero. The implementation cancels the constant forward
offset before the backward pass and restores both offsets at the final crop.

## Execution and errors

Follow the [runtime residency rules](../runtime.md). Omit the final backend
to infer it from the signal. Upload the signal before a GPU call. GPU results
remain device-dirty until an explicit download. Calls complete before return.
Functions with a trailing underscore write the original allocation and return
it by reference. In-place preemphasis and forward-backward filtering use a
temporary output and copy back. A failure can leave partial writes.

The [host implementation](../../src/ops/iir/iir.cpp) computes one matrix
power per section. The [Halide graph](../../src/ops/iir/kernel.cpp) computes
zero-state terminal values in parallel. CPU SOS scans use chunks of 120
samples. CPU first-order scans and all GPU scans use 256 samples per chunk.
The final chunk can be shorter. A host double scan supplies the entering
states for a parallel rerun.
A sequence start inside a chunk cancels its dependence on the entering
state for subsequent chunks. Preemphasis uses a two-tap FIR without a scan.

CPU recursion and intermediate samples use double precision. For allocating
double calls to `sosfilt`, `deemphasis` and `dc_blocker`, the final scan writes
directly to the output rows. The runtime exposes the valid samples as a
one-dimensional buffer without copying them. In-place double calls copy the
result back after the scan consumes the input. CPU float SOS cascades convert
the final result to float only after the last section.

GPU recursion uses float. The host balances the numerator norms in double
precision before conversion to GPU float. GPU execution transfers
coefficients, sequence metadata and chunk boundary states. Padded samples
and sequence endpoint values remain on the device.

Invalid parameters, unsupported backends or types, and invalid residency
raise `std::invalid_argument`. Both the padded sample count
`N + 2*padlen*sequence_count` and the chunk grid must fit in `INT32_MAX`.
Execution and synchronization errors raise `std::runtime_error`.

## Accuracy and measurement

The [tests](../../test/iir/test.cpp) compare outputs with an independent
[serial double reference](../../test/iir/reference.hpp). The metric is
`sqrt(sum((output-reference)^2) / max(sum(reference^2), 1e-300))`.
The limits are strict for the tested signals and coefficient ranges.

| Filter | CPU double | CPU float | GPU float |
| --- | --- | --- | --- |
| Well-conditioned SOS | 1e-12 | 1e-6 | 1e-4 |
| Extreme poles | 1e-10 | 1e-6 | Outside the tested range |
| Forward and backward | 1e-11 | 1e-6 | 1e-4 |
| First-order filters | 1e-13 | 1e-6 | 1e-4 |

Run [`iir_bench`](../../benchmark/iir/bench.cpp) with optional sample count
and repetition count. The default is 262144 samples and 11 timed calls after
one warm-up. The benchmark reports median elapsed time for allocating CPU
calls and compares packed SOS filtering with a loop over the same sequences.
See the [CPU, packed and GPU examples](../../example/iir/).
