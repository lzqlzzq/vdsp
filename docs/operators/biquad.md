# Blockwise RBJ biquad

Include [`<vdsp/biquad.hpp>`](../../include/vdsp/biquad.hpp). Use a named
function or select a `vdsp::biquad::Type` at runtime. AOT and JIT use the
same API. Each function preserves the sample type, length and sequence starts.

```cpp
#include <vdsp/biquad.hpp>

vdsp::Buffer<double> x(48000, 0.25), cutOff(48000, 1000.0);
auto y = vdsp::biquad::bandpass(x, cutOff, 48000.0, 0.707, 256);
vdsp::biquad::peaking_(y, cutOff, 48000.0, 0.707, 6.0, 256);
auto z = vdsp::biquad::filter(x, cutOff, 48000.0, 0.707, 256,
                              vdsp::biquad::Type::LowShelf, -3.0);
```

## Inputs and outputs

Supply a nonempty `vdsp::Buffer<T>` or `vdsp::PackedBuffer<T>` signal.
Supply one finite positive cutoff frequency in Hz per sample in a host
`Buffer<T>`. A packed signal also accepts a `PackedBuffer<T>` control with
matching `indices()`. See [buffer constraints](../buffer.md).

- Set the sample rate `sf` in Hz and the quality factor `Q` to finite positive
  values. Shelves also use `Q`.
- Set `chunkSize` in samples in `[1, INT32_MAX - 1]`. The padded sample count
  must fit in a signed 32-bit index.
- For `filter` and `filter_`, pass `chunkSize`, then `type`, then an optional
  `gainDb`. Omit the gain to use 0 dB.
- For `peaking`, `lowshelf` and `highshelf`, pass `gainDb` between `Q` and
  `chunkSize`. Use the same order for their in-place forms.
- Supply a finite gain in `[-200, 200]` dB. The other five types validate
  the gain and ignore it. The three gain filters have unity response at 0 dB.
- Omit the final backend to infer it from the signal. Pass a `vdsp::Backend`
  to select it explicitly.

Each call starts from zero state. Functions with a trailing `_` write the
original allocation and return the signal by reference. The cutoff can overlap
the signal. The final gather starts after the kernel reads both inputs.
An execution failure can leave the destination partially written.

## Coefficients and state

The global chunk index is `floor(n / chunkSize)`. Each sequence start resets
the state. A start inside a chunk splits it into independent subchunks. Compute
the geometric mean of cutoff values separately for each chunk or subchunk.
Floor each value at `1e-30` Hz before taking its logarithm. Clamp the mean
`fc` to `[sf * 1e-9, sf * 0.5 * (1 - 1e-6)]`.

Use the RBJ Audio EQ Cookbook equations with these terms.

```text
w0 = 2*pi*fc/sf
c = cos(w0)
alpha = sin(w0)/(2*Q)
A = 10^(gainDb/40)    (exactly 1 at 0 dB)
beta = 2*sqrt(A)*alpha
D = (1+alpha, -2*c, 1-alpha)
L = (A+1)-(A-1)*c
H = (A+1)+(A-1)*c
u = 2*((A-1)-(A+1)*c)
v = -2*((A-1)+(A+1)*c)
```

| Type | Function | Numerator `(b0, b1, b2)` | Denominator `(a0, a1, a2)` |
|---|---|---|---|
| `LowPass` | `lowpass` | `((1-c)/2, 1-c, (1-c)/2)` | `D` |
| `HighPass` | `highpass` | `((1+c)/2, -(1+c), (1+c)/2)` | `D` |
| `BandPass` | `bandpass` | `(alpha, 0, -alpha)` | `D` |
| `Notch` | `notch` | `(1, -2*c, 1)` | `D` |
| `AllPass` | `allpass` | `(1-alpha, -2*c, 1+alpha)` | `D` |
| `Peaking` | `peaking` | `(1+alpha*A, -2*c, 1-alpha*A)` | `(1+alpha/A, -2*c, 1-alpha/A)` |
| `LowShelf` | `lowshelf` | `A*(L+beta, u, L-beta)` | `(H+beta, v, H-beta)` |
| `HighShelf` | `highshelf` | `A*(H+beta, v, H-beta)` | `(L+beta, u, L-beta)` |

At a fixed cutoff, `BandPass` has a 0 dB peak and `Notch` has a null at
`fc`. `AllPass` has unit magnitude at every frequency. `Peaking` applies the
specified gain at `fc`. The shelves apply it at DC or Nyquist, respectively,
and reach half the specified dB gain at `fc`.

Divide all coefficients by `a0`. Use the normalized coefficients in the
transposed direct-form II recurrence.

```text
y       = b0*x + d1
d1_next = b1*x - a1*y + d2
d2_next = b2*x - a2*y
```

Each chunk yields an affine map from its entering state to its final state.
A double-precision scan computes the boundary states. Each chunk reruns in
parallel from its boundary state.

## Precision and device residency

CPU accepts `float` and `double` signals and runs double recursion. GPU accepts
`float` signals and runs float recursion. Both use double coefficient design
and boundary scans on the host. Keep the CPU signal current on the host.
Upload GPU signals to the selected device before the call. The GPU path
transfers internal coefficients, metadata and state as needed. The result
stays on the device until you download it.

The [serial reference tests](../../test/biquad/test.cpp) require relative RMS
error below `1e-12` for CPU `double`, `1e-6` for CPU `float` and `1e-4` for
GPU `float` on a 200–3000 Hz sweep at 48 kHz with `Q = 0.707`. The CPU
`double` stress tests use a limit of `1e-10` for high Q or extreme gain.
These limits apply to the test cases. Large gains and resonances can amplify
rounding errors.

Invalid inputs raise `std::invalid_argument`. Execution and synchronization
failures raise `std::runtime_error`. See [runtime.md](../runtime.md).

## Implementation

The [host](../../src/ops/biquad/biquad.cpp) builds a `ChunkPlan`. Without
splits, allocating calls flatten the two-dimensional `biquad_direct` output
and in-place calls use `biquad_gather`. Both use `biquad_varlen` for split
chunks. The [kernel](../../src/ops/biquad/kernel.cpp) defines the shared
Halide graph, schedules and Generator.

On CPU, allocating packed calls can process the batch in waves to limit
the cache footprint. This applies when a chunk splits or the batch has at
least 65,536 chunks. Each new wave starts at the first sequence start on a
chunk boundary at least 768,000 samples after the current wave starts.
This preserves both the global chunk grid and the state resets. The host
checks each wave in blocks of up to 65,536 cutoff values before it runs.
AOT uses the existing Halide thread pool. JIT checks the same blocks serially.
The operator creates no worker threads of its own. When all
chunks in a wave are full and unsplit and the cutoff is constant, the kernel
reuses the first chunk's ordered log sum for the entire wave. For split chunks,
the CPU kernel merges regular and split rows in chunk order before it
copies the samples to the output.

The [public benchmark](../../benchmark/biquad/bench.cpp) measures allocating
and in-place calls. The [stage benchmark](../../benchmark/biquad/stages.cpp)
uses `build_biquad_stage_graph` for single-sequence double-precision peaking
EQ at +6 dB. It measures the gather path and the allocating public API
separately. The `valid.` column times the shared cutoff check in isolation.
The public call includes the operator's own cutoff scan.
