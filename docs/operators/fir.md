# Blockwise time-varying FIR filters

Include [vdsp/fir.hpp](../../include/vdsp/fir.hpp). Use the functions in
`vdsp::fir`. The [header](../../include/vdsp/fir.hpp) declares all 24 overloads.

| Function | Cutoff arguments | Tap count |
|---|---|---|
| `lowpass` | `cutOff` | Odd or even |
| `highpass` | `cutOff` | Odd |
| `bandpass` | `lowCutOff, highCutOff` | Odd or even |
| `bandstop` | `lowCutOff, highCutOff` | Odd |

Pass `x`, the cutoff arguments, `sf`, `taps`, and `chunkSize` in that order.
For a single sequence, append optional `window`, `boundary`, and `backend`.
Defaults are `Window::Kaiser`, `Boundary::Causal`, and `Backend::Cpu`.
For packed data, append `_varlen` to the name. Pass either `indices` or
`window, boundary, indices` before the optional backend. Append a final
underscore to either name to write the original allocation and return
`Buffer<T>&`. Otherwise the result is a new `Buffer<T>` of the same length.

## Input contract

Use contiguous, zero-based one-dimensional Halide runtime buffers with
the same sample type and length N in [1, INT32_MAX]. The `Sample` concept
accepts float and double. Supply finite positive Hz values for all cutoffs
and the sample rate sf. Half the sample rate must remain positive.
For two cutoffs, require low < high at every sample before clamping.
Use 3 through 16384 taps and 1 through INT32_MAX samples per chunk.
Use strictly increasing [sequence starts](../utils.md) inside the buffer,
starting at zero. Do not append N.

Supply current host cutoff data for every backend. Supply current host
signal data on CPU. On GPU, supply a float signal on the selected device
with no pending host changes. The operator uploads its own row table and
metadata. It performs no implicit transfer of caller data. The result
remains on the selected backend. See [runtime](../runtime.md) for completion
and error handling. Invalid arguments, including invalid enums and unsupported
backends, raise `std::invalid_argument`. Execution failures raise
`std::runtime_error`. In-place calls consume the controls before copying the
staged result back. Host controls can overlap the signal. A failed final copy
can leave partial data. No signal history persists between calls. The eight-entry
window LRU cache, static 1024-entry rotation table, and JIT cache can persist.
CPU calls can reuse thread-local storage for pieces, frequency pairs, hash
slots, generation tags, coefficient tables and plans. Each vector can retain
up to 4,194,304 elements per thread and sample type. Larger requests use
call-local storage. Float and double calls share the integer plan buffer.
Coefficient synthesis also reuses thread-local window scratch space.

## Coefficient grid

Use global chunks with index floor(o / chunkSize). Truncate the last chunk
at N. Split each chunk at every internal sequence start.

For each piece and each cutoff, compute the geometric mean F in binary64.
Floor each sample at 1e-30 Hz before taking its natural logarithm. Full 64-sample tiles combine
mantissa products and exponent sums. Evaluate the reduced logarithm with
the biquad Estrin polynomial. For a uniform tile, add one logarithm 64 times
in sample order. Process partial tiles sample by sample. Exponentiate the
mean logarithm. Reuse the first piece’s normalized frequencies across all
sequences and the final short chunk only if each supplied cutoff buffer is
constant over the entire input. If either cutoff varies, compute both means
for each piece.

For one cutoff, set fc = clamp(F, sf × 1e-9, sf × 0.5 × (1 − 1e-6)).
For two cutoffs, use these bounds.

- fcLow = clamp(FLow, sf × 1e-9, sf × 0.5 × (1 − 2e-6)).
- fcHigh = clamp(FHigh, max(fcLow × (1 + 1e-6), sf × 2e-9), sf × 0.5 × (1 − 1e-6)).

Normalize each cutoff to w = 2 fc / sf. The implementation clamps in units
of sf to avoid underflow. The resulting band satisfies 0 < w1 < w2 < 1.
Share equal rows within each wave. Limit the coefficient table to 16 MiB
per wave. Wave boundaries preserve signal history and the global grid.

## Half-kernel design

Let K = taps, u = m − (K − 1)/2, a = 2πm/(K − 1), and r = 2u/(K − 1).
Store the first ceil(K/2) coefficients. Mirror them about the midpoint.
Use a mutex-protected eight-entry LRU cache of binary64 window vectors
keyed by K and window. K determines beta.

| Window | Weight |
|---|---|
| Kaiser | I₀(beta × sqrt(1 − r²)) / I₀(beta), beta = clamp(0.15 K − 0.5, 3, 14.5) |
| Hann | 0.5 − 0.5 cos(a) |
| Hamming | 0.54 − 0.46 cos(a) |
| Blackman | 0.42 − 0.5 cos(a) + 0.08 cos(2a) |

Use sinc(t) = sin(πt)/(πt) with sinc(0) = 1. For |phase| < 1e-5, evaluate
sinc(phase) with the quadratic series 1 − π² phase² / 6.
The lowpass impulse is
w1 sinc(w1 u). The bandpass impulse is 2δ sinc(δu) cos(πw0 u), with
δ = (w2 − w1)/2 and w0 = (w1 + w2)/2. Subtract the corresponding impulse
from the unit impulse at u = 0 for highpass and bandstop.

Use a 1024-midpoint sine and cosine table on the host. Interpolate the
residual with Taylor polynomials and scale each rotation by
1.5 − 0.5(c² + s²). Multiply the impulse by the window. Divide by its
zero-phase response at DC for lowpass and bandstop, Nyquist for highpass,
or w0 for bandpass. Count each pair twice and the odd center once.
Convert the normalized coefficients to the sample type.

## Convolution

For each sequence of length L, use local index n. Sum h[k] x[n + D − k]
for k from 0 to K − 1 with the row of the output piece. Interior outputs
combine symmetric samples with four accumulator chains. Edge outputs use
the following extension independently for each sequence.

| Boundary | D | Extension at index i |
|---|---|---|
| Causal | 0 | Zero |
| ZeroPad | floor((K − 1)/2) | Zero |
| ClampPad | floor((K − 1)/2) | Nearest endpoint |
| ReflectPad | floor((K − 1)/2) | Use min(q, P − q), P = max(2(L − 1), 1), q = abs(i) mod P |
| CircularPad | floor((K − 1)/2) | Use the nonnegative residue of i modulo L |

## Verification and measurement

Compare against [full direct convolution](../../test/fir/reference.hpp)
in long double. Require maximum absolute error below 1e-12 for CPU double
and 1e-5 for CPU or GPU float on the test signals. Run `fir_bench` in Release
with one and multiple Halide threads. Use one warm-up and nine timed calls.
Compare median microseconds for packed calls and an aligned loop over
sequences. Require loop time divided by packed time above 1. Report nominal
folded work as 3 operations per pair and 2 per odd center per output.
Use `fir_stages` to time the host-target filter separately from synthesis.
libsoxr has no equivalent time-varying FIR API.
