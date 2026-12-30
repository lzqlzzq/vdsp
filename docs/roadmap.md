# Operator Roadmap

This document tracks candidate DSP operators and extensions for `vdsp`. It is a
planning note rather than a public API specification. Define exact signatures,
boundary semantics, precision limits, and backend support in
`docs/operators/<operator>.md` and obtain Gate 0 approval before modifying
public headers under [include/vdsp/](../include/vdsp/).

## Near-Term Extensions (Shared Kernel and Parallelization Patterns)

These additions reuse the existing Halide algorithm structures, schedules, and
parallelization patterns already implemented in `src/ops/`.

### Biquad and IIR Family (`biquad` / `iir`)

Reuses the blockwise recurrence and parallel state-scan architecture of
[biquad](../src/ops/biquad/kernel.cpp).

- **RBJ `vdsp::biquad` extensions:** Add `bandpass`, `notch`, `allpass`,
  `peaking`, `lowshelf`, and `highshelf` filter types.
- **General IIR and SOS (`iir`):** Add cascaded second-order sections
  (`sosfilt`), zero-phase forward-backward filtering (`filtfilt`), first-order
  `preemphasis` / `deemphasis`, and a DC blocker.

### Interpolation and Resampling Family (`interp`)

Reuses the fractional-index gather and resizing layout architecture of
[interp](../src/ops/interp/kernel.cpp).

- **Additional interpolation kernels:** Add linear and cubic (Hermite /
  Catmull-Rom) interpolation modes.
- **Integer-factor rate conversion:** Add `decimate` and `upsample` with
  anti-aliasing and anti-imaging filtering.

## Backlog (Future Operators)

### General Convolution (Deferred)

- **`conv` (`convolve` / `correlate`):** Deferred. `Full` / `Same` / `Valid`
  output modes and arbitrary caller-supplied FIR kernels are not currently
  planned; revisit together with long-kernel FFT convolution once `fft`
  infrastructure exists.

### Time-Varying Filters, Delay, and Modulation

- **`svf`:** Topology-preserving transform (Cytomic/TPT) state-variable filter
  for fast per-sample cutoff and resonance modulation.
- **`delay`:** Fixed and time-varying fractional delay lines (linear, Lagrange,
  Thiran allpass, and windowed-sinc interpolation).
- **`comb` / `reverb`:** Feedback comb and allpass delay primitives.

### Envelope, Dynamics, and Pointwise Gain

- **`envelope`:** Peak, RMS, and attack-release envelope followers.
- **`dynamics`:** Compressor, limiter, noise gate, and expander.
- **`gain` / `fade`:** Time-varying gain, dB-to-linear conversion,
  fades/crossfades, and hard or soft clipping (`clip`, `softclip`, `tanh`).

### Windowing, Statistics, and Analysis

- **`window`:** Standalone window generation and application (Hann, Hamming,
  Blackman, Kaiser, Tukey).
- **`stats` / `reduce`:** Per-sequence and framed reductions (energy, RMS, peak,
  mean, variance, zero-crossing rate).
- **`pitch` / `autocorr`:** Framed autocorrelation and difference functions
  (YIN, AMDF, and MPM primitives).

### Spectral and Time-Frequency (Requires New Buffer Layouts)

- **`fft`:** 1D RFFT, IRFFT, and CFFT (requires complex buffer layout
  conventions).
- **`stft`:** STFT, ISTFT, magnitude/power spectra, and Mel filterbanks
  (depends on `fft` and 2D/framed buffer conventions).
- **`hilbert`:** Analytic signal, instantaneous envelope, and instantaneous
  frequency (FIR-based directly, or FFT-based once `fft` exists).
