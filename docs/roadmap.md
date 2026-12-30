# Operator Roadmap

This document tracks planned DSP operators, host-side filter design helpers, and
buffer or runtime prerequisites for `vdsp`. It is a planning note rather than a
public API specification. Define exact function signatures, boundary rules,
accuracy limits, and backend support in `docs/operators/<operator>.md` and
obtain Gate 0 approval before modifying public headers under
[include/vdsp/](../include/vdsp/).

## Scope and Non-Goals

- Align operator coverage, mathematical conventions, and edge-case semantics
  with `scipy.signal`, MATLAB Signal Processing Toolbox, and GNU Octave
  `signal`.
- Verify numerical accuracy against independent `scipy` or `numpy` references
  in at least `float64` precision (see
  [Numerical References](../CONTRIBUTING.md#numerical-references)).
- Exclude real-time DAW, synthesizer, and musical audio-effect processors such
  as topology-preserving synth state-variable filters, modulated chorus or
  flanger delay lines, algorithmic reverbs, compressors/limiters/gates, and
  waveshaping distortion effects.

## Implemented Baseline

- [fir](operators/fir.md) (`vdsp::fir`) — blockwise time-varying linear-phase
  windowed-sinc `lowpass`, `highpass`, `bandpass`, and `bandstop` filters.
- [biquad](operators/biquad.md) (`vdsp::biquad`) — blockwise time-varying RBJ
  biquad filters (`lowpass`, `highpass`, `bandpass`, `notch`, `allpass`,
  `peaking`, `lowshelf`, and `highshelf`).
- [iir](operators/iir.md) (`vdsp::iir`) — time-invariant cascaded SOS filtering
  (`sosfilt`), zero-phase forward-backward SOS filtering (`filtfilt`),
  `preemphasis`, `deemphasis`, and `dc_blocker`.
- [interp](operators/interp.md) (`vdsp::interp`) — fixed- and variable-rate
  `linear`, `cubic`, and `sinc` resampling, plus integer-factor `decimate` and
  `upsample`.

## Phase 1 — Core 1D Filtering, Resampling, Filter Design, and Windows

These additions operate on existing 1D [Buffer and PackedBuffer](buffer.md)
containers without introducing new device buffer dimensions or complex types.

### Arbitrary-Tap FIR Extensions (`fir`)

- **Time-invariant arbitrary-tap FIR (`filter` / `filter_`):** Filter signals
  with caller-supplied tap arrays using existing causal and padded boundary
  modes.
- **Zero-phase FIR (`filtfilt` / `filtfilt_`):** Apply forward-backward
  zero-phase FIR filtering matching `scipy.signal.filtfilt`.

### Polyphase Rational Resampling Extensions (`interp`)

- **Polyphase upsample-FIR-downsample (`upfirdn`):** Execute integer upsampling,
  arbitrary-tap FIR filtering, and integer downsampling in one polyphase pass.
- **Rational polyphase resampling (`resample_poly`):** Resample by rational
  factor `up / down` with automatic anti-aliasing prototype design, optional
  caller-supplied window or tap overrides, and group-delay compensation.
- **Extended `decimate` modes:** Add IIR and zero-phase anti-aliasing options
  alongside the existing symmetric FIR path.

### Classical Filter Design (`design`)

Host-side `double`-precision synthesis functions produce normalized SOS arrays
for `vdsp::iir` or tap vectors for `vdsp::fir` and `upfirdn`.

- **IIR to SOS synthesis:** Design `butter`, `cheby1`, `cheby2`, `ellip`, and
  `bessel` filters via analog prototypes and bilinear band transformations,
  together with minimum-order estimators (`buttord`, `cheb1ord`, `cheb2ord`,
  `ellipord`) and second-order `iirnotch`, `iirpeak`, and `iircomb` sections.
- **FIR tap synthesis:** Design window-method filters (`firwin`, `firwin2`),
  Kaiser order and beta estimates (`kaiserord`, `kaiser_beta`), least-squares
  filters (`firls`), Parks-McClellan equiripple filters (`remez` / `firpm`),
  and minimum-phase conversions (`minimum_phase`).

### Window Functions (`window`)

- **Window generation and application:** Generate and apply `hann`, `hamming`,
  `blackman`, `blackmanharris`, `nuttall`, `flattop`, `bartlett`, `kaiser`,
  `tukey`, `gaussian`, `boxcar`, `chebwin`, and `taylor` windows across
  `Buffer<T>` and `PackedBuffer<T>`.
- **Sampling modes:** Support both `Symmetric` (filter design) and `Periodic` /
  DFT-even (spectral analysis) conventions.

### 1D Linear Convolution and Correlation (`conv`)

- **Linear convolution and correlation:** Provide `convolve` and `correlate`
  with `Full`, `Same`, and `Valid` output length modes.
- **Normalized correlation:** Provide autocorrelation and cross-correlation
  (`xcorr`, `xcov`) with `None`, `Biased`, `Unbiased`, and `Coeff` scaling plus
  lag index helpers (`correlation_lags`).
- **Unified execution path:** Ship direct tiled Halide kernels first under a
  single mathematical contract, and add an overlap-add FFT execution path
  (`Auto`, `Direct`, `Fft`) for long kernels once `fft` is available.

## Phase 2 — 1D Conditioning, Nonlinear Filtering, Statistics, and Waveforms

These operators process 1D signals and emit same-length signals, per-sequence
scalar reductions, or integer index buffers.

### Detrending, Smoothing, and Nonlinear Filters (`detrend`, `medfilt`, `savgol`)

- **`detrend`:** Remove constant (mean) or piecewise linear least-squares
  trends per sequence.
- **`medfilt`:** Apply 1D sliding-window median filtering to suppress impulse
  noise.
- **`savgol_filter`:** Apply Savitzky-Golay polynomial smoothing and `k`-th
  order numerical differentiation with polynomial boundary projection.
- **Local window filters:** Add sliding-window `movmean`, `movrms`, and local
  adaptive `wiener` smoothing.

### Signal Statistics, Reductions, and Phase Utilities (`stats`, `phase`)

- **Per-sequence and framed reductions:** Compute energy, `rms`, `mean`, `var`,
  `std`, `peak`, `peak2peak`, `peak2rms` (crest factor), and zero-crossing rate
  (`zcr`).
- **`unwrap`:** Unwrap 1D phase sequences across configurable discontinuity
  thresholds.

### Peak Detection and Standard Waveforms (`peaks`, `waveform`)

- **Peak analysis:** Detect local maxima with `find_peaks` and compute
  `peak_prominences` and `peak_widths` using height, threshold, minimum
  distance, prominence, and relative-height width criteria.
- **Waveform synthesis:** Generate `chirp` (linear, quadratic, logarithmic,
  hyperbolic), `sweep_poly`, `gausspulse`, `sinc`, `square`, `sawtooth`, and
  `unit_impulse` test signals.

## Phase 3 — Spectral Transforms, Time-Frequency Analysis, and Acoustic Features

These operator families require complex sample storage, multi-dimensional or
framed buffer views, and portable FFT pipelines.

### Buffer and Runtime Prerequisites

- **Complex sample layout:** Define complex storage conventions without
  exposing Halide headers in `<vdsp/vdsp.hpp>`.
- **Multi-dimensional views and multi-output dispatch:** Support 2D `(frames,
  bins)` and batched frame layouts, and extend `CallContext` in
  [src/core/runtime/](../src/core/runtime/) for operators with multiple device
  outputs.
- **Portable pure-Halide FFT:** Build Stockham radix-2 and mixed-radix staged
  Halide FFT pipelines across CPU and CUDA, Metal, and OpenCL without external
  vendor FFT library dependencies.

### Discrete Transforms and Analytic Signal (`fft`, `dct`, `hilbert`)

- **Fourier transforms:** Provide 1D `fft`, `ifft`, `rfft`, and `irfft`, plus
  `fftshift`, `ifftshift`, `fftfreq`, and `rfftfreq` helpers.
- **Cosine transforms:** Provide 1D `dct` and `idct` (Types I–IV with
  orthogonal normalization).
- **Analytic signal (`hilbert`):** Compute the analytic signal, instantaneous
  amplitude envelope, instantaneous phase, and instantaneous frequency (both
  full-sequence FFT and causal FIR Hilbert modes).
- **Long-kernel FFT convolution:** Connect overlap-add FFT convolution
  (`oaconvolve`) to `conv` and `fir`.

### Time-Frequency Analysis (`stft`)

- **`stft` and `istft`:** Compute short-time Fourier transforms and exact
  inverses with configurable window, hop size, FFT length, boundary padding,
  and COLA/NOLA reconstruction checks.
- **`spectrogram`:** Compute complex, magnitude, power, and PSD spectrograms.

### Spectral Estimation and Harmonic Measurements (`spectral`)

- **Non-parametric spectral estimators:** Provide `periodogram`, Welch's
  overlapped segment averaging (`welch`), cross-power spectral density (`csd`),
  and magnitude-squared `coherence`.
- **Frequency-domain measurements:** Compute `bandpower`, occupied bandwidth
  (`obw`), `snr`, `thd`, `sinad`, and `sfdr`.

### Acoustic, Speech, and Cepstral Features (`filterbank`, `cepstrum`)

- **Filterbanks and MFCCs:** Provide `mel_filterbank` (Slaney and HTK
  normalizations), log-Mel spectrograms, and `mfcc` (log-Mel projection
  followed by Type-II `dct` and liftering).
- **Cepstral analysis:** Provide real cepstrum (`rceps`), complex cepstrum
  (`cceps`, `icceps`), and cepstral minimum-phase reconstruction.
