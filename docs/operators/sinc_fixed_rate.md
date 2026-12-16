# Fixed rational-rate sinc resampling

Include `<vdsp/sinc_fixed_rate.hpp>`. The operator interpolates samples at a
constant rational input step. Apply a suitable low-pass filter before
downsampling when the input contains frequencies above the output Nyquist limit.

## Single block

Pass a nonempty, contiguous, zero-based 1D signal. The step `num/den` is
measured in input samples per output sample. Both integers must be positive.
The operator reduces the fraction. For example, 48000/44100 uses 160/147.
The first output is at integer position `start`, with phase zero. Supply
between 1 and INT32_MAX outputs.

For output index o, the kernel uses integer division and remainder.

```
idx   = start + floor(o*num/den)
phase = (o*num) % den
y[o]  = sum_t table[phase][t] * x[idx - halfWidth + t]
```

The table evaluates each rational phase directly. Its normalized rows contain
a Kaiser-windowed sinc with `taps = 2*halfWidth + 1` and
`beta = clamp(0.15*taps - 0.5, 3, 14.5)`. Phase zero is an exact delta.
The host caches up to two tables per sample type.

Supply padding so every window fits the input. The first window begins at
`start - halfWidth` and the last ends at `idx_last + halfWidth`, inclusive.
The half width must be positive. The reduced denominator must be at most
4096, and the table must have at most 4,000,000 entries. The reduced numerator,
`(den-1)*num` and the largest input index must fit signed 32-bit arithmetic.

## Variable-length blocks

Use `sinc_resample_fixed_rate_varlen` to batch blocks at the same rate.
Pass zero-based contiguous 1D int32 arrays of starts and output counts with
current host copies and equal, positive extent. Each block starts at an integer
input position with phase zero. Nonempty blocks follow the single-block
window rule. Empty blocks contribute zero samples. The returned buffer
concatenates blocks in order, and its extent must fit int32.
The GPU batch shares one phase table and dispatches one kernel.

## Backend and accuracy

CPU supports float and double. GPU supports float. Supply a current copy of
the input on the selected backend. The allocating functions return a buffer
on that backend. The caller explicitly downloads GPU results. Independent
calls are stateless and may run concurrently.

The single-block tests evaluate a separate direct double formula. Relative
RMS limits for the tested signals are 1e-5 for CPU float, 1e-6 for CPU double
and 1e-4 for GPU float. Tests also cover phase-zero identity, DC gain, windows
and device residency. Invalid arguments and unsupported combinations raise
`std::invalid_argument`. Execution and synchronization failures raise
`std::runtime_error`.
