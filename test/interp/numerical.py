"""NumPy and SciPy numerical reference fixtures for vdsp::interp."""

import numpy as np
from scipy import interpolate, signal, special


def sample_clock(n, rate_or_rates):
    if np.ndim(rate_or_rates) == 0:
        out_len = int(np.ceil(n * float(rate_or_rates)))
        return np.arange(out_len, dtype=float) / float(rate_or_rates)
    clock = np.r_[0.0, np.cumsum(rate_or_rates)]
    out_len = int(np.ceil(clock[-1]))
    return np.interp(np.arange(out_len, dtype=float), clock, np.arange(len(clock), dtype=float))


def sinc_interp(samples, rates, taps):
    # An arbitrary clock and sequence-local padding need direct sinc evaluation.
    clock = np.r_[0.0, np.cumsum(rates)]
    time = np.interp(np.arange(clock[-1]), clock, np.arange(len(clock)))
    center = np.floor(time).astype(int)
    left = (taps - 1) // 2
    window = signal.windows.kaiser(taps, np.clip(0.15 * taps - 0.5, 3, 14.5))
    weights = window * np.sinc(np.arange(taps) - left - (time - center)[:, None])
    padded = np.pad(samples, (left, taps - 1 - left), mode="reflect")
    windows = np.lib.stride_tricks.sliding_window_view(padded, taps)[center]
    return (windows * weights).sum(axis=1) / weights.sum(axis=1)


def linear_interp(samples, rate_or_rates, pad_mode):
    time = sample_clock(len(samples), rate_or_rates)
    if pad_mode == "edge":
        return np.interp(time, np.arange(len(samples), dtype=float), samples)
    padded = np.pad(samples, (1, 2), mode=pad_mode)
    return np.interp(time + 1.0, np.arange(len(padded), dtype=float), padded)


def cubic_interp(samples, rate_or_rates, pad_mode):
    # Catmull-Rom (Keys -0.5) is the cubic Hermite spline with centered finite-difference slopes.
    time = sample_clock(len(samples), rate_or_rates)
    padded = np.pad(samples, (2, 3), mode=pad_mode)
    slopes = np.zeros_like(padded)
    slopes[1:-1] = 0.5 * (padded[2:] - padded[:-2])
    spline = interpolate.CubicHermiteSpline(np.arange(len(padded), dtype=float), padded, slopes)
    return spline(time + 2.0)


def decimate_fir(samples, factor, taps, pad_mode):
    # Independent two-sided continuous Kaiser-sinc anti-aliasing FIR evaluated via np.convolve.
    beta = float(np.clip(0.15 * taps - 0.5, 3.0, 14.5))
    half = (taps + 1) // 2
    radius = (taps * factor) // 2 - (1 if taps % 2 == 0 else 0)
    n = np.arange(-radius, radius + 1, dtype=float)
    v = n / (factor * half)
    weights = special.i0(beta * np.sqrt(np.maximum(0.0, 1.0 - v * v))) / special.i0(beta)
    weights *= np.sinc(n / factor)
    weights /= weights.sum()
    padded = np.pad(samples, (radius, radius), mode=pad_mode)
    return np.convolve(padded, weights, mode="valid")[::factor]


def upsample_fir(samples, factor, taps, pad_mode):
    # Independent continuous-phase Kaiser-sinc polyphase FIR (exact copy at phase 0).
    beta = float(np.clip(0.15 * taps - 0.5, 3.0, 14.5))
    half = (taps + 1) // 2
    left = (taps - 1) // 2
    right = taps - 1 - left
    padded = np.pad(samples, (left, right), mode=pad_mode)
    windows = np.lib.stride_tricks.sliding_window_view(padded, taps)
    out = np.empty((len(samples), factor), dtype=float)
    out[:, 0] = samples
    i0_beta = special.i0(beta)
    for phase in range(1, factor):
        u = np.arange(taps, dtype=float) - left - phase / factor
        v = u / half
        weights = special.i0(beta * np.sqrt(np.maximum(0.0, 1.0 - v * v))) / i0_beta
        weights *= np.sinc(u)
        weights /= weights.sum()
        out[:, phase] = windows @ weights
    return out.ravel()


def fixtures(shared):
    seqs = np.split(shared.i, shared.starts[1:])

    # Existing sinc references.
    yield "sinc_table", sinc_interp(shared.x, np.full(len(shared.x), 1.25), 31)
    yield "sinc_farrow", sinc_interp(shared.x, np.full(len(shared.x), np.sqrt(2)), 32)
    yield "sinc_variable", sinc_interp(shared.x, shared.ratios, 16)
    yield (
        "sinc_packed",
        np.concatenate([sinc_interp(shared.x[s], shared.ratios[s], 16) for s in seqs]),
    )

    # Linear interpolation via np.interp.
    yield "linear_fixed", linear_interp(shared.x, 1.25, "reflect")
    yield "linear_irrational", linear_interp(shared.x, np.sqrt(2), "edge")
    yield "linear_variable", linear_interp(shared.x, shared.ratios, "constant")
    yield (
        "linear_packed_fixed",
        np.concatenate([linear_interp(shared.x[s], 1.25, "wrap") for s in seqs]),
    )
    yield (
        "linear_packed_var",
        np.concatenate([linear_interp(shared.x[s], shared.ratios[s], "reflect") for s in seqs]),
    )

    # Cubic Catmull-Rom interpolation via scipy.interpolate.CubicHermiteSpline.
    yield "cubic_fixed", cubic_interp(shared.x, 1.25, "reflect")
    yield "cubic_irrational", cubic_interp(shared.x, np.sqrt(2), "edge")
    yield "cubic_variable", cubic_interp(shared.x, shared.ratios, "constant")
    yield (
        "cubic_packed_fixed",
        np.concatenate([cubic_interp(shared.x[s], 1.25, "wrap") for s in seqs]),
    )
    yield (
        "cubic_packed_var",
        np.concatenate([cubic_interp(shared.x[s], shared.ratios[s], "reflect") for s in seqs]),
    )

    # Integer decimation and upsampling.
    yield "decimate_even", decimate_fir(shared.x, 3, 16, "reflect")
    yield "decimate_odd", decimate_fir(shared.x, 3, 17, "constant")
    yield (
        "decimate_packed",
        np.concatenate([decimate_fir(shared.x[s], 3, 16, "wrap") for s in seqs]),
    )
    yield "upsample_even", upsample_fir(shared.x, 3, 16, "reflect")
    yield "upsample_odd", upsample_fir(shared.x, 3, 17, "edge")
    yield (
        "upsample_packed",
        np.concatenate([upsample_fir(shared.x[s], 3, 16, "constant") for s in seqs]),
    )
