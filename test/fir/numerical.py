"""SciPy numerical reference fixtures for vdsp::fir."""

import numpy as np
from mpmath import mp
from scipy import integrate, signal, stats


def narrow_band(lo, hi):
    # Integrate the ideal passband. Subtracting lowpasses in firwin loses
    # precision near Nyquist. Frequencies here are fractions of Nyquist.
    offsets = np.arange(-15, 16)
    taps, _ = integrate.quad_vec(lambda f: np.cos(np.pi * f * offsets), lo, hi)
    taps *= signal.windows.hann(31)
    _, gain = signal.freqz(taps, worN=[np.pi * (lo + hi) / 2])
    taps /= abs(gain[0])
    # Check the integral against the analytic difference at higher precision.
    with mp.workdps(80):
        a, b = mp.mpf(str(lo)), mp.mpf(str(hi))
        impulse = []
        for k in range(-15, 16):
            value = (mp.sinpi(b * k) - mp.sinpi(a * k)) / (mp.pi * k) if k else b - a
            impulse.append(value * mp.cospi(mp.mpf(k) / 30) ** 2)
        scale = mp.fsum(v * mp.cospi(k * (a + b) / 2) for k, v in enumerate(impulse, -15))
        np.testing.assert_allclose(taps, [float(v / scale) for v in impulse], atol=1e-14, rtol=0)
    if (lo, hi) == (0.2, 0.4):
        ordinary = signal.firwin(31, [lo, hi], pass_zero=False, window="hann", fs=2)
        np.testing.assert_allclose(taps, ordinary, atol=1e-14, rtol=0)
        return ordinary
    return taps


def fir(shared, response, taps, window, padding, cutoff=None, upper=None):
    cutoff = shared.low if cutoff is None else cutoff
    upper = shared.high if upper is None else upper
    delay = 0 if padding == "causal" else (taps - 1) // 2
    y = np.empty_like(shared.x)
    for seq in np.split(shared.i, shared.starts[1:]):
        padded = np.pad(
            shared.x[seq],
            (taps - 1 - delay, delay),
            mode="constant" if padding == "causal" else padding,
        )
        for part in shared.segments(seq[0], seq[-1] + 1):
            freq = stats.gmean(np.maximum(cutoff[part], 1e-30)) / shared.sf
            if response.startswith("band"):
                lo = np.clip(freq, 1e-9, 0.499999)
                hi = np.clip(
                    stats.gmean(np.maximum(upper[part], 1e-30)) / shared.sf,
                    max(lo * 1.000001, 2e-9),
                    0.4999995,
                )
                edges = 2 * np.array([lo, hi])
            else:
                edges = 2 * np.clip(freq, 1e-9, 0.4999995)
            weights = signal.firwin(taps, edges, window=window, pass_zero=response, fs=2)
            y[part] = np.convolve(padded, weights, mode="valid")[part - seq[0]]
    return y


def wave_samples(shared, rows, packed):
    # Check the first and last rows after a table rollover. Each row spans two samples.
    n = 2 * (rows + 6)
    values = ((np.arange(n) * 37) % 67 - 33) / 64
    begin = rows if packed else 0
    padded = np.pad(values[begin:], (8192, 8191))
    result = []
    for pos in [2 * rows - 1, 2 * rows, n - 1]:
        start = pos - pos % 2
        cutoff = stats.gmean([500 + (j * 251) % 16001 for j in (start, start + 1)])
        taps = signal.firwin(16384, cutoff, window=("kaiser", 14.5), fs=shared.sf)
        offset = pos - begin
        result.append(np.sum(padded[offset : offset + len(taps)] * taps[::-1]))
    return result


def long_filter(shared, taps, mode):
    # Sample both sides of the interior loop and both ends of the signal.
    n = taps + 33
    values = ((np.arange(n) * 37) % 67 - 33) / 64
    delay = 0 if mode == "causal" else (taps - 1) // 2
    first = taps - 1 - delay
    padded = np.pad(values, (first, delay), mode="constant" if mode == "causal" else mode)
    weights = signal.firwin(taps, 3000, window="hamming", fs=shared.sf)
    y = signal.fftconvolve(padded, weights, mode="valid")
    return y[[0, first - 1, first, first + 17, first + 33, n - 1]]


def fixtures(shared):
    for name, lo, hi in [
        ("floor", 2e-9, 4e-9),
        ("ordinary", 0.2, 0.4),
        ("ceiling", 0.999998, 0.999999),
        ("close", 0.2, 0.2000002),
    ]:
        taps = narrow_band(lo, hi)
        dc = np.convolve(np.pad(np.full(11, 2.0), 15, mode="reflect"), taps, "valid")
        response = np.convolve(np.pad(np.eye(11)[3], 15, mode="reflect"), taps, "valid")
        yield "band_" + name, np.r_[dc[0], response]
    yield "fir_low", fir(shared, "lowpass", 64, ("kaiser", 9.1), "wrap")
    yield "fir_high", fir(shared, "highpass", 15, "hamming", "causal")
    yield "fir_pass", fir(shared, "bandpass", 4, "blackman", "constant")
    yield "fir_stop", fir(shared, "bandstop", 31, "hann", "edge")
    yield "fir_low_max", fir(shared, "lowpass", 15, "hann", "reflect", shared.huge)
    yield "fir_high_min", fir(shared, "highpass", 15, "hann", "reflect", shared.tiny)
    yield "fir_stop_max", fir(shared, "bandstop", 15, "hann", "reflect", shared.huge, shared.huge * 2)
    for rows in (256, 512, 2048):
        yield f"wave_{rows}", wave_samples(shared, rows, rows != 256)
    yield "wave_256_packed", wave_samples(shared, 256, True)
    yield "long_odd", long_filter(shared, 16383, "reflect")
    yield "long_even", long_filter(shared, 16384, "wrap")
    yield "long_causal", long_filter(shared, 16383, "causal")
    yield "long_zero", long_filter(shared, 16384, "constant")
