# /// script
# requires-python = ">=3.11,<3.15"
# dependencies = ["numpy==2.3.5", "scipy==1.16.3", "mpmath==1.3.0"]
# ///
"""Run uv run test/numerical.py to regenerate numerical.hpp. Add --check to verify it."""

import argparse
from pathlib import Path

import numpy as np
from mpmath import mp
from scipy import integrate, signal, stats

# Dyadic samples, ratios and integer cutoffs are exact in both sample types.
i = np.arange(17)
x = ((37 * i) % 67 - 33) / 64
low = 500 + (251 * i) % 2100
high = 7000 + (379 * i) % 4700
ratios = np.array([1.0] + [0.75, 1.25] * 8)
starts = [0, 1, 9]
chunk = 4
sf = 48000


def segments(begin, end):
    # Split the global chunk grid at sequence starts.
    cuts = np.arange(begin + chunk - begin % chunk, end, chunk)
    return np.split(np.arange(begin, end), cuts - begin)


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


def fir(response, taps, window, padding, cutoff=low, upper=high):
    delay = 0 if padding == "causal" else (taps - 1) // 2
    y = np.empty_like(x)
    for seq in np.split(i, starts[1:]):
        padded = np.pad(
            x[seq], (taps - 1 - delay, delay), mode="constant" if padding == "causal" else padding
        )
        for part in segments(seq[0], seq[-1] + 1):
            freq = stats.gmean(np.maximum(cutoff[part], 1e-30)) / sf
            if response.startswith("band"):
                lo = np.clip(freq, 1e-9, 0.499999)
                hi = np.clip(
                    stats.gmean(np.maximum(upper[part], 1e-30)) / sf,
                    max(lo * 1.000001, 2e-9),
                    0.4999995,
                )
                edges = 2 * np.array([lo, hi])
            else:
                edges = 2 * np.clip(freq, 1e-9, 0.4999995)
            weights = signal.firwin(taps, edges, window=window, pass_zero=response, fs=2)
            y[part] = np.convolve(padded, weights, mode="valid")[part - seq[0]]
    return y


def wave_samples(rows, packed):
    # Check the first and last rows after a table rollover. Each row spans two samples.
    n = 2 * (rows + 6)
    values = ((np.arange(n) * 37) % 67 - 33) / 64
    begin = rows if packed else 0
    padded = np.pad(values[begin:], (8192, 8191))
    result = []
    for pos in [2 * rows - 1, 2 * rows, n - 1]:
        start = pos - pos % 2
        cutoff = stats.gmean([500 + (j * 251) % 16001 for j in (start, start + 1)])
        taps = signal.firwin(16384, cutoff, window=("kaiser", 14.5), fs=sf)
        offset = pos - begin
        result.append(np.sum(padded[offset : offset + len(taps)] * taps[::-1]))
    return result


def long_filter(taps, mode):
    # Sample both sides of the interior loop and both ends of the signal.
    n = taps + 33
    values = ((np.arange(n) * 37) % 67 - 33) / 64
    delay = 0 if mode == "causal" else (taps - 1) // 2
    first = taps - 1 - delay
    padded = np.pad(values, (first, delay), mode="constant" if mode == "causal" else mode)
    weights = signal.firwin(taps, 3000, window="hamming", fs=sf)
    y = signal.fftconvolve(padded, weights, mode="valid")
    return y[[0, first - 1, first, first + 17, first + 33, n - 1]]


def biquad(highpass, q, cutoff=low):
    # Prewarp an analog second-order section for arbitrary Q. lfilter carries
    # the two delay values across coefficient changes within each sequence.
    y = np.empty_like(x)
    for seq in np.split(i, starts[1:]):
        state = np.zeros(2)
        for part in segments(seq[0], seq[-1] + 1):
            freq = stats.gmean(np.maximum(cutoff[part], 1e-30)) / sf
            w = np.tan(np.pi * np.clip(freq, 1e-9, 0.4999995))
            b, a = signal.bilinear([1, 0, 0] if highpass else [w * w], [1, w / q, w * w], fs=0.5)
            y[part], state = signal.lfilter(b, a, x[part], zi=state)
    return y


def interp(samples, rates, taps):
    # An arbitrary clock and sequence-local padding need direct sinc evaluation.
    clock = np.r_[0.0, np.cumsum(rates)]
    time = np.interp(np.arange(clock[-1]), clock, np.arange(len(clock)))
    center = np.floor(time).astype(int)
    left = (taps - 1) // 2
    window = signal.windows.kaiser(taps, np.clip(0.15 * taps - 0.5, 3, 14.5))
    weights = window * np.sinc(np.arange(taps) - left - (time - center)[:, None])
    padded = np.pad(samples, (left, taps - 1 - left), mode="reflect")
    samples = np.lib.stride_tricks.sliding_window_view(padded, taps)[center]
    return (samples * weights).sum(axis=1) / weights.sum(axis=1)


def fixtures():
    yield "samples", x
    yield "low", low
    yield "high", high
    yield "ratios", ratios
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
    yield "fir_low", fir("lowpass", 64, ("kaiser", 9.1), "wrap")
    yield "fir_high", fir("highpass", 15, "hamming", "causal")
    yield "fir_pass", fir("bandpass", 4, "blackman", "constant")
    yield "fir_stop", fir("bandstop", 31, "hann", "edge")
    tiny, huge = np.full(len(x), 1e-35), np.full(len(x), 1e8)
    yield "fir_low_max", fir("lowpass", 15, "hann", "reflect", huge)
    yield "fir_high_min", fir("highpass", 15, "hann", "reflect", tiny)
    yield "fir_stop_max", fir("bandstop", 15, "hann", "reflect", huge, huge * 2)
    for rows in (256, 512, 2048):
        yield f"wave_{rows}", wave_samples(rows, rows != 256)
    yield "wave_256_packed", wave_samples(256, True)
    yield "long_odd", long_filter(16383, "reflect")
    yield "long_even", long_filter(16384, "wrap")
    yield "long_causal", long_filter(16383, "causal")
    yield "long_zero", long_filter(16384, "constant")
    yield "bq_low", biquad(False, 0.707)
    yield "bq_high", biquad(True, 0.707)
    yield "bq_resonant", biquad(False, 50)
    yield "bq_damped", biquad(True, 0.1)
    yield "bq_max", biquad(False, 0.707, huge)
    yield "bq_min", biquad(True, 0.707, tiny)
    yield "sinc_table", interp(x, np.full(len(x), 1.25), 31)
    yield "sinc_farrow", interp(x, np.full(len(x), np.sqrt(2)), 32)
    yield "sinc_variable", interp(x, ratios, 16)
    yield (
        "sinc_packed",
        np.concatenate([interp(x[s], ratios[s], 16) for s in np.split(i, starts[1:])]),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    path = Path(__file__).with_suffix(".hpp")
    lines = [
        "// Generated by uv run test/numerical.py.",
        "#pragma once",
        "#include <array>",
        "",
        "namespace numerical {",
    ]
    for name, values in fixtures():
        if not np.isfinite(values).all():
            raise ValueError(f"Non-finite reference in {name}")
        lines.append(f"inline constexpr std::array<double, {len(values)}> {name} = {{")
        for start in range(0, len(values), 4):
            lines.append("    " + ", ".join(f"{v:.17g}" for v in values[start : start + 4]) + ",")
        lines.append("};")
    lines.append("} // namespace numerical")
    if not args.check:
        path.write_text("\n".join(lines) + "\n")
        return
    # Allow last-bit differences between platform math libraries.
    for number, (old, new) in enumerate(zip(path.read_text().splitlines(), lines, strict=True), 1):
        if old == new:
            continue
        if not new.startswith("    ") or not old.endswith(","):
            raise SystemExit(f"Stale fixture at {path}:{number}")
        np.testing.assert_allclose(
            np.array(old[:-1].split(","), float),
            np.array(new[:-1].split(","), float),
            atol=1e-14,
            rtol=0,
            err_msg=f"{path}:{number}",
        )


if __name__ == "__main__":
    main()
