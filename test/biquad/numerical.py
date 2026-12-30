"""SciPy numerical reference fixtures for vdsp::biquad."""

import numpy as np
from scipy import signal, stats


def analog_prototype(kind, w, q, gain_db):
    # Prewarped analog prototypes whose bilinear transform at fs=0.5 matches
    # the RBJ Audio EQ Cookbook equations identically.
    a_amp = 10.0 ** (gain_db / 40.0)
    sa = np.sqrt(a_amp)
    w2 = w * w
    if kind == "lowpass":
        return [w2], [1.0, w / q, w2]
    if kind == "highpass":
        return [1.0, 0.0, 0.0], [1.0, w / q, w2]
    if kind == "bandpass":
        return [w / q, 0.0], [1.0, w / q, w2]
    if kind == "notch":
        return [1.0, 0.0, w2], [1.0, w / q, w2]
    if kind == "allpass":
        return [1.0, -w / q, w2], [1.0, w / q, w2]
    if kind == "peaking":
        return [1.0, a_amp * w / q, w2], [1.0, w / (a_amp * q), w2]
    if kind == "lowshelf":
        return [a_amp, a_amp * sa * w / q, a_amp * a_amp * w2], [a_amp, sa * w / q, w2]
    if kind == "highshelf":
        return [a_amp * a_amp, a_amp * sa * w / q, a_amp * w2], [1.0, sa * w / q, a_amp * w2]
    raise ValueError(f"Unknown biquad kind: {kind}")


def biquad(shared, kind, q, gain_db=0.0, cutoff=None):
    # Prewarp an analog second-order section for arbitrary Q and gain.
    # lfilter carries the two delay values across coefficient changes within each sequence.
    cutoff = shared.low if cutoff is None else cutoff
    y = np.empty_like(shared.x)
    for seq in np.split(shared.i, shared.starts[1:]):
        state = np.zeros(2)
        for part in shared.segments(seq[0], seq[-1] + 1):
            freq = stats.gmean(np.maximum(cutoff[part], 1e-30)) / shared.sf
            w = np.tan(np.pi * np.clip(freq, 1e-9, 0.4999995))
            b_s, a_s = analog_prototype(kind, w, q, gain_db)
            b, a = signal.bilinear(b_s, a_s, fs=0.5)
            y[part], state = signal.lfilter(b, a, shared.x[part], zi=state)
    return y


def fixtures(shared):
    yield "bq_low", biquad(shared, "lowpass", 0.707)
    yield "bq_high", biquad(shared, "highpass", 0.707)
    yield "bq_bandpass", biquad(shared, "bandpass", 0.707)
    yield "bq_notch", biquad(shared, "notch", 0.707)
    yield "bq_allpass", biquad(shared, "allpass", 0.707)
    yield "bq_peaking", biquad(shared, "peaking", 0.707, 6.0)
    yield "bq_lowshelf", biquad(shared, "lowshelf", 0.707, -6.0)
    yield "bq_highshelf", biquad(shared, "highshelf", 0.707, 6.0)
    yield "bq_resonant", biquad(shared, "lowpass", 50)
    yield "bq_damped", biquad(shared, "highpass", 0.1)
    yield "bq_peaking_extreme", biquad(shared, "peaking", 20.0, 24.0)
    yield "bq_lowshelf_extreme", biquad(shared, "lowshelf", 2.0, -24.0)
    yield "bq_max", biquad(shared, "lowpass", 0.707, 0.0, shared.huge)
    yield "bq_min", biquad(shared, "highpass", 0.707, 0.0, shared.tiny)
    yield "bq_highshelf_max", biquad(shared, "highshelf", 0.707, 12.0, shared.huge)
    yield "bq_notch_min", biquad(shared, "notch", 0.707, 0.0, shared.tiny)
