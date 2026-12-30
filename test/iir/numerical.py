"""SciPy numerical reference fixtures for vdsp::iir."""

import numpy as np
from scipy import signal


def packed(x, starts, fn):
    return np.concatenate([fn(seq) for seq in np.split(x, starts[1:])])


def fixtures(shared):
    butter2 = signal.butter(2, 0.25, output="sos")
    butter4 = signal.butter(4, 0.25, output="sos")
    cheby6 = signal.cheby1(6, 1.0, 0.2, output="sos")
    ellip6 = signal.ellip(6, 0.5, 40.0, 0.3, output="sos")

    yield "sos_butter2", butter2.ravel()
    yield "sos_butter4", butter4.ravel()
    yield "sos_cheby6", cheby6.ravel()
    yield "sos_ellip6", ellip6.ravel()

    # Causal cascaded SOS on packed sequences (includes a length-1 sequence).
    yield "iir_sos_butter4", packed(shared.x, shared.starts, lambda s: signal.sosfilt(butter4, s))
    yield "iir_sos_cheby6", packed(shared.x, shared.starts, lambda s: signal.sosfilt(cheby6, s))
    yield "iir_sos_ellip6", packed(shared.x, shared.starts, lambda s: signal.sosfilt(ellip6, s))

    # Zero-phase forward-backward SOS using SciPy's exact sosfiltfilt contract.
    yield "iir_filtfilt_odd", signal.sosfiltfilt(butter4, shared.x, padtype="odd")
    yield "iir_filtfilt_even", signal.sosfiltfilt(butter2, shared.x, padtype="even")
    yield "iir_filtfilt_const", signal.sosfiltfilt(butter4, shared.x, padtype="constant", padlen=5)
    yield "iir_filtfilt_none", signal.sosfiltfilt(butter4, shared.x, padtype=None, padlen=0)

    # Packed filtfilt: SciPy requires sequence length > padlen for non-zero padding;
    # padtype=None allows padlen=0 on length-1 sequences.
    ff_starts = [0, 6, 12]
    yield (
        "iir_filtfilt_packed_odd",
        packed(shared.x, ff_starts, lambda s: signal.sosfiltfilt(butter2, s, padtype="odd", padlen=4)),
    )
    yield (
        "iir_filtfilt_packed_const",
        packed(shared.x, ff_starts, lambda s: signal.sosfiltfilt(butter2, s, padtype="constant", padlen=4)),
    )
    yield (
        "iir_filtfilt_packed_none",
        packed(shared.x, shared.starts, lambda s: signal.sosfiltfilt(butter2, s, padtype=None, padlen=0)),
    )

    # First-order recurrence references via signal.lfilter.
    yield "iir_preemphasis", packed(shared.x, shared.starts, lambda s: signal.lfilter([1.0, -0.97], [1.0], s))
    yield "iir_deemphasis", packed(shared.x, shared.starts, lambda s: signal.lfilter([1.0], [1.0, -0.97], s))
    yield "iir_dc_blocker", packed(shared.x, shared.starts, lambda s: signal.lfilter([1.0, -1.0], [1.0, -0.995], s))
