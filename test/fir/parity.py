# /// script
# requires-python = ">=3.11,<3.15"
# dependencies = ["numpy==2.3.5", "scipy==1.16.3"]
# ///
"""Live Python (SciPy/NumPy) <-> C++ parity test for vdsp::fir."""

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy import signal, stats

WINDOW_SPEC = {
    "hann": "hann",
    "hamming": "hamming",
    "blackman": "blackman",
}
PAD_MODE = {
    "causal": "constant",
    "zero": "constant",
    "clamp": "edge",
    "reflect": "reflect",
    "circular": "wrap",
}


def segments(begin, end, chunk):
    cuts = np.arange(begin + chunk - begin % chunk, end, chunk)
    return np.split(np.arange(begin, end), cuts - begin)


def fir_reference(x, low, high, sf, response, taps, chunk, window, boundary, starts):
    delay = 0 if boundary == "causal" else (taps - 1) // 2
    win = ("kaiser", float(np.clip(0.15 * taps - 0.5, 3.0, 14.5))) if window == "kaiser" else WINDOW_SPEC[window]
    y = np.empty_like(x, dtype=np.float64)
    idx = np.arange(len(x))
    seqs = np.split(idx, starts[1:]) if starts else [idx]
    for seq in seqs:
        padded = np.pad(x[seq], (taps - 1 - delay, delay), mode=PAD_MODE[boundary])
        for part in segments(int(seq[0]), int(seq[-1]) + 1, chunk):
            freq = stats.gmean(np.maximum(low[part], 1e-30)) / sf
            if response.startswith("band"):
                lo = float(np.clip(freq, 1e-9, 0.499999))
                hi = float(
                    np.clip(
                        stats.gmean(np.maximum(high[part], 1e-30)) / sf,
                        max(lo * 1.000001, 2e-9),
                        0.4999995,
                    )
                )
                edges = 2.0 * np.array([lo, hi])
            else:
                edges = 2.0 * float(np.clip(freq, 1e-9, 0.4999995))
            weights = signal.firwin(taps, edges, window=win, pass_zero=response, fs=2)
            y[part] = np.convolve(padded, weights, mode="valid")[part - seq[0]]
    return y


def run_case(runner, tmp, backend, dtype_name, x, low, high, sf, response, taps, chunk, window, boundary, starts):
    np_dtype = np.float64 if dtype_name == "f64" else np.float32
    x_q = np.asarray(x, dtype=np_dtype)
    low_q = np.asarray(low, dtype=np_dtype)
    in_path = tmp / "in.bin"
    low_path = tmp / "low.bin"
    out_path = tmp / "out.bin"
    x_q.tofile(in_path)
    low_q.tofile(low_path)
    cmd = [
        runner,
        "--backend", backend,
        "--dtype", dtype_name,
        "--response", response,
        "--window", window,
        "--boundary", boundary,
        "--sf", repr(sf),
        "--taps", str(taps),
        "--chunk", str(chunk),
        "--in", str(in_path),
        "--low", str(low_path),
        "--out", str(out_path),
    ]
    high_q = None
    if high is not None:
        high_q = np.asarray(high, dtype=np_dtype)
        high_path = tmp / "high.bin"
        high_q.tofile(high_path)
        cmd += ["--high", str(high_path)]
    if starts is not None:
        cmd += ["--starts", ",".join(str(s) for s in starts)]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"Runner failed ({res.returncode}): {res.stderr.strip()}")
    got = np.fromfile(out_path, dtype=np_dtype).astype(np.float64)
    ref = fir_reference(
        x_q.astype(np.float64),
        low_q.astype(np.float64),
        None if high_q is None else high_q.astype(np.float64),
        sf, response, taps, chunk, window, boundary, starts,
    )
    if got.shape != ref.shape or not np.isfinite(got).all():
        raise AssertionError(f"Shape or finiteness mismatch for {response}/{window}/{boundary}")
    return float(np.max(np.abs(got - ref)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runner", required=True)
    parser.add_argument("--gpu", action="store_true")
    args = parser.parse_args()

    backend = "cpu"
    if args.gpu:
        probe = subprocess.run([args.runner, "--probe-gpu"], capture_output=True, text=True)
        if probe.returncode == 77:
            print("SKIP: no GPU backend built")
            sys.exit(77)
        if probe.returncode != 0:
            raise SystemExit(probe.stderr.strip() or f"GPU probe failed ({probe.returncode})")
        backend = "gpu"
        print(f"fir live parity on GPU ({probe.stdout.strip()})")
    else:
        print("fir live parity on CPU")

    rng = np.random.default_rng(101)
    sf = 48000.0
    cases = [
        ("lowpass_single", 1029, None, "lowpass", 64, 64, "kaiser", "reflect"),
        ("highpass_single", 517, None, "highpass", 31, 32, "hamming", "causal"),
        ("bandpass_single", 513, None, "bandpass", 32, 48, "blackman", "zero"),
        ("bandstop_single", 515, None, "bandstop", 63, 64, "hann", "clamp"),
        ("lowpass_packed", 1031, [0, 1, 7, 130, 513, 1030], "lowpass", 64, 32, "kaiser", "circular"),
        ("highpass_packed", 1031, [0, 1, 7, 130, 513, 1030], "highpass", 15, 32, "hamming", "causal"),
        ("bandpass_packed", 1031, [0, 1, 7, 130, 513, 1030], "bandpass", 24, 32, "blackman", "zero"),
        ("bandstop_packed", 1031, [0, 1, 7, 130, 513, 1030], "bandstop", 31, 32, "hann", "reflect"),
    ]
    dtypes = [("f32", 1e-4)] if args.gpu else [("f64", 1e-12), ("f32", 1e-5)]
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        for dtype_name, limit in dtypes:
            worst = 0.0
            for name, n, starts, resp, taps, chunk, win, bnd in cases:
                x = rng.uniform(-0.75, 0.75, size=n)
                t = np.linspace(0.0, 1.0, n)
                low = 600.0 + 1800.0 * (0.5 + 0.5 * np.sin(2.0 * np.pi * 3.0 * t))
                high = 5000.0 + 4000.0 * (0.5 + 0.5 * np.cos(2.0 * np.pi * 2.0 * t)) if resp.startswith("band") else None
                err = run_case(args.runner, tmp, backend, dtype_name, x, low, high, sf, resp, taps, chunk, win, bnd, starts)
                worst = max(worst, err)
                if not (err < limit):
                    raise AssertionError(f"{dtype_name} {name}: maxAbs={err:.3e} >= {limit:.1e}")
            print(f"  {dtype_name}: {len(cases)} cases passed (worst maxAbs={worst:.3e}, limit={limit:.1e})")


if __name__ == "__main__":
    main()
