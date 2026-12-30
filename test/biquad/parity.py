# /// script
# requires-python = ">=3.11,<3.15"
# dependencies = ["numpy==2.3.5", "scipy==1.16.3"]
# ///
"""Live Python (SciPy/NumPy) <-> C++ parity test for vdsp::biquad."""

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy import signal, stats


def segments(begin, end, chunk):
    cuts = np.arange(begin + chunk - begin % chunk, end, chunk)
    return np.split(np.arange(begin, end), cuts - begin)


def analog_prototype(kind, w, q, gain_db):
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
    raise ValueError(f"Unknown kind: {kind}")


def biquad_reference(x, cutoff, sf, kind, q, gain_db, chunk, starts):
    y = np.empty_like(x, dtype=np.float64)
    idx = np.arange(len(x))
    seqs = np.split(idx, starts[1:]) if starts else [idx]
    for seq in seqs:
        state = np.zeros(2, dtype=np.float64)
        for part in segments(int(seq[0]), int(seq[-1]) + 1, chunk):
            freq = stats.gmean(np.maximum(cutoff[part], 1e-30)) / sf
            w = np.tan(np.pi * np.clip(freq, 1e-9, 0.4999995))
            b_s, a_s = analog_prototype(kind, w, q, gain_db)
            b, a = signal.bilinear(b_s, a_s, fs=0.5)
            y[part], state = signal.lfilter(b, a, x[part], zi=state)
    return y


def rel_rms(got, ref):
    diff = got - ref
    return float(np.sqrt(np.dot(diff, diff) / max(float(np.dot(ref, ref)), 1e-300)))


def run_case(runner, tmp, backend, dtype_name, x, cutoff, sf, kind, q, gain_db, chunk, starts):
    np_dtype = np.float64 if dtype_name == "f64" else np.float32
    x_q = np.asarray(x, dtype=np_dtype)
    cut_q = np.asarray(cutoff, dtype=np_dtype)
    in_path = tmp / "in.bin"
    cut_path = tmp / "cut.bin"
    out_path = tmp / "out.bin"
    x_q.tofile(in_path)
    cut_q.tofile(cut_path)
    cmd = [
        runner,
        "--backend", backend,
        "--dtype", dtype_name,
        "--type", kind,
        "--sf", repr(sf),
        "--q", repr(q),
        "--gain-db", repr(gain_db),
        "--chunk", str(chunk),
        "--in", str(in_path),
        "--cutoff", str(cut_path),
        "--out", str(out_path),
    ]
    if starts is not None:
        cmd += ["--starts", ",".join(str(s) for s in starts)]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"Runner failed ({res.returncode}): {res.stderr.strip()}")
    got = np.fromfile(out_path, dtype=np_dtype).astype(np.float64)
    ref = biquad_reference(x_q.astype(np.float64), cut_q.astype(np.float64), sf, kind, q, gain_db, chunk, starts)
    if got.shape != ref.shape or not np.isfinite(got).all():
        raise AssertionError(f"Shape or finiteness mismatch for {kind}")
    return rel_rms(got, ref)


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
        print(f"biquad live parity on GPU ({probe.stdout.strip()})")
    else:
        print("biquad live parity on CPU")

    rng = np.random.default_rng(202)
    sf = 48000.0
    packed_starts = [0, 1, 17, 256, 259, 1024, 2050]
    base_cases = [
        ("lowpass", 4099, None, 0.707, 0.0, 256, False),
        ("highpass", 4099, None, 0.707, 0.0, 256, False),
        ("bandpass", 4099, None, 1.4, 0.0, 128, False),
        ("notch", 4099, None, 2.0, 0.0, 128, False),
        ("allpass", 4099, None, 0.707, 0.0, 128, False),
        ("peaking", 4099, None, 1.2, 6.0, 256, False),
        ("lowshelf", 4099, None, 0.707, -6.0, 256, False),
        ("highshelf", 4099, None, 0.707, 6.0, 256, False),
        ("peaking", 2051, packed_starts, 0.707, -9.0, 64, False),
        ("lowshelf", 2051, packed_starts, 0.707, 9.0, 64, False),
        ("highshelf", 2051, packed_starts, 0.707, -6.0, 64, False),
        ("bandpass", 2051, packed_starts, 1.0, 0.0, 64, False),
        ("notch", 2051, packed_starts, 1.5, 0.0, 64, False),
        ("allpass", 2051, packed_starts, 0.707, 0.0, 64, False),
    ]
    cpu_stress = [
        ("peaking", 1025, None, 20.0, 18.0, 64, True),
        ("lowshelf", 1025, None, 2.0, -24.0, 64, True),
    ]
    dtypes = [("f32", 1e-4, 1e-4)] if args.gpu else [("f64", 1e-12, 1e-10), ("f32", 1e-6, 1e-5)]
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        for dtype_name, limit, stress_limit in dtypes:
            cases = base_cases + ([] if args.gpu else cpu_stress)
            worst = 0.0
            for kind, n, starts, q, gain_db, chunk, is_stress in cases:
                x = rng.uniform(-0.5, 0.5, size=n) + 0.3 * np.sin(0.031 * np.arange(n))
                t = np.linspace(0.0, 1.0, n)
                cutoff = 200.0 * (30.0 ** (0.5 + 0.5 * np.sin(2.0 * np.pi * 2.5 * t)))
                err = run_case(args.runner, tmp, backend, dtype_name, x, cutoff, sf, kind, q, gain_db, chunk, starts)
                worst = max(worst, err)
                lim = stress_limit if is_stress else limit
                if not (err < lim):
                    tag = "packed" if starts else "single"
                    raise AssertionError(f"{dtype_name} {kind}({tag}): relRMS={err:.3e} >= {lim:.1e}")
            print(f"  {dtype_name}: {len(cases)} cases passed (worst relRMS={worst:.3e}, limit={limit:.1e})")


if __name__ == "__main__":
    main()
