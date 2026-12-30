# /// script
# requires-python = ">=3.11,<3.15"
# dependencies = ["numpy==2.3.5", "scipy==1.16.3"]
# ///
"""Live Python (SciPy/NumPy) <-> C++ parity test for vdsp::iir."""

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy import signal


def rel_rms(got, ref):
    diff = got - ref
    return float(np.sqrt(np.dot(diff, diff) / max(float(np.dot(ref, ref)), 1e-300)))


def apply_packed(x, starts, fn):
    if starts is None:
        return fn(x)
    return np.concatenate([fn(seq) for seq in np.split(x, starts[1:])])


def run_case(runner, tmp, backend, dtype_name, op, x, starts=None, sos=None, padding=None, padlen=None, param=None):
    np_dtype = np.float64 if dtype_name == "f64" else np.float32
    x_q = np.asarray(x, dtype=np_dtype)
    in_path = tmp / "in.bin"
    out_path = tmp / "out.bin"
    x_q.tofile(in_path)
    cmd = [
        runner,
        "--backend", backend,
        "--dtype", dtype_name,
        "--op", op,
        "--in", str(in_path),
        "--out", str(out_path),
    ]
    if starts is not None:
        cmd += ["--starts", ",".join(str(s) for s in starts)]
    if sos is not None:
        sos_path = tmp / "sos.bin"
        np.asarray(sos, dtype=np.float64).ravel().tofile(sos_path)
        cmd += ["--sos", str(sos_path)]
    if padding is not None:
        cmd += ["--padding", padding]
    if padlen is not None:
        cmd += ["--padlen", str(padlen)]
    if param is not None:
        cmd += ["--param", repr(param)]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"Runner failed ({res.returncode}): {res.stderr.strip()}")
    got = np.fromfile(out_path, dtype=np_dtype).astype(np.float64)

    x64 = x_q.astype(np.float64)
    if op == "sosfilt":
        ref = apply_packed(x64, starts, lambda s: signal.sosfilt(sos, s))
    elif op == "filtfilt":
        padtype = None if padding == "none" else padding
        ref = apply_packed(x64, starts, lambda s: signal.sosfiltfilt(sos, s, padtype=padtype, padlen=padlen))
    elif op == "preemphasis":
        ref = apply_packed(x64, starts, lambda s: signal.lfilter([1.0, -param], [1.0], s))
    elif op == "deemphasis":
        ref = apply_packed(x64, starts, lambda s: signal.lfilter([1.0], [1.0, -param], s))
    elif op == "dc_blocker":
        ref = apply_packed(x64, starts, lambda s: signal.lfilter([1.0, -1.0], [1.0, -param], s))
    else:
        raise ValueError(f"Unknown op: {op}")

    if got.shape != ref.shape or not np.isfinite(got).all():
        raise AssertionError(f"Shape or finiteness mismatch for {op}")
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
        print(f"iir live parity on GPU ({probe.stdout.strip()})")
    else:
        print("iir live parity on CPU")

    rng = np.random.default_rng(303)
    butter4 = signal.butter(4, 0.25, output="sos")
    butter8 = signal.butter(8, 0.15, output="sos")
    cheby6 = signal.cheby1(6, 1.0, 0.2, output="sos")
    cheby2_6 = signal.cheby2(6, 40.0, 0.35, output="sos")
    ellip6 = signal.ellip(6, 0.5, 40.0, 0.3, output="sos")
    bessel4 = signal.bessel(4, 0.3, output="sos")

    packed_causal = [0, 1, 19, 120, 257, 1025, 2048]
    packed_ff = [0, 128, 300, 777]

    cases = [
        ("sos_butter4_single", "sosfilt", 4097, None, butter4, None, None, None, 1e-12),
        ("sos_butter8_single", "sosfilt", 4097, None, butter8, None, None, None, 1e-12),
        ("sos_cheby6_packed", "sosfilt", 2049, packed_causal, cheby6, None, None, None, 1e-12),
        ("sos_cheby2_packed", "sosfilt", 2049, packed_causal, cheby2_6, None, None, None, 1e-12),
        ("sos_ellip6_packed", "sosfilt", 2049, packed_causal, ellip6, None, None, None, 1e-12),
        ("sos_bessel4_single", "sosfilt", 1025, None, bessel4, None, None, None, 1e-12),
        ("ff_odd_default", "filtfilt", 1025, None, butter4, "odd", None, None, 1e-11),
        ("ff_even_default", "filtfilt", 1025, None, cheby6, "even", None, None, 1e-11),
        ("ff_const_custom", "filtfilt", 1025, None, ellip6, "constant", 24, None, 1e-11),
        ("ff_none", "filtfilt", 1025, None, butter4, "none", 0, None, 1e-11),
        ("ff_packed_odd", "filtfilt", 1025, packed_ff, butter4, "odd", None, None, 1e-11),
        ("ff_packed_even", "filtfilt", 1025, packed_ff, butter4, "even", 19, None, 1e-11),
        ("ff_packed_const", "filtfilt", 1025, packed_ff, butter4, "constant", 19, None, 1e-11),
        ("ff_packed_none", "filtfilt", 2049, packed_causal, butter4, "none", 0, None, 1e-11),
        ("pre_single", "preemphasis", 4097, None, None, None, None, 0.97, 1e-13),
        ("pre_packed", "preemphasis", 2049, packed_causal, None, None, None, -0.5, 1e-13),
        ("de_single", "deemphasis", 4097, None, None, None, None, 0.97, 1e-13),
        ("de_packed", "deemphasis", 2049, packed_causal, None, None, None, -0.5, 1e-13),
        ("dc_single", "dc_blocker", 4097, None, None, None, None, 0.995, 1e-13),
        ("dc_packed", "dc_blocker", 2049, packed_causal, None, None, None, 0.95, 1e-13),
    ]
    dtypes = [("f32", 1e-4)] if args.gpu else [("f64", None), ("f32", 1e-6)]
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        for dtype_name, override_limit in dtypes:
            worst = 0.0
            for name, op, n, starts, sos, pad, padlen, param, f64_limit in cases:
                x = rng.uniform(-0.35, 0.35, size=n) + 0.4 * np.sin(0.029 * np.arange(n)) + 0.15
                err = run_case(args.runner, tmp, backend, dtype_name, op, x, starts, sos, pad, padlen, param)
                worst = max(worst, err)
                lim = f64_limit if override_limit is None else override_limit
                if not (err < lim):
                    raise AssertionError(f"{dtype_name} {name}: relRMS={err:.3e} >= {lim:.1e}")
            print(f"  {dtype_name}: {len(cases)} cases passed (worst relRMS={worst:.3e})")


if __name__ == "__main__":
    main()
