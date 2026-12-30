# /// script
# requires-python = ">=3.11,<3.15"
# dependencies = ["numpy==2.3.5", "scipy==1.16.3"]
# ///
"""Live Python (SciPy/NumPy) <-> C++ parity test for vdsp::interp."""

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy import interpolate, signal, special

PAD_MODE = {
    "zero": "constant",
    "clamp": "edge",
    "reflect": "reflect",
    "circular": "wrap",
}


def sample_clock(n, rate_or_rates):
    if np.ndim(rate_or_rates) == 0:
        out_len = int(np.ceil(n * float(rate_or_rates)))
        return np.arange(out_len, dtype=np.float64) / float(rate_or_rates)
    clock = np.r_[0.0, np.cumsum(rate_or_rates)]
    out_len = int(np.ceil(clock[-1]))
    return np.interp(np.arange(out_len, dtype=np.float64), clock, np.arange(len(clock), dtype=np.float64))


def sinc_ref(samples, rate_or_rates, taps, pad_mode):
    time = sample_clock(len(samples), rate_or_rates)
    center = np.floor(time).astype(int)
    left = (taps - 1) // 2
    window = signal.windows.kaiser(taps, float(np.clip(0.15 * taps - 0.5, 3.0, 14.5)))
    weights = window * np.sinc(np.arange(taps) - left - (time - center)[:, None])
    padded = np.pad(samples, (left, taps - 1 - left), mode=pad_mode)
    windows = np.lib.stride_tricks.sliding_window_view(padded, taps)[center]
    return (windows * weights).sum(axis=1) / weights.sum(axis=1)


def linear_ref(samples, rate_or_rates, pad_mode):
    time = sample_clock(len(samples), rate_or_rates)
    if pad_mode == "edge":
        return np.interp(time, np.arange(len(samples), dtype=np.float64), samples)
    padded = np.pad(samples, (1, 2), mode=pad_mode)
    return np.interp(time + 1.0, np.arange(len(padded), dtype=np.float64), padded)


def cubic_ref(samples, rate_or_rates, pad_mode):
    time = sample_clock(len(samples), rate_or_rates)
    padded = np.pad(samples, (2, 3), mode=pad_mode)
    slopes = np.zeros_like(padded)
    slopes[1:-1] = 0.5 * (padded[2:] - padded[:-2])
    spline = interpolate.CubicHermiteSpline(np.arange(len(padded), dtype=np.float64), padded, slopes)
    return spline(time + 2.0)


def decimate_ref(samples, factor, taps, pad_mode):
    beta = float(np.clip(0.15 * taps - 0.5, 3.0, 14.5))
    half = (taps + 1) // 2
    radius = (taps * factor) // 2 - (1 if taps % 2 == 0 else 0)
    n = np.arange(-radius, radius + 1, dtype=np.float64)
    v = n / (factor * half)
    weights = special.i0(beta * np.sqrt(np.maximum(0.0, 1.0 - v * v))) / special.i0(beta)
    weights *= np.sinc(n / factor)
    weights /= weights.sum()
    padded = np.pad(samples, (radius, radius), mode=pad_mode)
    return np.convolve(padded, weights, mode="valid")[::factor]


def upsample_ref(samples, factor, taps, pad_mode):
    beta = float(np.clip(0.15 * taps - 0.5, 3.0, 14.5))
    half = (taps + 1) // 2
    left = (taps - 1) // 2
    right = taps - 1 - left
    padded = np.pad(samples, (left, right), mode=pad_mode)
    windows = np.lib.stride_tricks.sliding_window_view(padded, taps)
    out = np.empty((len(samples), factor), dtype=np.float64)
    out[:, 0] = samples
    i0_beta = special.i0(beta)
    for phase in range(1, factor):
        u = np.arange(taps, dtype=np.float64) - left - phase / factor
        v = u / half
        weights = special.i0(beta * np.sqrt(np.maximum(0.0, 1.0 - v * v))) / i0_beta
        weights *= np.sinc(u)
        weights /= weights.sum()
        out[:, phase] = windows @ weights
    return out.ravel()


def rel_rms(got, ref):
    diff = got - ref
    return float(np.sqrt(np.dot(diff, diff) / max(float(np.dot(ref, ref)), 1e-300)))


def run_case(runner, tmp, backend, dtype_name, op, x, padding, starts=None, ratio=None, ratios=None, taps=64, factor=1):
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
        "--padding", padding,
        "--taps", str(taps),
        "--factor", str(factor),
        "--in", str(in_path),
        "--out", str(out_path),
    ]
    ratios_q = None
    if ratio is not None:
        cmd += ["--ratio", repr(ratio)]
    if ratios is not None:
        ratios_q = np.asarray(ratios, dtype=np_dtype)
        ratios_path = tmp / "ratios.bin"
        ratios_q.tofile(ratios_path)
        cmd += ["--ratios", str(ratios_path)]
    out_starts_path = None
    if starts is not None:
        out_starts_path = tmp / "out_starts.bin"
        cmd += ["--starts", ",".join(str(s) for s in starts), "--out-starts", str(out_starts_path)]

    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"Runner failed ({res.returncode}): {res.stderr.strip()}")
    got = np.fromfile(out_path, dtype=np_dtype).astype(np.float64)

    x64 = x_q.astype(np.float64)
    r64 = None if ratios_q is None else ratios_q.astype(np.float64)
    pad_mode = PAD_MODE[padding]

    def eval_seq(seq, seq_r):
        ctrl = seq_r if seq_r is not None else ratio
        if op == "sinc":
            return sinc_ref(seq, ctrl, taps, pad_mode)
        if op == "linear":
            return linear_ref(seq, ctrl, pad_mode)
        if op == "cubic":
            return cubic_ref(seq, ctrl, pad_mode)
        if op == "decimate":
            return decimate_ref(seq, factor, taps, pad_mode)
        if op == "upsample":
            return upsample_ref(seq, factor, taps, pad_mode)
        raise ValueError(f"Unknown op: {op}")

    if starts is None:
        ref = eval_seq(x64, r64)
    else:
        idx = np.arange(len(x64))
        parts = []
        exp_starts = []
        offset = 0
        for s in np.split(idx, starts[1:]):
            exp_starts.append(offset)
            out_part = eval_seq(x64[s], None if r64 is None else r64[s])
            parts.append(out_part)
            offset += len(out_part)
        ref = np.concatenate(parts)
        got_starts = np.fromfile(out_starts_path, dtype=np.uint64).tolist()
        if got_starts != exp_starts:
            raise AssertionError(f"Packed output starts mismatch for {op}: got {got_starts}, expected {exp_starts}")

    if got.shape != ref.shape or not np.isfinite(got).all():
        raise AssertionError(f"Shape or finiteness mismatch for {op} ({got.shape} vs {ref.shape})")
    return rel_rms(got, ref) if op == "sinc" else float(np.max(np.abs(got - ref)))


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
        print(f"interp live parity on GPU ({probe.stdout.strip()})")
    else:
        print("interp live parity on CPU")

    rng = np.random.default_rng(404)
    packed_starts = [0, 1, 13, 64, 199, 516]

    # (name, op, n, starts, padding, ratio, var_ratios, taps, factor)
    cases = [
        ("sinc_table", "sinc", 513, None, "reflect", 1.25, False, 31, 1),
        ("sinc_farrow", "sinc", 513, None, "reflect", float(np.sqrt(2.0)), False, 32, 1),
        ("sinc_var", "sinc", 513, None, "zero", None, True, 16, 1),
        ("sinc_packed", "sinc", 517, packed_starts, "reflect", None, True, 16, 1),
        ("linear_rational", "linear", 513, None, "reflect", 1.5, False, 64, 1),
        ("linear_irrational", "linear", 513, None, "clamp", float(np.sqrt(2.0)), False, 64, 1),
        ("linear_var", "linear", 513, None, "zero", None, True, 64, 1),
        ("linear_packed_fixed", "linear", 517, packed_starts, "circular", 1.25, False, 64, 1),
        ("linear_packed_var", "linear", 517, packed_starts, "reflect", None, True, 64, 1),
        ("cubic_rational", "cubic", 513, None, "reflect", 1.5, False, 64, 1),
        ("cubic_irrational", "cubic", 513, None, "clamp", float(np.sqrt(2.0)), False, 64, 1),
        ("cubic_var", "cubic", 513, None, "zero", None, True, 64, 1),
        ("cubic_packed_fixed", "cubic", 517, packed_starts, "circular", 1.25, False, 64, 1),
        ("cubic_packed_var", "cubic", 517, packed_starts, "reflect", None, True, 64, 1),
        ("decimate_f3_even", "decimate", 1029, None, "reflect", None, False, 16, 3),
        ("decimate_f4_odd", "decimate", 1029, None, "zero", None, False, 17, 4),
        ("decimate_f8_64", "decimate", 1029, None, "clamp", None, False, 64, 8),
        ("decimate_packed", "decimate", 517, packed_starts, "circular", None, False, 16, 3),
        ("upsample_f3_tile", "upsample", 2051, None, "reflect", None, False, 16, 3),
        ("upsample_f4_odd", "upsample", 513, None, "clamp", None, False, 17, 4),
        ("upsample_f2_64", "upsample", 513, None, "zero", None, False, 64, 2),
        ("upsample_packed_dense", "upsample", 192, [0, 64, 128], "reflect", None, False, 17, 3),
        ("upsample_packed_skew", "upsample", 517, packed_starts, "zero", None, False, 16, 3),
    ]
    dtypes = [("f32", 1e-4, 1e-4)] if args.gpu else [("f64", 1e-9, 1e-12), ("f32", 1e-5, 1e-5)]
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        for dtype_name, sinc_limit, other_limit in dtypes:
            worst_sinc = 0.0
            worst_other = 0.0
            for name, op, n, starts, pad, ratio, use_var, taps, factor in cases:
                x = 0.6 * np.sin(0.11 * np.arange(n)) + rng.uniform(-0.3, 0.3, size=n)
                ratios = (0.5 + 0.25 * (np.arange(n) % 7)).astype(np.float64) if use_var else None
                err = run_case(args.runner, tmp, backend, dtype_name, op, x, pad, starts, ratio, ratios, taps, factor)
                lim = sinc_limit if op == "sinc" else other_limit
                if op == "sinc":
                    worst_sinc = max(worst_sinc, err)
                else:
                    worst_other = max(worst_other, err)
                if not (err < lim):
                    metric = "relRMS" if op == "sinc" else "maxAbs"
                    raise AssertionError(f"{dtype_name} {name}: {metric}={err:.3e} >= {lim:.1e}")
            print(
                f"  {dtype_name}: {len(cases)} cases passed "
                f"(worst sinc relRMS={worst_sinc:.3e}, other maxAbs={worst_other:.3e})"
            )


if __name__ == "__main__":
    main()
