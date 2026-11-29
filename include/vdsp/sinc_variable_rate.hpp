#pragma once

#include <concepts>
#include <cstddef>
#include <HalideBuffer.h>
#include "vdsp/backend.hpp"
#include "vdsp/sample.hpp"

namespace vdsp {
// Grid-driven band-limited interpolation.  For each output o, with
// p = grid[o], idx[o] = round(p) (ties to even), dev[o] = p - idx[o] in
// [-0.5, 0.5], taps = 2 * halfWidth + 1 and k = t - halfWidth:
//
//   w_o(t) = kaiser(t) * sinc(k - dev[o])
//   y[o]   = sum_t w_o(t) * x[idx[o] + k] / sum_t w_o(t)
//
// kaiser is the symmetric Kaiser window over taps, with
// beta = clamp(0.15 * taps - 0.5, 3, 14.5) (the common SRC choice: the
// stopband follows the filter length instead of being fixed like a Hann
// window's).  sinc(u) = sin(pi*u)/(pi*u).  The output length is
// grid.length().
//
// x must be padded by the caller: every window must fit inside the buffer,
// i.e. idx[o] - halfWidth >= 0 and idx[o] + halfWidth < x.length().
// Out-of-range positions are rejected before execution; the operator does not
// clamp, zero-pad or move x.  halfWidth >= 1 (taps >= 3).
//
// grid is read on the host (double) for validation and rounding, so it must
// have a current host copy; x follows the backend's residency rule.  grid is
// double because float32 positions cannot resolve absolute sample indices
// beyond 2^24.
//
// float and double share one direct-form Farrow implementation: each tap of
// the kernel is a degree-9 polynomial in u = 2*dev, fitted on the host (least
// squares) to the normalized Kaiser-windowed sinc, and the accumulated sum is
// divided by the polynomial's DC sum so the gain is exactly one for every dev.
// The coefficients are (order+1)*taps values and are cached by the host per
// taps.  Measured against the exact kernel the fit is about -152 dB worst /
// -173 dB RMS; with the Kaiser window the total interpolation error is -84 dB
// at taps=63 and about -145/-150 dB at taps=255/511.  Integer positions match
// x[idx] to the fit error (not bit exactly).  See docs/operators/sinc_variable_rate.md.
//
// CPU: float and double.  GPU: float only; double on a GPU backend is
// rejected.  Allocating only (the output length generally differs from x),
// stateless, and safe for independent concurrent calls.  Outputs stay on the
// selected backend; copy a GPU output to host explicitly before reading it.
//
// Invalid arguments and unsupported dtype/backend combinations throw
// invalid_argument; compilation, execution and synchronization failures throw
// runtime_error.  No implicit backend fallback.
template<SincSample T>
Halide::Runtime::Buffer<T> sinc_resample_variable_rate(
    const Halide::Runtime::Buffer<T> &x,
    const Halide::Runtime::Buffer<double> &grid,
    std::size_t halfWidth,
    Backend backend = Backend::Cpu);
}  // namespace vdsp
