#pragma once

#include <cstddef>
#include <cstdint>
#include <HalideBuffer.h>
#include "vdsp/backend.hpp"
#include "vdsp/sample.hpp"

namespace vdsp {
// Constant-rate band-limited resampling (fast path for a rational rate).
//
// Output o is at input position
//
//   p_o = start + o * num / den
//   idx_o = start + (o * num) / den          (floor, integer arithmetic)
//   phase_o = (o * num) % den                (0 .. den-1)
//
// and with taps = 2 * halfWidth + 1, k = t - halfWidth:
//
//   table[q][t] = normalize(kaiser(t) * sinc(k - q/den))
//   y[o]        = sum_t table[phase_o][t] * x[idx_o + k]
//
// `num/den` is the input-step per output (num < den upsamples, num > den
// downsamples); it is reduced internally, so e.g. 48000/44100 may be passed
// as 48000/44100 or 160/147.  kaiser is the same symmetric Kaiser window as
// sinc_resample_variable_rate, beta = clamp(0.15*taps - 0.5, 3, 14.5).  The phase table is
// exact: there is no interpolation in the phase dimension, so the accuracy is
// the Kaiser window bound (for the common rates this is the same or better
// than the grid+Farrow path's implementation error).
//
// start is the integer input index of output 0 (phase 0).  A fractional start
// is expressed by the caller through a shift/padding; every window must fit
// inside x: start - halfWidth >= 0 and idx_last + halfWidth < x.length().
// The operator does not clamp, zero-pad or move x.
//
// Constraints: num, den > 0; den <= 4096 and den * taps <= 4,000,000 (the
// table is built and cached on the host); (den-1)*num and the largest index
// must fit int32.  Larger denominators or an arbitrary/variable position
// table use sinc_resample_variable_rate (grid) instead; this function never falls back.
//
// CPU: float and double.  GPU: float only; double on a GPU backend is
// rejected.  Allocating only, stateless, and safe for independent concurrent
// calls.  The output length is exactly `outputs` and stays on the selected
// backend; copy a GPU output to host explicitly before reading it.
//
// Invalid arguments and unsupported dtype/backend combinations throw
// invalid_argument; compilation, execution and synchronization failures throw
// runtime_error.  No implicit backend fallback.
template<SincSample T>
Halide::Runtime::Buffer<T> sinc_resample_fixed_rate(
    const Halide::Runtime::Buffer<T> &x,
    std::int64_t num,
    std::int64_t den,
    std::int64_t start,
    std::size_t outputs,
    std::size_t halfWidth,
    Backend backend = Backend::Cpu);

// Variable-length blocks at one fixed rational rate.  C blocks are
// concatenated: block c starts at input index starts[c] (phase 0) and
// produces outputs[c] samples, occupying
// [sum_{d<c} outputs[d], +outputs[c]) in the returned buffer.  The rate and
// the exact phase table are shared by all blocks.
//
// starts and outputs are int32 arrays with current host copies and the same extent C >= 1;
// sum(outputs) must fit int32.  Every block must satisfy the same padding
// rule as the single-block entry: starts[c] - halfWidth >= 0 and
// starts[c] + (outputs[c]-1)*num/den + halfWidth < x.length().  A block with
// outputs[c] == 0 is allowed and contributes nothing.
//
// This is the direct polyphase kernel (1 table load + 1 x load + 1 FMA per
// tap); it amortizes per-call setup and dispatch across blocks.  CPU:
// float/double.  GPU: float only.  The output stays on the selected backend.
// Invalid arguments throw invalid_argument; execution failures throw
// runtime_error; no implicit backend fallback.
template<SincSample T>
Halide::Runtime::Buffer<T> sinc_resample_fixed_rate_varlen(
    const Halide::Runtime::Buffer<T> &x,
    std::int64_t num,
    std::int64_t den,
    const Halide::Runtime::Buffer<std::int32_t> &starts,
    const Halide::Runtime::Buffer<std::int32_t> &outputs,
    std::size_t halfWidth,
    Backend backend = Backend::Cpu);
}  // namespace vdsp
