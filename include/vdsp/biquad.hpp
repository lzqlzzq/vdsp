#pragma once

#include <concepts>
#include <cstddef>
#include <vector>
#include <HalideBuffer.h>
#include "vdsp/backend.hpp"

namespace vdsp {
enum BiquadType { LowPass, HighPass };
template<typename T>
concept BiquadSample = std::same_as<T, float> || std::same_as<T, double>;

// Blockwise RBJ low/high-pass: nonempty mono buffers, contiguous and zero-based.
// cutOff: finite positive Hz values, one per sample. sf/Q: finite and positive.
// Each global chunk uses the geometric mean cutoff; chunkSize changes the
// coefficient schedule, not just performance. CPU uses double recursion for
// either I/O type. GPU supports float only, with float recursion and host-double
// coefficients/scan. See docs/operators/biquad.md for numerical guarantees.
//
// CPU x must have a current host copy. GPU x must already have a current device
// allocation matching backend (upload explicitly using device_interface()).
// cutOff must always have a current host copy for validation and the FP64 island.
// Outputs stay on the selected backend; copy GPU output to host explicitly
// before host access. No implicit backend fallback or input upload.
// Scratch and required FP64-island transfers are internal. Device work completes
// before return without downloading the output.
//
// Invalid arguments/backend combinations throw invalid_argument; compilation,
// execution and internal synchronization failures throw runtime_error.
// In-place writes the original allocation and may use scratch. Execution failure
// may partially modify it. Independent calls are thread safe; callers synchronize
// shared writable buffers and their aliases.
// cutOff may overlap x; in-place consumes it before writing and can overwrite it.
template<BiquadSample T>
Halide::Runtime::Buffer<T> biquad(
    const Halide::Runtime::Buffer<T> &x, const Halide::Runtime::Buffer<T> &cutOff,
    double sf, double Q, std::size_t chunkSize, BiquadType type,
    Backend backend = Backend::Cpu);

template<BiquadSample T>
Halide::Runtime::Buffer<T> &biquad_(
    Halide::Runtime::Buffer<T> &x, const Halide::Runtime::Buffer<T> &cutOff,
    double sf, double Q, std::size_t chunkSize, BiquadType type,
    Backend backend = Backend::Cpu);

// indices: strictly increasing sequence starts, first 0, last < x.length().
// The chunk grid stays global. Internal sequence boundaries split crossing
// chunks into pieces with independent geometric-mean coefficients; sequence
// starts reset state exactly at that sample.
template<BiquadSample T>
Halide::Runtime::Buffer<T> biquad_varlen(
    const Halide::Runtime::Buffer<T> &x, const Halide::Runtime::Buffer<T> &cutOff,
    double sf, double Q, const std::vector<std::size_t> &indices,
    std::size_t chunkSize, BiquadType type, Backend backend = Backend::Cpu);

template<BiquadSample T>
Halide::Runtime::Buffer<T> &biquad_varlen_(
    Halide::Runtime::Buffer<T> &x, const Halide::Runtime::Buffer<T> &cutOff,
    double sf, double Q, const std::vector<std::size_t> &indices,
    std::size_t chunkSize, BiquadType type, Backend backend = Backend::Cpu);
}  // namespace vdsp
