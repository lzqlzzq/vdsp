#pragma once

#include "vdsp/backend.hpp"

#include <concepts>
#include <cstddef>
#include <utility>
#include <vector>
#include <HalideBuffer.h>

namespace vdsp {

template<typename T>
concept SincSample = std::same_as<T, float> || std::same_as<T, double>;

enum SincPadding { ZeroPad, ClampPad, ReflectPad, CircularPad };

// Rates are output samples per input sample. Pass dense zero-based 1D buffers.
// The signal must be current on the selected backend and ratios on the host.
template<SincSample T>
Halide::Runtime::Buffer<T> sinc_resample(
    const Halide::Runtime::Buffer<T> &x,
    double ratio,
    std::size_t taps,
    SincPadding padding = ZeroPad,
    Backend backend = Backend::Cpu);

template<SincSample T>
Halide::Runtime::Buffer<T> sinc_resample(
    const Halide::Runtime::Buffer<T> &x,
    const Halide::Runtime::Buffer<T> &ratios,
    std::size_t taps,
    SincPadding padding = ZeroPad,
    Backend backend = Backend::Cpu);

// Each sequence has its own clock and padding. Supply starts without a sentinel.
// The returned starts can be passed to unpack_varlen with the packed output.
template<SincSample T>
std::pair<Halide::Runtime::Buffer<T>, std::vector<std::size_t>>
sinc_resample_varlen(
    const Halide::Runtime::Buffer<T> &x,
    double ratio,
    std::size_t taps,
    SincPadding padding,
    const std::vector<std::size_t> &indices,
    Backend backend = Backend::Cpu);

template<SincSample T>
std::pair<Halide::Runtime::Buffer<T>, std::vector<std::size_t>>
sinc_resample_varlen(
    const Halide::Runtime::Buffer<T> &x,
    double ratio,
    std::size_t taps,
    const std::vector<std::size_t> &indices,
    Backend backend = Backend::Cpu);

template<SincSample T>
std::pair<Halide::Runtime::Buffer<T>, std::vector<std::size_t>>
sinc_resample_varlen(
    const Halide::Runtime::Buffer<T> &x,
    const Halide::Runtime::Buffer<T> &ratios,
    std::size_t taps,
    SincPadding padding,
    const std::vector<std::size_t> &indices,
    Backend backend = Backend::Cpu);

template<SincSample T>
std::pair<Halide::Runtime::Buffer<T>, std::vector<std::size_t>>
sinc_resample_varlen(
    const Halide::Runtime::Buffer<T> &x,
    const Halide::Runtime::Buffer<T> &ratios,
    std::size_t taps,
    const std::vector<std::size_t> &indices,
    Backend backend = Backend::Cpu);

// Host planning uses the same clock independently of the tap count.
std::size_t sinc_resample_output_length(std::size_t inputLength, double ratio);
std::size_t sinc_resample_input_length(std::size_t outputs, double ratio);

template<SincSample T>
std::size_t sinc_resample_output_length(
    const Halide::Runtime::Buffer<T> &ratios);

template<SincSample T>
std::size_t sinc_resample_input_length(
    const Halide::Runtime::Buffer<T> &ratios,
    std::size_t outputs);

}  // namespace vdsp
