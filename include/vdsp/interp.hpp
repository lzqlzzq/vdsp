#pragma once

#include "vdsp/buffer.hpp"

#include <cstddef>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace vdsp::interp {

using vdsp::Sample;

enum class Padding { ZeroPad, ClampPad, ReflectPad, CircularPad };

// Generic resampling clock length-planning helpers
std::size_t calc_output_length(std::size_t inputLength, double ratio);
std::size_t calc_input_length(std::size_t outputs, double ratio);

template<Sample T> std::size_t calc_output_length(const Buffer<T> &ratios);

template<Sample T> std::size_t calc_input_length(const Buffer<T> &ratios, std::size_t outputs);

std::pair<std::size_t, std::vector<std::size_t>>
calc_output_length(std::size_t inputLength, double ratio, const std::vector<std::size_t> &indices);

template<Sample T>
std::pair<std::size_t, std::vector<std::size_t>>
calc_output_length(const Buffer<T> &ratios, const std::vector<std::size_t> &indices);

template<Sample T>
std::pair<std::size_t, std::vector<std::size_t>> calc_output_length(const PackedBuffer<T> &ratios);

template<Sample T>
Buffer<T> sinc(const Buffer<T> &x, double ratio, std::size_t taps, Padding padding = Padding::ZeroPad,
               std::optional<Backend> backend = std::nullopt);

template<Sample T>
Buffer<T> sinc(const Buffer<T> &x, const Buffer<T> &ratios, std::size_t taps,
               Padding padding = Padding::ZeroPad, std::optional<Backend> backend = std::nullopt);

template<Sample T>
Buffer<T> &sinc_into(Buffer<T> &dst, const Buffer<T> &x, double ratio, std::size_t taps,
                     Padding padding = Padding::ZeroPad, std::optional<Backend> backend = std::nullopt);

template<Sample T>
Buffer<T> &sinc_into(Buffer<T> &dst, const Buffer<T> &x, const Buffer<T> &ratios, std::size_t taps,
                     Padding padding = Padding::ZeroPad, std::optional<Backend> backend = std::nullopt);

template<Sample T>
PackedBuffer<T> sinc(const PackedBuffer<T> &x, double ratio, std::size_t taps,
                     Padding padding = Padding::ZeroPad, std::optional<Backend> backend = std::nullopt);

template<Sample T>
PackedBuffer<T> sinc(const PackedBuffer<T> &x, const Buffer<T> &ratios, std::size_t taps,
                     Padding padding = Padding::ZeroPad, std::optional<Backend> backend = std::nullopt);

template<Sample T>
PackedBuffer<T> &sinc_into(PackedBuffer<T> &dst, const PackedBuffer<T> &x, double ratio,
                           std::size_t taps, Padding padding = Padding::ZeroPad,
                           std::optional<Backend> backend = std::nullopt);

template<Sample T>
PackedBuffer<T> &sinc_into(PackedBuffer<T> &dst, const PackedBuffer<T> &x, const Buffer<T> &ratios,
                           std::size_t taps, Padding padding = Padding::ZeroPad,
                           std::optional<Backend> backend = std::nullopt);

template<Sample T>
PackedBuffer<T> sinc(const PackedBuffer<T> &x, const PackedBuffer<T> &ratios, std::size_t taps,
                     Padding padding = Padding::ZeroPad,
                     std::optional<Backend> backend = std::nullopt) {
    if (ratios.indices() != x.indices())
        throw std::invalid_argument("vdsp::interp: ratios indices must match x");
    return sinc(x, ratios.buffer(), taps, padding, backend);
}

template<Sample T>
PackedBuffer<T> &sinc_into(PackedBuffer<T> &dst, const PackedBuffer<T> &x,
                           const PackedBuffer<T> &ratios, std::size_t taps,
                           Padding padding = Padding::ZeroPad,
                           std::optional<Backend> backend = std::nullopt) {
    if (ratios.indices() != x.indices())
        throw std::invalid_argument("vdsp::interp: ratios indices must match x");
    return sinc_into(dst, x, ratios.buffer(), taps, padding, backend);
}

}  // namespace vdsp::interp
