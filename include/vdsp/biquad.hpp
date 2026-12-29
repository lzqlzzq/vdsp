#pragma once

#include "vdsp/buffer.hpp"

#include <cstddef>
#include <optional>
#include <stdexcept>
#include <utility>

namespace vdsp::biquad {

using vdsp::Sample;

enum class Type { LowPass, HighPass };

template<Sample T>
Buffer<T> filter(const Buffer<T> &x, const Buffer<T> &cutOff, double sf, double Q,
                 std::size_t chunkSize, Type type, std::optional<Backend> backend = std::nullopt);

template<Sample T>
Buffer<T> &filter_(Buffer<T> &x, const Buffer<T> &cutOff, double sf, double Q, std::size_t chunkSize,
                   Type type, std::optional<Backend> backend = std::nullopt);

template<Sample T>
PackedBuffer<T> filter(const PackedBuffer<T> &x, const Buffer<T> &cutOff, double sf, double Q,
                       std::size_t chunkSize, Type type, std::optional<Backend> backend = std::nullopt);

template<Sample T>
PackedBuffer<T> &filter_(PackedBuffer<T> &x, const Buffer<T> &cutOff, double sf, double Q,
                         std::size_t chunkSize, Type type,
                         std::optional<Backend> backend = std::nullopt);

template<Sample T>
PackedBuffer<T> filter(const PackedBuffer<T> &x, const PackedBuffer<T> &cutOff, double sf, double Q,
                       std::size_t chunkSize, Type type,
                       std::optional<Backend> backend = std::nullopt) {
    if (cutOff.indices() != x.indices())
        throw std::invalid_argument("vdsp::biquad: cutOff indices must match x");
    return filter(x, cutOff.buffer(), sf, Q, chunkSize, type, backend);
}

template<Sample T>
PackedBuffer<T> &filter_(PackedBuffer<T> &x, const PackedBuffer<T> &cutOff, double sf, double Q,
                         std::size_t chunkSize, Type type,
                         std::optional<Backend> backend = std::nullopt) {
    if (cutOff.indices() != x.indices())
        throw std::invalid_argument("vdsp::biquad: cutOff indices must match x");
    return filter_(x, cutOff.buffer(), sf, Q, chunkSize, type, backend);
}

template<Sample T>
Buffer<T> lowpass(const Buffer<T> &x, const Buffer<T> &cutOff, double sf, double Q,
                  std::size_t chunkSize, std::optional<Backend> backend = std::nullopt) {
    return filter(x, cutOff, sf, Q, chunkSize, Type::LowPass, backend);
}

template<Sample T>
Buffer<T> &lowpass_(Buffer<T> &x, const Buffer<T> &cutOff, double sf, double Q, std::size_t chunkSize,
                    std::optional<Backend> backend = std::nullopt) {
    return filter_(x, cutOff, sf, Q, chunkSize, Type::LowPass, backend);
}

template<Sample T>
PackedBuffer<T> lowpass(const PackedBuffer<T> &x, const Buffer<T> &cutOff, double sf, double Q,
                        std::size_t chunkSize, std::optional<Backend> backend = std::nullopt) {
    return filter(x, cutOff, sf, Q, chunkSize, Type::LowPass, backend);
}

template<Sample T>
PackedBuffer<T> &lowpass_(PackedBuffer<T> &x, const Buffer<T> &cutOff, double sf, double Q,
                          std::size_t chunkSize, std::optional<Backend> backend = std::nullopt) {
    return filter_(x, cutOff, sf, Q, chunkSize, Type::LowPass, backend);
}

template<Sample T>
PackedBuffer<T> lowpass(const PackedBuffer<T> &x, const PackedBuffer<T> &cutOff, double sf, double Q,
                        std::size_t chunkSize, std::optional<Backend> backend = std::nullopt) {
    if (cutOff.indices() != x.indices())
        throw std::invalid_argument("vdsp::biquad: cutOff indices must match x");
    return lowpass(x, cutOff.buffer(), sf, Q, chunkSize, backend);
}

template<Sample T>
PackedBuffer<T> &lowpass_(PackedBuffer<T> &x, const PackedBuffer<T> &cutOff, double sf, double Q,
                          std::size_t chunkSize, std::optional<Backend> backend = std::nullopt) {
    if (cutOff.indices() != x.indices())
        throw std::invalid_argument("vdsp::biquad: cutOff indices must match x");
    return lowpass_(x, cutOff.buffer(), sf, Q, chunkSize, backend);
}

template<Sample T>
Buffer<T> highpass(const Buffer<T> &x, const Buffer<T> &cutOff, double sf, double Q,
                   std::size_t chunkSize, std::optional<Backend> backend = std::nullopt) {
    return filter(x, cutOff, sf, Q, chunkSize, Type::HighPass, backend);
}

template<Sample T>
Buffer<T> &highpass_(Buffer<T> &x, const Buffer<T> &cutOff, double sf, double Q, std::size_t chunkSize,
                     std::optional<Backend> backend = std::nullopt) {
    return filter_(x, cutOff, sf, Q, chunkSize, Type::HighPass, backend);
}

template<Sample T>
PackedBuffer<T> highpass(const PackedBuffer<T> &x, const Buffer<T> &cutOff, double sf, double Q,
                         std::size_t chunkSize, std::optional<Backend> backend = std::nullopt) {
    return filter(x, cutOff, sf, Q, chunkSize, Type::HighPass, backend);
}

template<Sample T>
PackedBuffer<T> &highpass_(PackedBuffer<T> &x, const Buffer<T> &cutOff, double sf, double Q,
                           std::size_t chunkSize, std::optional<Backend> backend = std::nullopt) {
    return filter_(x, cutOff, sf, Q, chunkSize, Type::HighPass, backend);
}

template<Sample T>
PackedBuffer<T> highpass(const PackedBuffer<T> &x, const PackedBuffer<T> &cutOff, double sf, double Q,
                         std::size_t chunkSize, std::optional<Backend> backend = std::nullopt) {
    if (cutOff.indices() != x.indices())
        throw std::invalid_argument("vdsp::biquad: cutOff indices must match x");
    return highpass(x, cutOff.buffer(), sf, Q, chunkSize, backend);
}

template<Sample T>
PackedBuffer<T> &highpass_(PackedBuffer<T> &x, const PackedBuffer<T> &cutOff, double sf, double Q,
                           std::size_t chunkSize, std::optional<Backend> backend = std::nullopt) {
    if (cutOff.indices() != x.indices())
        throw std::invalid_argument("vdsp::biquad: cutOff indices must match x");
    return highpass_(x, cutOff.buffer(), sf, Q, chunkSize, backend);
}

}  // namespace vdsp::biquad
