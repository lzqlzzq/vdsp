#pragma once

#include "vdsp/buffer.hpp"

#include <cstddef>
#include <stdexcept>
#include <optional>
#include <type_traits>
#include <utility>

namespace vdsp::fir {

using vdsp::Sample;

enum class Window { Kaiser, Hann, Hamming, Blackman };

// All Boundary modes preserve sequence length (same-mode N -> N):
// Causal: zero-state causal filter (delay = 0, x[m] = 0 for m < 0).
// ZeroPad / ClampPad / ReflectPad / CircularPad: centered linear-phase filter
// (delay = floor((taps - 1) / 2)) with per-sequence two-sided boundary extension.
enum class Boundary { Causal, ZeroPad, ClampPad, ReflectPad, CircularPad };

namespace detail {
enum class Response { Low, High, Pass, Stop };

template<Sample T>
Buffer<T> apply(const Buffer<T> &x, const Buffer<T> &low, const Buffer<T> *high, double sf,
                std::size_t taps, std::size_t chunkSize, Window window, Boundary boundary,
                std::optional<Backend> backend, Response response, std::span<const std::size_t> indices,
                Buffer<T> *dst);
}  // namespace detail

template<Sample T>
Buffer<T> lowpass(const Buffer<T> &x, const Buffer<T> &cutOff, double sf, std::size_t taps,
                  std::size_t chunkSize, Window window = Window::Kaiser,
                  Boundary boundary = Boundary::Causal, std::optional<Backend> backend = std::nullopt) {
    return detail::apply<T>(x, cutOff, nullptr, sf, taps, chunkSize, window, boundary, backend,
                            detail::Response::Low, {}, nullptr);
}

template<Sample T>
Buffer<T> &lowpass_(Buffer<T> &x, const Buffer<T> &cutOff, double sf, std::size_t taps,
                    std::size_t chunkSize, Window window = Window::Kaiser,
                    Boundary boundary = Boundary::Causal,
                    std::optional<Backend> backend = std::nullopt) {
    detail::apply<T>(x, cutOff, nullptr, sf, taps, chunkSize, window, boundary, backend,
                     detail::Response::Low, {}, &x);
    return x;
}

template<Sample T>
PackedBuffer<T> lowpass(const PackedBuffer<T> &x, const Buffer<T> &cutOff, double sf, std::size_t taps,
                        std::size_t chunkSize, Window window = Window::Kaiser,
                        Boundary boundary = Boundary::Causal,
                        std::optional<Backend> backend = std::nullopt) {
    return PackedBuffer<T>(detail::apply<T>(x.buffer(), cutOff, nullptr, sf, taps, chunkSize, window,
                                            boundary, backend, detail::Response::Low, x.indices(),
                                            nullptr),
                           x.indices());
}

template<Sample T>
PackedBuffer<T> &lowpass_(PackedBuffer<T> &x, const Buffer<T> &cutOff, double sf, std::size_t taps,
                          std::size_t chunkSize, Window window = Window::Kaiser,
                          Boundary boundary = Boundary::Causal,
                          std::optional<Backend> backend = std::nullopt) {
    detail::apply<T>(x.buffer(), cutOff, nullptr, sf, taps, chunkSize, window, boundary, backend,
                     detail::Response::Low, x.indices(), &x.buffer());
    return x;
}

template<Sample T>
PackedBuffer<T> lowpass(const PackedBuffer<T> &x, const PackedBuffer<T> &cutOff, double sf,
                        std::size_t taps, std::size_t chunkSize, Window window = Window::Kaiser,
                        Boundary boundary = Boundary::Causal,
                        std::optional<Backend> backend = std::nullopt) {
    if (cutOff.indices() != x.indices())
        throw std::invalid_argument("vdsp::fir: cutOff indices must match x");
    return lowpass(x, cutOff.buffer(), sf, taps, chunkSize, window, boundary, backend);
}

template<Sample T>
PackedBuffer<T> &lowpass_(PackedBuffer<T> &x, const PackedBuffer<T> &cutOff, double sf,
                          std::size_t taps, std::size_t chunkSize, Window window = Window::Kaiser,
                          Boundary boundary = Boundary::Causal,
                          std::optional<Backend> backend = std::nullopt) {
    if (cutOff.indices() != x.indices())
        throw std::invalid_argument("vdsp::fir: cutOff indices must match x");
    return lowpass_(x, cutOff.buffer(), sf, taps, chunkSize, window, boundary, backend);
}

template<Sample T>
Buffer<T> highpass(const Buffer<T> &x, const Buffer<T> &cutOff, double sf, std::size_t taps,
                   std::size_t chunkSize, Window window = Window::Kaiser,
                   Boundary boundary = Boundary::Causal,
                   std::optional<Backend> backend = std::nullopt) {
    return detail::apply<T>(x, cutOff, nullptr, sf, taps, chunkSize, window, boundary, backend,
                            detail::Response::High, {}, nullptr);
}

template<Sample T>
Buffer<T> &highpass_(Buffer<T> &x, const Buffer<T> &cutOff, double sf, std::size_t taps,
                     std::size_t chunkSize, Window window = Window::Kaiser,
                     Boundary boundary = Boundary::Causal,
                     std::optional<Backend> backend = std::nullopt) {
    detail::apply<T>(x, cutOff, nullptr, sf, taps, chunkSize, window, boundary, backend,
                     detail::Response::High, {}, &x);
    return x;
}

template<Sample T>
PackedBuffer<T> highpass(const PackedBuffer<T> &x, const Buffer<T> &cutOff, double sf, std::size_t taps,
                         std::size_t chunkSize, Window window = Window::Kaiser,
                         Boundary boundary = Boundary::Causal,
                         std::optional<Backend> backend = std::nullopt) {
    return PackedBuffer<T>(detail::apply<T>(x.buffer(), cutOff, nullptr, sf, taps, chunkSize, window,
                                            boundary, backend, detail::Response::High, x.indices(),
                                            nullptr),
                           x.indices());
}

template<Sample T>
PackedBuffer<T> &highpass_(PackedBuffer<T> &x, const Buffer<T> &cutOff, double sf, std::size_t taps,
                           std::size_t chunkSize, Window window = Window::Kaiser,
                           Boundary boundary = Boundary::Causal,
                           std::optional<Backend> backend = std::nullopt) {
    detail::apply<T>(x.buffer(), cutOff, nullptr, sf, taps, chunkSize, window, boundary, backend,
                     detail::Response::High, x.indices(), &x.buffer());
    return x;
}

template<Sample T>
PackedBuffer<T> highpass(const PackedBuffer<T> &x, const PackedBuffer<T> &cutOff, double sf,
                         std::size_t taps, std::size_t chunkSize, Window window = Window::Kaiser,
                         Boundary boundary = Boundary::Causal,
                         std::optional<Backend> backend = std::nullopt) {
    if (cutOff.indices() != x.indices())
        throw std::invalid_argument("vdsp::fir: cutOff indices must match x");
    return highpass(x, cutOff.buffer(), sf, taps, chunkSize, window, boundary, backend);
}

template<Sample T>
PackedBuffer<T> &highpass_(PackedBuffer<T> &x, const PackedBuffer<T> &cutOff, double sf,
                           std::size_t taps, std::size_t chunkSize, Window window = Window::Kaiser,
                           Boundary boundary = Boundary::Causal,
                           std::optional<Backend> backend = std::nullopt) {
    if (cutOff.indices() != x.indices())
        throw std::invalid_argument("vdsp::fir: cutOff indices must match x");
    return highpass_(x, cutOff.buffer(), sf, taps, chunkSize, window, boundary, backend);
}

template<Sample T>
Buffer<T> bandpass(const Buffer<T> &x, const Buffer<T> &lowCutOff, const Buffer<T> &highCutOff,
                   double sf, std::size_t taps, std::size_t chunkSize, Window window = Window::Kaiser,
                   Boundary boundary = Boundary::Causal,
                   std::optional<Backend> backend = std::nullopt) {
    return detail::apply<T>(x, lowCutOff, &highCutOff, sf, taps, chunkSize, window, boundary, backend,
                            detail::Response::Pass, {}, nullptr);
}

template<Sample T>
Buffer<T> &bandpass_(Buffer<T> &x, const Buffer<T> &lowCutOff, const Buffer<T> &highCutOff, double sf,
                     std::size_t taps, std::size_t chunkSize, Window window = Window::Kaiser,
                     Boundary boundary = Boundary::Causal,
                     std::optional<Backend> backend = std::nullopt) {
    detail::apply<T>(x, lowCutOff, &highCutOff, sf, taps, chunkSize, window, boundary, backend,
                     detail::Response::Pass, {}, &x);
    return x;
}

template<Sample T>
PackedBuffer<T>
bandpass(const PackedBuffer<T> &x, const Buffer<T> &lowCutOff, const Buffer<T> &highCutOff, double sf,
         std::size_t taps, std::size_t chunkSize, Window window = Window::Kaiser,
         Boundary boundary = Boundary::Causal, std::optional<Backend> backend = std::nullopt) {
    return PackedBuffer<T>(detail::apply<T>(x.buffer(), lowCutOff, &highCutOff, sf, taps, chunkSize,
                                            window, boundary, backend, detail::Response::Pass,
                                            x.indices(), nullptr),
                           x.indices());
}

template<Sample T>
PackedBuffer<T> &bandpass_(PackedBuffer<T> &x, const Buffer<T> &lowCutOff, const Buffer<T> &highCutOff,
                           double sf, std::size_t taps, std::size_t chunkSize,
                           Window window = Window::Kaiser, Boundary boundary = Boundary::Causal,
                           std::optional<Backend> backend = std::nullopt) {
    detail::apply<T>(x.buffer(), lowCutOff, &highCutOff, sf, taps, chunkSize, window, boundary, backend,
                     detail::Response::Pass, x.indices(), &x.buffer());
    return x;
}

template<Sample T>
PackedBuffer<T>
bandpass(const PackedBuffer<T> &x, const Buffer<T> &lowCutOff, const PackedBuffer<T> &highCutOff,
         double sf, std::size_t taps, std::size_t chunkSize, Window window = Window::Kaiser,
         Boundary boundary = Boundary::Causal, std::optional<Backend> backend = std::nullopt) {
    if (highCutOff.indices() != x.indices())
        throw std::invalid_argument("vdsp::fir: highCutOff indices must match x");
    return bandpass(x, lowCutOff, highCutOff.buffer(), sf, taps, chunkSize, window, boundary, backend);
}

template<Sample T>
PackedBuffer<T> &
bandpass_(PackedBuffer<T> &x, const Buffer<T> &lowCutOff, const PackedBuffer<T> &highCutOff, double sf,
          std::size_t taps, std::size_t chunkSize, Window window = Window::Kaiser,
          Boundary boundary = Boundary::Causal, std::optional<Backend> backend = std::nullopt) {
    if (highCutOff.indices() != x.indices())
        throw std::invalid_argument("vdsp::fir: highCutOff indices must match x");
    return bandpass_(x, lowCutOff, highCutOff.buffer(), sf, taps, chunkSize, window, boundary, backend);
}

template<Sample T>
PackedBuffer<T>
bandpass(const PackedBuffer<T> &x, const PackedBuffer<T> &lowCutOff, const Buffer<T> &highCutOff,
         double sf, std::size_t taps, std::size_t chunkSize, Window window = Window::Kaiser,
         Boundary boundary = Boundary::Causal, std::optional<Backend> backend = std::nullopt) {
    if (lowCutOff.indices() != x.indices())
        throw std::invalid_argument("vdsp::fir: lowCutOff indices must match x");
    return bandpass(x, lowCutOff.buffer(), highCutOff, sf, taps, chunkSize, window, boundary, backend);
}

template<Sample T>
PackedBuffer<T> &
bandpass_(PackedBuffer<T> &x, const PackedBuffer<T> &lowCutOff, const Buffer<T> &highCutOff, double sf,
          std::size_t taps, std::size_t chunkSize, Window window = Window::Kaiser,
          Boundary boundary = Boundary::Causal, std::optional<Backend> backend = std::nullopt) {
    if (lowCutOff.indices() != x.indices())
        throw std::invalid_argument("vdsp::fir: lowCutOff indices must match x");
    return bandpass_(x, lowCutOff.buffer(), highCutOff, sf, taps, chunkSize, window, boundary, backend);
}

template<Sample T>
PackedBuffer<T>
bandpass(const PackedBuffer<T> &x, const PackedBuffer<T> &lowCutOff, const PackedBuffer<T> &highCutOff,
         double sf, std::size_t taps, std::size_t chunkSize, Window window = Window::Kaiser,
         Boundary boundary = Boundary::Causal, std::optional<Backend> backend = std::nullopt) {
    if (lowCutOff.indices() != x.indices())
        throw std::invalid_argument("vdsp::fir: lowCutOff indices must match x");
    if (highCutOff.indices() != x.indices())
        throw std::invalid_argument("vdsp::fir: highCutOff indices must match x");
    return bandpass(x, lowCutOff.buffer(), highCutOff.buffer(), sf, taps, chunkSize, window, boundary,
                    backend);
}

template<Sample T>
PackedBuffer<T> &
bandpass_(PackedBuffer<T> &x, const PackedBuffer<T> &lowCutOff, const PackedBuffer<T> &highCutOff,
          double sf, std::size_t taps, std::size_t chunkSize, Window window = Window::Kaiser,
          Boundary boundary = Boundary::Causal, std::optional<Backend> backend = std::nullopt) {
    if (lowCutOff.indices() != x.indices())
        throw std::invalid_argument("vdsp::fir: lowCutOff indices must match x");
    if (highCutOff.indices() != x.indices())
        throw std::invalid_argument("vdsp::fir: highCutOff indices must match x");
    return bandpass_(x, lowCutOff.buffer(), highCutOff.buffer(), sf, taps, chunkSize, window, boundary,
                     backend);
}

template<Sample T>
Buffer<T> bandstop(const Buffer<T> &x, const Buffer<T> &lowCutOff, const Buffer<T> &highCutOff,
                   double sf, std::size_t taps, std::size_t chunkSize, Window window = Window::Kaiser,
                   Boundary boundary = Boundary::Causal,
                   std::optional<Backend> backend = std::nullopt) {
    return detail::apply<T>(x, lowCutOff, &highCutOff, sf, taps, chunkSize, window, boundary, backend,
                            detail::Response::Stop, {}, nullptr);
}

template<Sample T>
Buffer<T> &bandstop_(Buffer<T> &x, const Buffer<T> &lowCutOff, const Buffer<T> &highCutOff, double sf,
                     std::size_t taps, std::size_t chunkSize, Window window = Window::Kaiser,
                     Boundary boundary = Boundary::Causal,
                     std::optional<Backend> backend = std::nullopt) {
    detail::apply<T>(x, lowCutOff, &highCutOff, sf, taps, chunkSize, window, boundary, backend,
                     detail::Response::Stop, {}, &x);
    return x;
}

template<Sample T>
PackedBuffer<T>
bandstop(const PackedBuffer<T> &x, const Buffer<T> &lowCutOff, const Buffer<T> &highCutOff, double sf,
         std::size_t taps, std::size_t chunkSize, Window window = Window::Kaiser,
         Boundary boundary = Boundary::Causal, std::optional<Backend> backend = std::nullopt) {
    return PackedBuffer<T>(detail::apply<T>(x.buffer(), lowCutOff, &highCutOff, sf, taps, chunkSize,
                                            window, boundary, backend, detail::Response::Stop,
                                            x.indices(), nullptr),
                           x.indices());
}

template<Sample T>
PackedBuffer<T> &bandstop_(PackedBuffer<T> &x, const Buffer<T> &lowCutOff, const Buffer<T> &highCutOff,
                           double sf, std::size_t taps, std::size_t chunkSize,
                           Window window = Window::Kaiser, Boundary boundary = Boundary::Causal,
                           std::optional<Backend> backend = std::nullopt) {
    detail::apply<T>(x.buffer(), lowCutOff, &highCutOff, sf, taps, chunkSize, window, boundary, backend,
                     detail::Response::Stop, x.indices(), &x.buffer());
    return x;
}

template<Sample T>
PackedBuffer<T>
bandstop(const PackedBuffer<T> &x, const Buffer<T> &lowCutOff, const PackedBuffer<T> &highCutOff,
         double sf, std::size_t taps, std::size_t chunkSize, Window window = Window::Kaiser,
         Boundary boundary = Boundary::Causal, std::optional<Backend> backend = std::nullopt) {
    if (highCutOff.indices() != x.indices())
        throw std::invalid_argument("vdsp::fir: highCutOff indices must match x");
    return bandstop(x, lowCutOff, highCutOff.buffer(), sf, taps, chunkSize, window, boundary, backend);
}

template<Sample T>
PackedBuffer<T> &
bandstop_(PackedBuffer<T> &x, const Buffer<T> &lowCutOff, const PackedBuffer<T> &highCutOff, double sf,
          std::size_t taps, std::size_t chunkSize, Window window = Window::Kaiser,
          Boundary boundary = Boundary::Causal, std::optional<Backend> backend = std::nullopt) {
    if (highCutOff.indices() != x.indices())
        throw std::invalid_argument("vdsp::fir: highCutOff indices must match x");
    return bandstop_(x, lowCutOff, highCutOff.buffer(), sf, taps, chunkSize, window, boundary, backend);
}

template<Sample T>
PackedBuffer<T>
bandstop(const PackedBuffer<T> &x, const PackedBuffer<T> &lowCutOff, const Buffer<T> &highCutOff,
         double sf, std::size_t taps, std::size_t chunkSize, Window window = Window::Kaiser,
         Boundary boundary = Boundary::Causal, std::optional<Backend> backend = std::nullopt) {
    if (lowCutOff.indices() != x.indices())
        throw std::invalid_argument("vdsp::fir: lowCutOff indices must match x");
    return bandstop(x, lowCutOff.buffer(), highCutOff, sf, taps, chunkSize, window, boundary, backend);
}

template<Sample T>
PackedBuffer<T> &
bandstop_(PackedBuffer<T> &x, const PackedBuffer<T> &lowCutOff, const Buffer<T> &highCutOff, double sf,
          std::size_t taps, std::size_t chunkSize, Window window = Window::Kaiser,
          Boundary boundary = Boundary::Causal, std::optional<Backend> backend = std::nullopt) {
    if (lowCutOff.indices() != x.indices())
        throw std::invalid_argument("vdsp::fir: lowCutOff indices must match x");
    return bandstop_(x, lowCutOff.buffer(), highCutOff, sf, taps, chunkSize, window, boundary, backend);
}

template<Sample T>
PackedBuffer<T>
bandstop(const PackedBuffer<T> &x, const PackedBuffer<T> &lowCutOff, const PackedBuffer<T> &highCutOff,
         double sf, std::size_t taps, std::size_t chunkSize, Window window = Window::Kaiser,
         Boundary boundary = Boundary::Causal, std::optional<Backend> backend = std::nullopt) {
    if (lowCutOff.indices() != x.indices())
        throw std::invalid_argument("vdsp::fir: lowCutOff indices must match x");
    if (highCutOff.indices() != x.indices())
        throw std::invalid_argument("vdsp::fir: highCutOff indices must match x");
    return bandstop(x, lowCutOff.buffer(), highCutOff.buffer(), sf, taps, chunkSize, window, boundary,
                    backend);
}

template<Sample T>
PackedBuffer<T> &
bandstop_(PackedBuffer<T> &x, const PackedBuffer<T> &lowCutOff, const PackedBuffer<T> &highCutOff,
          double sf, std::size_t taps, std::size_t chunkSize, Window window = Window::Kaiser,
          Boundary boundary = Boundary::Causal, std::optional<Backend> backend = std::nullopt) {
    if (lowCutOff.indices() != x.indices())
        throw std::invalid_argument("vdsp::fir: lowCutOff indices must match x");
    if (highCutOff.indices() != x.indices())
        throw std::invalid_argument("vdsp::fir: highCutOff indices must match x");
    return bandstop_(x, lowCutOff.buffer(), highCutOff.buffer(), sf, taps, chunkSize, window, boundary,
                     backend);
}

}  // namespace vdsp::fir
