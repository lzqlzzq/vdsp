#pragma once

#include "vdsp/buffer.hpp"

#include <cstddef>
#include <optional>

namespace vdsp::fir {

// Blockwise time-varying linear-phase windowed-sinc FIR filters.
// - Cutoff buffers hold finite positive frequencies in Hz on the host, averaged per chunkSize.
// - highpass and bandstop require an odd tap count; lowpass and bandpass accept odd or even taps.
// - Functions ending in '_' write the result back into x and return x by reference.

enum class Window { Kaiser, Hann, Hamming, Blackman };
enum class Boundary { Causal, ZeroPad, ClampPad, ReflectPad, CircularPad };

template<Signal S, CompatibleBuffer<S> C>
S lowpass(const S &x, const C &cutOff, double sf, std::size_t taps, std::size_t chunkSize,
          Window window = Window::Kaiser, Boundary boundary = Boundary::Causal,
          std::optional<Backend> backend = std::nullopt);

template<Signal S, CompatibleBuffer<S> C>
S &lowpass_(S &x, const C &cutOff, double sf, std::size_t taps, std::size_t chunkSize,
            Window window = Window::Kaiser, Boundary boundary = Boundary::Causal,
            std::optional<Backend> backend = std::nullopt);

template<Signal S, CompatibleBuffer<S> C>
S highpass(const S &x, const C &cutOff, double sf, std::size_t taps, std::size_t chunkSize,
           Window window = Window::Kaiser, Boundary boundary = Boundary::Causal,
           std::optional<Backend> backend = std::nullopt);

template<Signal S, CompatibleBuffer<S> C>
S &highpass_(S &x, const C &cutOff, double sf, std::size_t taps, std::size_t chunkSize,
             Window window = Window::Kaiser, Boundary boundary = Boundary::Causal,
             std::optional<Backend> backend = std::nullopt);

template<Signal S, CompatibleBuffer<S> C1, CompatibleBuffer<S> C2>
S bandpass(const S &x, const C1 &lowCutOff, const C2 &highCutOff, double sf, std::size_t taps,
           std::size_t chunkSize, Window window = Window::Kaiser, Boundary boundary = Boundary::Causal,
           std::optional<Backend> backend = std::nullopt);

template<Signal S, CompatibleBuffer<S> C1, CompatibleBuffer<S> C2>
S &bandpass_(S &x, const C1 &lowCutOff, const C2 &highCutOff, double sf, std::size_t taps,
             std::size_t chunkSize, Window window = Window::Kaiser,
             Boundary boundary = Boundary::Causal, std::optional<Backend> backend = std::nullopt);

template<Signal S, CompatibleBuffer<S> C1, CompatibleBuffer<S> C2>
S bandstop(const S &x, const C1 &lowCutOff, const C2 &highCutOff, double sf, std::size_t taps,
           std::size_t chunkSize, Window window = Window::Kaiser, Boundary boundary = Boundary::Causal,
           std::optional<Backend> backend = std::nullopt);

template<Signal S, CompatibleBuffer<S> C1, CompatibleBuffer<S> C2>
S &bandstop_(S &x, const C1 &lowCutOff, const C2 &highCutOff, double sf, std::size_t taps,
             std::size_t chunkSize, Window window = Window::Kaiser,
             Boundary boundary = Boundary::Causal, std::optional<Backend> backend = std::nullopt);

}  // namespace vdsp::fir
