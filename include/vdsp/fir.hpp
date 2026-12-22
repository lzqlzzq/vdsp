#pragma once

#include "vdsp/backend.hpp"

#include <concepts>
#include <cstddef>
#include <vector>
#include <HalideBuffer.h>

namespace vdsp::fir {

template<typename T>
concept Sample = std::same_as<T, float> || std::same_as<T, double>;

enum class Window { Kaiser, Hann, Hamming, Blackman };

// Causal: zero-state causal filter (delay = 0, x[m] = 0 for m < 0).
// ZeroPad / ClampPad / ReflectPad / CircularPad: centered linear-phase filter
// (delay = (taps - 1) / 2) with the selected two-sided sequence extension.
enum class Boundary { Causal, ZeroPad, ClampPad, ReflectPad, CircularPad };

// Blockwise time-varying windowed-sinc 1D FIR filters.
// x and cutoff buffer(s): nonempty, contiguous, zero-based 1D buffers of equal
// length in [1, INT32_MAX]. Cutoffs are host-resident finite positive Hz values
// (0 < lowCutOff(n) < highCutOff(n) for bandpass/bandstop). sf: finite Hz > 0 with sf * 0.5 > 0.
// taps: [3, 16384] (odd required for highpass and bandstop).
// chunkSize: [1, INT32_MAX]. Kaiser uses beta = clamp(0.15 * taps - 0.5, 3, 14.5).
// CPU x must have a current host copy; GPU x must reside on backend (float only).
// Outputs keep x.length() and stay on backend without implicit transfers.
// In-place (_) writes x's original allocation (cutoffs may overlap x).
template<Sample T>
Halide::Runtime::Buffer<T> lowpass(
    const Halide::Runtime::Buffer<T> &x,
    const Halide::Runtime::Buffer<T> &cutOff,
    double sf,
    std::size_t taps,
    std::size_t chunkSize,
    Window window = Window::Kaiser,
    Boundary boundary = Boundary::Causal,
    Backend backend = Backend::Cpu);

template<Sample T>
Halide::Runtime::Buffer<T> &lowpass_(
    Halide::Runtime::Buffer<T> &x,
    const Halide::Runtime::Buffer<T> &cutOff,
    double sf,
    std::size_t taps,
    std::size_t chunkSize,
    Window window = Window::Kaiser,
    Boundary boundary = Boundary::Causal,
    Backend backend = Backend::Cpu);

template<Sample T>
Halide::Runtime::Buffer<T> highpass(
    const Halide::Runtime::Buffer<T> &x,
    const Halide::Runtime::Buffer<T> &cutOff,
    double sf,
    std::size_t taps,
    std::size_t chunkSize,
    Window window = Window::Kaiser,
    Boundary boundary = Boundary::Causal,
    Backend backend = Backend::Cpu);

template<Sample T>
Halide::Runtime::Buffer<T> &highpass_(
    Halide::Runtime::Buffer<T> &x,
    const Halide::Runtime::Buffer<T> &cutOff,
    double sf,
    std::size_t taps,
    std::size_t chunkSize,
    Window window = Window::Kaiser,
    Boundary boundary = Boundary::Causal,
    Backend backend = Backend::Cpu);

template<Sample T>
Halide::Runtime::Buffer<T> bandpass(
    const Halide::Runtime::Buffer<T> &x,
    const Halide::Runtime::Buffer<T> &lowCutOff,
    const Halide::Runtime::Buffer<T> &highCutOff,
    double sf,
    std::size_t taps,
    std::size_t chunkSize,
    Window window = Window::Kaiser,
    Boundary boundary = Boundary::Causal,
    Backend backend = Backend::Cpu);

template<Sample T>
Halide::Runtime::Buffer<T> &bandpass_(
    Halide::Runtime::Buffer<T> &x,
    const Halide::Runtime::Buffer<T> &lowCutOff,
    const Halide::Runtime::Buffer<T> &highCutOff,
    double sf,
    std::size_t taps,
    std::size_t chunkSize,
    Window window = Window::Kaiser,
    Boundary boundary = Boundary::Causal,
    Backend backend = Backend::Cpu);

template<Sample T>
Halide::Runtime::Buffer<T> bandstop(
    const Halide::Runtime::Buffer<T> &x,
    const Halide::Runtime::Buffer<T> &lowCutOff,
    const Halide::Runtime::Buffer<T> &highCutOff,
    double sf,
    std::size_t taps,
    std::size_t chunkSize,
    Window window = Window::Kaiser,
    Boundary boundary = Boundary::Causal,
    Backend backend = Backend::Cpu);

template<Sample T>
Halide::Runtime::Buffer<T> &bandstop_(
    Halide::Runtime::Buffer<T> &x,
    const Halide::Runtime::Buffer<T> &lowCutOff,
    const Halide::Runtime::Buffer<T> &highCutOff,
    double sf,
    std::size_t taps,
    std::size_t chunkSize,
    Window window = Window::Kaiser,
    Boundary boundary = Boundary::Causal,
    Backend backend = Backend::Cpu);

// Packed varlen entry points. Global chunk grid floor(n / chunkSize) splits at
// internal sequence starts into pieces with independent geometric-mean cutoffs;
// boundary extension isolates each sequence [indices[b], end_b).
template<Sample T>
Halide::Runtime::Buffer<T> lowpass_varlen(
    const Halide::Runtime::Buffer<T> &x,
    const Halide::Runtime::Buffer<T> &cutOff,
    double sf,
    std::size_t taps,
    std::size_t chunkSize,
    Window window,
    Boundary boundary,
    const std::vector<std::size_t> &indices,
    Backend backend = Backend::Cpu);

template<Sample T>
Halide::Runtime::Buffer<T> lowpass_varlen(
    const Halide::Runtime::Buffer<T> &x,
    const Halide::Runtime::Buffer<T> &cutOff,
    double sf,
    std::size_t taps,
    std::size_t chunkSize,
    const std::vector<std::size_t> &indices,
    Backend backend = Backend::Cpu);

template<Sample T>
Halide::Runtime::Buffer<T> &lowpass_varlen_(
    Halide::Runtime::Buffer<T> &x,
    const Halide::Runtime::Buffer<T> &cutOff,
    double sf,
    std::size_t taps,
    std::size_t chunkSize,
    Window window,
    Boundary boundary,
    const std::vector<std::size_t> &indices,
    Backend backend = Backend::Cpu);

template<Sample T>
Halide::Runtime::Buffer<T> &lowpass_varlen_(
    Halide::Runtime::Buffer<T> &x,
    const Halide::Runtime::Buffer<T> &cutOff,
    double sf,
    std::size_t taps,
    std::size_t chunkSize,
    const std::vector<std::size_t> &indices,
    Backend backend = Backend::Cpu);

template<Sample T>
Halide::Runtime::Buffer<T> highpass_varlen(
    const Halide::Runtime::Buffer<T> &x,
    const Halide::Runtime::Buffer<T> &cutOff,
    double sf,
    std::size_t taps,
    std::size_t chunkSize,
    Window window,
    Boundary boundary,
    const std::vector<std::size_t> &indices,
    Backend backend = Backend::Cpu);

template<Sample T>
Halide::Runtime::Buffer<T> highpass_varlen(
    const Halide::Runtime::Buffer<T> &x,
    const Halide::Runtime::Buffer<T> &cutOff,
    double sf,
    std::size_t taps,
    std::size_t chunkSize,
    const std::vector<std::size_t> &indices,
    Backend backend = Backend::Cpu);

template<Sample T>
Halide::Runtime::Buffer<T> &highpass_varlen_(
    Halide::Runtime::Buffer<T> &x,
    const Halide::Runtime::Buffer<T> &cutOff,
    double sf,
    std::size_t taps,
    std::size_t chunkSize,
    Window window,
    Boundary boundary,
    const std::vector<std::size_t> &indices,
    Backend backend = Backend::Cpu);

template<Sample T>
Halide::Runtime::Buffer<T> &highpass_varlen_(
    Halide::Runtime::Buffer<T> &x,
    const Halide::Runtime::Buffer<T> &cutOff,
    double sf,
    std::size_t taps,
    std::size_t chunkSize,
    const std::vector<std::size_t> &indices,
    Backend backend = Backend::Cpu);

template<Sample T>
Halide::Runtime::Buffer<T> bandpass_varlen(
    const Halide::Runtime::Buffer<T> &x,
    const Halide::Runtime::Buffer<T> &lowCutOff,
    const Halide::Runtime::Buffer<T> &highCutOff,
    double sf,
    std::size_t taps,
    std::size_t chunkSize,
    Window window,
    Boundary boundary,
    const std::vector<std::size_t> &indices,
    Backend backend = Backend::Cpu);

template<Sample T>
Halide::Runtime::Buffer<T> bandpass_varlen(
    const Halide::Runtime::Buffer<T> &x,
    const Halide::Runtime::Buffer<T> &lowCutOff,
    const Halide::Runtime::Buffer<T> &highCutOff,
    double sf,
    std::size_t taps,
    std::size_t chunkSize,
    const std::vector<std::size_t> &indices,
    Backend backend = Backend::Cpu);

template<Sample T>
Halide::Runtime::Buffer<T> &bandpass_varlen_(
    Halide::Runtime::Buffer<T> &x,
    const Halide::Runtime::Buffer<T> &lowCutOff,
    const Halide::Runtime::Buffer<T> &highCutOff,
    double sf,
    std::size_t taps,
    std::size_t chunkSize,
    Window window,
    Boundary boundary,
    const std::vector<std::size_t> &indices,
    Backend backend = Backend::Cpu);

template<Sample T>
Halide::Runtime::Buffer<T> &bandpass_varlen_(
    Halide::Runtime::Buffer<T> &x,
    const Halide::Runtime::Buffer<T> &lowCutOff,
    const Halide::Runtime::Buffer<T> &highCutOff,
    double sf,
    std::size_t taps,
    std::size_t chunkSize,
    const std::vector<std::size_t> &indices,
    Backend backend = Backend::Cpu);

template<Sample T>
Halide::Runtime::Buffer<T> bandstop_varlen(
    const Halide::Runtime::Buffer<T> &x,
    const Halide::Runtime::Buffer<T> &lowCutOff,
    const Halide::Runtime::Buffer<T> &highCutOff,
    double sf,
    std::size_t taps,
    std::size_t chunkSize,
    Window window,
    Boundary boundary,
    const std::vector<std::size_t> &indices,
    Backend backend = Backend::Cpu);

template<Sample T>
Halide::Runtime::Buffer<T> bandstop_varlen(
    const Halide::Runtime::Buffer<T> &x,
    const Halide::Runtime::Buffer<T> &lowCutOff,
    const Halide::Runtime::Buffer<T> &highCutOff,
    double sf,
    std::size_t taps,
    std::size_t chunkSize,
    const std::vector<std::size_t> &indices,
    Backend backend = Backend::Cpu);

template<Sample T>
Halide::Runtime::Buffer<T> &bandstop_varlen_(
    Halide::Runtime::Buffer<T> &x,
    const Halide::Runtime::Buffer<T> &lowCutOff,
    const Halide::Runtime::Buffer<T> &highCutOff,
    double sf,
    std::size_t taps,
    std::size_t chunkSize,
    Window window,
    Boundary boundary,
    const std::vector<std::size_t> &indices,
    Backend backend = Backend::Cpu);

template<Sample T>
Halide::Runtime::Buffer<T> &bandstop_varlen_(
    Halide::Runtime::Buffer<T> &x,
    const Halide::Runtime::Buffer<T> &lowCutOff,
    const Halide::Runtime::Buffer<T> &highCutOff,
    double sf,
    std::size_t taps,
    std::size_t chunkSize,
    const std::vector<std::size_t> &indices,
    Backend backend = Backend::Cpu);

}  // namespace vdsp::fir
