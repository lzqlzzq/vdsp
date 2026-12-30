#pragma once

#include "vdsp/buffer.hpp"

#include <cstddef>
#include <optional>
#include <utility>
#include <vector>

namespace vdsp::interp {

// Kaiser-windowed sinc resampling (polyphase table for exact small rationals, degree-5 Farrow otherwise).
// - ratio and per-sample ratios express output samples per input sample (host-resident for buffers).
// - Batch calc_output_length overloads return (totalOutputSamples, outputSequenceStarts).
// - sinc allocates a new signal; sinc_into writes into a preallocated dst of matching layout.

enum class Padding { ZeroPad, ClampPad, ReflectPad, CircularPad };

// Single-sequence output length and required input prefix length queries.
std::size_t calc_output_length(std::size_t inputLength, double ratio);
std::size_t calc_input_length(std::size_t outputs, double ratio);

template<Sample T> std::size_t calc_output_length(const Buffer<T> &ratios);
template<Sample T> std::size_t calc_input_length(const Buffer<T> &ratios, std::size_t outputs);

// Multi-sequence packed output layout queries: return (totalOutputSamples, outputIndices).
std::pair<std::size_t, std::vector<std::size_t>>
calc_output_length(std::size_t inputLength, double ratio, const std::vector<std::size_t> &indices);

template<Sample T>
std::pair<std::size_t, std::vector<std::size_t>>
calc_output_length(const Buffer<T> &ratios, const std::vector<std::size_t> &indices);

template<Sample T>
std::pair<std::size_t, std::vector<std::size_t>> calc_output_length(const PackedBuffer<T> &ratios);

template<Signal S>
S sinc(const S &x, double ratio, std::size_t taps, Padding padding = Padding::ZeroPad,
       std::optional<Backend> backend = std::nullopt);

template<Signal S>
S &sinc_into(S &dst, const S &x, double ratio, std::size_t taps, Padding padding = Padding::ZeroPad,
             std::optional<Backend> backend = std::nullopt);

template<Signal S, CompatibleBuffer<S> C>
S sinc(const S &x, const C &ratios, std::size_t taps, Padding padding = Padding::ZeroPad,
       std::optional<Backend> backend = std::nullopt);

template<Signal S, CompatibleBuffer<S> C>
S &sinc_into(S &dst, const S &x, const C &ratios, std::size_t taps, Padding padding = Padding::ZeroPad,
             std::optional<Backend> backend = std::nullopt);

// Exact integer-factor output lengths.
std::size_t calc_decimate_output_length(std::size_t inputLength, std::size_t factor);
std::size_t calc_upsample_output_length(std::size_t inputLength, std::size_t factor);

std::pair<std::size_t, std::vector<std::size_t>>
calc_decimate_output_length(std::size_t inputLength, std::size_t factor,
                            const std::vector<std::size_t> &indices);

std::pair<std::size_t, std::vector<std::size_t>>
calc_upsample_output_length(std::size_t inputLength, std::size_t factor,
                            const std::vector<std::size_t> &indices);

// Two-point linear interpolation.
template<Signal S>
S linear(const S &x, double ratio, Padding padding = Padding::ZeroPad,
         std::optional<Backend> backend = std::nullopt);

template<Signal S>
S &linear_into(S &dst, const S &x, double ratio, Padding padding = Padding::ZeroPad,
               std::optional<Backend> backend = std::nullopt);

template<Signal S, CompatibleBuffer<S> C>
S linear(const S &x, const C &ratios, Padding padding = Padding::ZeroPad,
         std::optional<Backend> backend = std::nullopt);

template<Signal S, CompatibleBuffer<S> C>
S &linear_into(S &dst, const S &x, const C &ratios, Padding padding = Padding::ZeroPad,
               std::optional<Backend> backend = std::nullopt);

// Four-point Catmull-Rom interpolation (Keys a = -0.5).
template<Signal S>
S cubic(const S &x, double ratio, Padding padding = Padding::ZeroPad,
        std::optional<Backend> backend = std::nullopt);

template<Signal S>
S &cubic_into(S &dst, const S &x, double ratio, Padding padding = Padding::ZeroPad,
              std::optional<Backend> backend = std::nullopt);

template<Signal S, CompatibleBuffer<S> C>
S cubic(const S &x, const C &ratios, Padding padding = Padding::ZeroPad,
        std::optional<Backend> backend = std::nullopt);

template<Signal S, CompatibleBuffer<S> C>
S &cubic_into(S &dst, const S &x, const C &ratios, Padding padding = Padding::ZeroPad,
              std::optional<Backend> backend = std::nullopt);

// Integer-factor decimation with a symmetric anti-aliasing FIR.
template<Signal S>
S decimate(const S &x, std::size_t factor, std::size_t taps = 64,
           Padding padding = Padding::ZeroPad, std::optional<Backend> backend = std::nullopt);

template<Signal S>
S &decimate_into(S &dst, const S &x, std::size_t factor, std::size_t taps = 64,
                 Padding padding = Padding::ZeroPad,
                 std::optional<Backend> backend = std::nullopt);

// Integer-factor upsampling with a polyphase anti-imaging FIR.
template<Signal S>
S upsample(const S &x, std::size_t factor, std::size_t taps = 64,
           Padding padding = Padding::ZeroPad, std::optional<Backend> backend = std::nullopt);

template<Signal S>
S &upsample_into(S &dst, const S &x, std::size_t factor, std::size_t taps = 64,
                 Padding padding = Padding::ZeroPad,
                 std::optional<Backend> backend = std::nullopt);

}  // namespace vdsp::interp
