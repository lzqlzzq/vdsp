#pragma once

#include "vdsp/buffer.hpp"

#include <cstddef>
#include <optional>

namespace vdsp::biquad {

// Blockwise RBJ biquad filters with per-chunk geometric-mean cutoff frequencies (Hz).
// - cutOff must reside on the host with the same length (and packed indices, if packed) as x.
// - Functions ending in '_' update x in place and return x by reference.
// - Omit backend to infer execution from x; pass Backend explicitly to override.

enum class Type { LowPass, HighPass };

template<Signal S, CompatibleBuffer<S> C>
S filter(const S &x, const C &cutOff, double sf, double Q, std::size_t chunkSize, Type type,
         std::optional<Backend> backend = std::nullopt);

template<Signal S, CompatibleBuffer<S> C>
S &filter_(S &x, const C &cutOff, double sf, double Q, std::size_t chunkSize, Type type,
           std::optional<Backend> backend = std::nullopt);

template<Signal S, CompatibleBuffer<S> C>
S lowpass(const S &x, const C &cutOff, double sf, double Q, std::size_t chunkSize,
          std::optional<Backend> backend = std::nullopt);

template<Signal S, CompatibleBuffer<S> C>
S &lowpass_(S &x, const C &cutOff, double sf, double Q, std::size_t chunkSize,
            std::optional<Backend> backend = std::nullopt);

template<Signal S, CompatibleBuffer<S> C>
S highpass(const S &x, const C &cutOff, double sf, double Q, std::size_t chunkSize,
           std::optional<Backend> backend = std::nullopt);

template<Signal S, CompatibleBuffer<S> C>
S &highpass_(S &x, const C &cutOff, double sf, double Q, std::size_t chunkSize,
             std::optional<Backend> backend = std::nullopt);

}  // namespace vdsp::biquad
