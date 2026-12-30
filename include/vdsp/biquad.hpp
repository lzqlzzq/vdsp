#pragma once

#include "vdsp/buffer.hpp"

#include <cstddef>
#include <optional>

namespace vdsp::biquad {

// Blockwise RBJ biquad filters with per-chunk geometric-mean cutoff frequencies (Hz).
// - cutOff must reside on the host with the same length (and packed indices, if packed) as x.
// - gainDb is a finite gain in dB within [-200, 200] (used by Peaking, LowShelf, and HighShelf;
//   validated and ignored for non-gain types).
// - Functions ending in '_' update x in place and return x by reference.
// - Omit backend to infer execution from x; pass Backend explicitly to override.

enum class Type {
    LowPass,
    HighPass,
    BandPass,
    Notch,
    AllPass,
    Peaking,
    LowShelf,
    HighShelf,
};

template<Signal S, CompatibleBuffer<S> C>
S filter(const S &x, const C &cutOff, double sf, double Q, std::size_t chunkSize, Type type,
         std::optional<Backend> backend = std::nullopt);

template<Signal S, CompatibleBuffer<S> C>
S &filter_(S &x, const C &cutOff, double sf, double Q, std::size_t chunkSize, Type type,
           std::optional<Backend> backend = std::nullopt);

template<Signal S, CompatibleBuffer<S> C>
S filter(const S &x, const C &cutOff, double sf, double Q, std::size_t chunkSize, Type type,
         double gainDb, std::optional<Backend> backend = std::nullopt);

template<Signal S, CompatibleBuffer<S> C>
S &filter_(S &x, const C &cutOff, double sf, double Q, std::size_t chunkSize, Type type,
           double gainDb, std::optional<Backend> backend = std::nullopt);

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

template<Signal S, CompatibleBuffer<S> C>
S bandpass(const S &x, const C &cutOff, double sf, double Q, std::size_t chunkSize,
           std::optional<Backend> backend = std::nullopt);

template<Signal S, CompatibleBuffer<S> C>
S &bandpass_(S &x, const C &cutOff, double sf, double Q, std::size_t chunkSize,
             std::optional<Backend> backend = std::nullopt);

template<Signal S, CompatibleBuffer<S> C>
S notch(const S &x, const C &cutOff, double sf, double Q, std::size_t chunkSize,
        std::optional<Backend> backend = std::nullopt);

template<Signal S, CompatibleBuffer<S> C>
S &notch_(S &x, const C &cutOff, double sf, double Q, std::size_t chunkSize,
          std::optional<Backend> backend = std::nullopt);

template<Signal S, CompatibleBuffer<S> C>
S allpass(const S &x, const C &cutOff, double sf, double Q, std::size_t chunkSize,
          std::optional<Backend> backend = std::nullopt);

template<Signal S, CompatibleBuffer<S> C>
S &allpass_(S &x, const C &cutOff, double sf, double Q, std::size_t chunkSize,
            std::optional<Backend> backend = std::nullopt);

template<Signal S, CompatibleBuffer<S> C>
S peaking(const S &x, const C &cutOff, double sf, double Q, double gainDb, std::size_t chunkSize,
          std::optional<Backend> backend = std::nullopt);

template<Signal S, CompatibleBuffer<S> C>
S &peaking_(S &x, const C &cutOff, double sf, double Q, double gainDb, std::size_t chunkSize,
            std::optional<Backend> backend = std::nullopt);

template<Signal S, CompatibleBuffer<S> C>
S lowshelf(const S &x, const C &cutOff, double sf, double Q, double gainDb, std::size_t chunkSize,
           std::optional<Backend> backend = std::nullopt);

template<Signal S, CompatibleBuffer<S> C>
S &lowshelf_(S &x, const C &cutOff, double sf, double Q, double gainDb, std::size_t chunkSize,
             std::optional<Backend> backend = std::nullopt);

template<Signal S, CompatibleBuffer<S> C>
S highshelf(const S &x, const C &cutOff, double sf, double Q, double gainDb, std::size_t chunkSize,
            std::optional<Backend> backend = std::nullopt);

template<Signal S, CompatibleBuffer<S> C>
S &highshelf_(S &x, const C &cutOff, double sf, double Q, double gainDb, std::size_t chunkSize,
              std::optional<Backend> backend = std::nullopt);

}  // namespace vdsp::biquad
