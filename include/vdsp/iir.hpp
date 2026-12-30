#pragma once

#include "vdsp/buffer.hpp"

#include <cstddef>
#include <optional>
#include <span>

namespace vdsp::iir {

// Time-invariant IIR filters: cascaded second-order sections (SOS), zero-phase
// forward-backward SOS filtering, and first-order preemphasis/deemphasis/DC blocker.
// - sos holds K >= 1 row-major sections of 6 finite doubles: [b0, b1, b2, a0, a1, a2]
//   with a0 != 0 (normalized internally by a0).
// - All causal filters start from zero state and reset state at each PackedBuffer sequence start.
// - Functions ending in '_' update x in place and return x by reference.
// - Omit backend to infer execution from x; pass Backend explicitly to override.

enum class Padding { Odd, Even, Constant, None };

// Cascaded second-order-section (SOS) causal IIR filter.
template<Signal S>
S sosfilt(const S &x, std::span<const double> sos,
          std::optional<Backend> backend = std::nullopt);

template<Signal S>
S &sosfilt_(S &x, std::span<const double> sos,
            std::optional<Backend> backend = std::nullopt);

// Zero-phase forward-backward SOS filter (SciPy sosfiltfilt convention).
// - Default padlen (std::nullopt) is 3 * (2 * K + 1 - min(#{b2 == 0}, #{a2 == 0})).
// - Padding::Odd and Padding::Even require every sequence length > padlen.
template<Signal S>
S filtfilt(const S &x, std::span<const double> sos,
           Padding padding = Padding::Odd,
           std::optional<std::size_t> padlen = std::nullopt,
           std::optional<Backend> backend = std::nullopt);

template<Signal S>
S &filtfilt_(S &x, std::span<const double> sos,
             Padding padding = Padding::Odd,
             std::optional<std::size_t> padlen = std::nullopt,
             std::optional<Backend> backend = std::nullopt);

// First-order preemphasis: y[n] = x[n] - coef * x[n - 1], with x[-1] = 0 (y[0] = x[0]).
template<Signal S>
S preemphasis(const S &x, double coef = 0.97,
              std::optional<Backend> backend = std::nullopt);

template<Signal S>
S &preemphasis_(S &x, double coef = 0.97,
                std::optional<Backend> backend = std::nullopt);

// First-order deemphasis: y[n] = x[n] + coef * y[n - 1], with y[-1] = 0 (exact inverse of preemphasis).
template<Signal S>
S deemphasis(const S &x, double coef = 0.97,
             std::optional<Backend> backend = std::nullopt);

template<Signal S>
S &deemphasis_(S &x, double coef = 0.97,
               std::optional<Backend> backend = std::nullopt);

// First-order DC blocker (Julius O. Smith): y[n] = x[n] - x[n - 1] + r * y[n - 1],
// with x[-1] = 0 and y[-1] = 0. Pole radius r must lie in [0, 1).
template<Signal S>
S dc_blocker(const S &x, double r = 0.995,
             std::optional<Backend> backend = std::nullopt);

template<Signal S>
S &dc_blocker_(S &x, double r = 0.995,
               std::optional<Backend> backend = std::nullopt);

}  // namespace vdsp::iir
