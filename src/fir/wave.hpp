#pragma once

#include <limits>

namespace vdsp::detail {

// Halide checks the extent product of the (fields, count) plan.
constexpr int max_wave_samples(bool packed) noexcept {
    return std::numeric_limits<int>::max() / (packed ? 3 : 1);
}

}  // namespace vdsp::detail
