#pragma once

#include "inputs.hpp"
#include <vdsp/buffer.hpp>
#include <vector>

namespace numerical {
inline const std::vector<std::size_t> starts{0, 1, 9};

template<vdsp::Sample T, std::size_t N>
vdsp::Buffer<T> input(const std::array<double, N> &values) {
    return vdsp::Buffer<T>(std::vector<T>(values.begin(), values.end()));
}
}  // namespace numerical
