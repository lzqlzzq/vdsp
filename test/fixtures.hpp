#pragma once

#include "numerical.hpp"
#include <vdsp/buffer.hpp>
#include <vector>

namespace numerical {
inline const std::vector<std::size_t> starts{0, 1, 9};

template<vdsp::Sample T>
vdsp::Buffer<T> input(const std::array<double, samples.size()> &values) {
    return vdsp::Buffer<T>(std::vector<T>(values.begin(), values.end()));
}
}  // namespace numerical
