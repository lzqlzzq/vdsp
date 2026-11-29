#pragma once

#include <concepts>

namespace vdsp {
// Sample types shared by the sinc operators.
template<typename T>
concept SincSample = std::same_as<T, float> || std::same_as<T, double>;
}  // namespace vdsp
