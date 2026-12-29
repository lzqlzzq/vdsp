#pragma once

#include <bit>
#include <cstdint>

namespace vdsp::detail {

struct Divider {
    std::uint32_t magic;
    std::int32_t shift;
};

// For 0 <= n < 2^31 and a positive divisor, rounding the reciprocal up
// adds less than 1/divisor to n/divisor. Powers of two are exact.
static constexpr Divider make_divider(std::uint32_t divisor) {
    if (divisor == 1) return {0, 0};  // The kernel returns n directly.
    const std::int32_t shift = std::bit_width(divisor) - 1;
    if (std::has_single_bit(divisor)) return {std::uint32_t{1} << 31, shift - 1};
    const auto scale = std::uint64_t{1} << (32 + shift);
    return {static_cast<std::uint32_t>((scale + divisor - 1) / divisor), shift};
}

}  // namespace vdsp::detail
