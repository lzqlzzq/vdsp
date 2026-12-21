#pragma once

#include <bit>
#include <cstdint>
#include <limits>

namespace vdsp::detail {

// Accumulate invalid samples before throwing so the host can vectorize
// both ordered comparisons. NaNs fail both comparisons.
template<typename T>
inline int32_t invalidCutOffCount(const T *values, int32_t length) {
    int32_t bad = 0;
    for (int32_t i = 0; i < length; ++i) {
        const T v = values[i];
        bad += (v > T(0) && v <= std::numeric_limits<T>::max()) ? 0 : 1;
    }
    return bad;
}

struct ChunkDivider {
    uint32_t magic;
    int32_t shift;
};

// For n < 2^31 and 2^shift < length < 2^(shift + 1), rounding the
// reciprocal up adds less than 1/length to n/length. Powers of two
// are exact. The kernel handles length == 1 as an identity.
inline ChunkDivider chunkDivider(uint32_t length) {
    if (length == 1) return {0, 0};
    const int32_t shift = std::bit_width(length) - 1;
    if (std::has_single_bit(length)) return {uint32_t{1} << 31, shift - 1};
    const auto scale = uint64_t{1} << (32 + shift);
    return {static_cast<uint32_t>((scale + length - 1) / length), shift};
}

}  // namespace vdsp::detail
