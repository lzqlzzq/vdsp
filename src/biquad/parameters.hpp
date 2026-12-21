#pragma once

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

}  // namespace vdsp::detail
