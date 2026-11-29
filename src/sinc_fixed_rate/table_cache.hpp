#pragma once

// Shared exact-polyphase table cache for the fixed-rate operators.  The
// finished T table is cached (host data shared); each call gets its own
// descriptor, so a GPU upload stays per call and cannot leak device state.

#include "table.hpp"

#include <HalideBuffer.h>

#include <map>
#include <mutex>
#include <utility>

namespace vdsp::detail::sinc_fixed_rate {

template<typename T>
Halide::Runtime::Buffer<T> cachedTableBuffer(int taps, int phases) {
    static std::mutex mutex;
    static std::map<std::pair<int, int>, Halide::Runtime::Buffer<T>> cache;
    std::lock_guard<std::mutex> lock(mutex);
    const auto key = std::make_pair(taps, phases);
    auto it = cache.find(key);
    if (it == cache.end()) {
        if (cache.size() >= 2) {
            cache.clear();
        }
        const auto design = buildTable(taps, phases);
        Halide::Runtime::Buffer<T> table(taps, phases);
        for (int q = 0; q < phases; ++q) {
            for (int t = 0; t < taps; ++t) {
                table(t, q) = static_cast<T>(design[static_cast<std::size_t>(q) * taps + t]);
            }
        }
        it = cache.emplace(key, std::move(table)).first;
    }
    return it->second;
}

}  // namespace vdsp::detail::sinc_fixed_rate
