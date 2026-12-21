#pragma once

#include "window.hpp"
#include <HalideBuffer.h>

#include <algorithm>
#include <list>
#include <mutex>
#include <utility>
#include <vector>

namespace vdsp::detail::sinc_interp {

constexpr int kMaxFactor = 4096;
constexpr int kMaxTableValues = 4'000'000;

template<typename T> Halide::Runtime::Buffer<T> buildTable(int taps, int phases) {
    Halide::Runtime::Buffer<T> table(taps, phases);
    const auto window = kaiserWindow(taps);
    const int left = (taps - 1) / 2;
    std::vector<double> row(taps);
    for (int t = 0; t < taps; ++t) table(t, 0) = T(t == left);
    for (int r = 1; r < phases; ++r) {
        const double phase = static_cast<double>(r) / phases;
        double sum = 0;
        for (int t = 0; t < taps; ++t) {
            row[t] = window[t] * sinc(t - left - phase);
            sum += row[t];
        }
        const double scale = 1.0 / sum;
        for (int t = 0; t < taps; ++t) table(t, r) = static_cast<T>(row[t] * scale);
    }
    table.set_host_dirty();
    return table;
}

template<typename T> Halide::Runtime::Buffer<T> cachedTable(int taps, int phases) {
    using Key = std::pair<int, int>;
    static std::mutex mutex;
    static std::list<std::pair<Key, Halide::Runtime::Buffer<T>>> lru;
    std::lock_guard lock(mutex);
    const Key key{taps, phases};
    const auto it =
        std::find_if(lru.begin(), lru.end(), [&](const auto &entry) { return entry.first == key; });
    if (it != lru.end()) {
        lru.splice(lru.begin(), lru, it);
    } else {
        lru.emplace_front(key, buildTable<T>(taps, phases));
        if (lru.size() > 8) lru.pop_back();
    }
    return lru.front().second;
}

}  // namespace vdsp::detail::sinc_interp
