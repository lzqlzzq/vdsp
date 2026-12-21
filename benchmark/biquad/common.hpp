#pragma once

#include <HalideBuffer.h>
#include <algorithm>
#include <chrono>
#include <vector>

namespace benchmark {

using Clock = std::chrono::steady_clock;

template<typename T>
Halide::Runtime::Buffer<T> toBuffer(const std::vector<T> &v) {
    Halide::Runtime::Buffer<T> buffer(static_cast<int>(v.size()));
    std::copy(v.begin(), v.end(), buffer.data());
    if (!v.empty()) buffer.set_host_dirty();
    return buffer;
}

inline double elapsedMs(Clock::time_point begin, Clock::time_point end) {
    return std::chrono::duration<double, std::milli>(end - begin).count();
}

}  // namespace benchmark
