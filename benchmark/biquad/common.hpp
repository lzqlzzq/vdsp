#pragma once

#include "vdsp/buffer.hpp"
#include <chrono>
#include <span>
#include <vector>

namespace benchmark {

using Clock = std::chrono::steady_clock;

template<vdsp::BufferElement T>
vdsp::Buffer<T> toBuffer(const std::vector<T> &v) {
    return vdsp::Buffer<T>(std::span<const T>(v));
}

inline double elapsedMs(Clock::time_point begin, Clock::time_point end) {
    return std::chrono::duration<double, std::milli>(end - begin).count();
}

}  // namespace benchmark
