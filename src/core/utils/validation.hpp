#pragma once

#include <HalideBuffer.h>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace vdsp::detail {

[[noreturn]] static inline void invalid(const char *op, const std::string &reason) {
    throw std::invalid_argument(std::string("vdsp::") + op + ": " + reason);
}

static inline std::int32_t require_1d_buffer(const char *op, const char *name,
                                             const halide_buffer_t &buf, halide_type_t type) {
    if (buf.type != type) invalid(op, std::string(name) + " has an invalid sample type");
    if (buf.dimensions != 1 || !buf.dim || (!buf.host && !buf.device))
        invalid(op, std::string(name) + " must be a defined one-dimensional buffer");
    if (buf.dim[0].stride != 1 || buf.dim[0].min != 0)
        invalid(op, std::string(name) + " must be contiguous and start at index 0");
    if (buf.dim[0].extent <= 0) invalid(op, std::string(name) + " must be non-empty");
    return buf.dim[0].extent;
}

template<typename T>
static std::int32_t require_1d_buffer(const char *op, const char *name,
                                      const Halide::Runtime::Buffer<T> &buf) {
    return require_1d_buffer(op, name, *buf.raw_buffer(), halide_type_of<T>());
}

static inline void require_indices(const char *op, std::span<const std::size_t> indices,
                                   std::int32_t length) {
    if (indices.empty()) invalid(op, "indices must not be empty");
    if (indices.front() != 0) invalid(op, "indices.front() must be 0");
    if (indices.back() >= static_cast<std::size_t>(length))
        invalid(op, "each sequence start must be inside the packed buffer");
    for (std::size_t i = 1; i < indices.size(); ++i) {
        if (indices[i] <= indices[i - 1]) invalid(op, "indices must be strictly increasing");
    }
}

static inline void require_indices(const char *op, const std::vector<std::size_t> &indices,
                                   std::int32_t length) {
    require_indices(op, std::span<const std::size_t>(indices), length);
}

// Accumulate invalid samples before throwing so the host can vectorize
// both ordered comparisons. NaNs fail both comparisons.
template<typename T>
inline bool has_invalid_cutoff(const T *values, int32_t length) {
    int32_t bad = 0;
    for (int32_t i = 0; i < length; ++i) {
        const T v = values[i];
        bad += (v > T(0) && v <= std::numeric_limits<T>::max()) ? 0 : 1;
    }
    return bad != 0;
}

}  // namespace vdsp::detail
