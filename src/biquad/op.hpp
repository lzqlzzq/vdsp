#pragma once

#include "expr/primitive.hpp"

#include <cstddef>
#include <cstdint>
#include <span>

namespace vdsp::detail {

struct BiquadParams {
    const BufferStorage *cutOff = nullptr;
    double sf = 0.0;
    double Q = 0.0;
    std::size_t chunkSize = 0;
    std::uint8_t type = 0;
};

struct BiquadOp {
    template<Sample T>
    static void validate(Backend backend, std::int32_t total,
                         std::span<const std::size_t> indices, const BiquadParams &params);
};

}  // namespace vdsp::detail
