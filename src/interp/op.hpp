#pragma once

#include "expr/execution_frame.hpp"
#include "expr/operator_base.hpp"
#include "vdsp/buffer.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace vdsp::detail {

struct InterpSincParams {
    double ratio = 0.0;
    const BufferStorage *ratios = nullptr;
    std::size_t taps = 0;
    std::uint8_t padding = 0;
    bool hasRatioBuffer = false;
    std::span<const std::size_t> outIndices{};
    std::int32_t outLen = 0;
};

struct InterpSincOp : OperatorBase<InterpSincOp> {
    template<Sample T>
    static std::int32_t plan_single(Backend backend, std::int32_t inLen,
                                    const InterpSincParams &params);

    template<Sample T>
    static std::int32_t plan_packed(Backend backend, std::int32_t inLen,
                                    std::span<const std::size_t> inIndices,
                                    const InterpSincParams &params,
                                    std::vector<std::size_t> &outIndices);

    template<Sample T>
    void run_single(Backend backend, Buffer<T> &out, const Buffer<T> &in,
                    const InterpSincParams &params, ExecutionFrame &frame) const;

    template<Sample T>
    void run_packed(Backend backend, Buffer<T> &out, const Buffer<T> &in,
                    std::span<const std::size_t> inIndices,
                    const InterpSincParams &params, ExecutionFrame &frame) const;
};

}  // namespace vdsp::detail
