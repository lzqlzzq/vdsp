#pragma once

#include "expr/execution_frame.hpp"
#include "expr/operator_base.hpp"
#include "vdsp/buffer.hpp"

#include <cstddef>
#include <cstdint>
#include <span>

namespace vdsp::detail {

struct FirParams {
    const BufferStorage *lowCutOff = nullptr;
    const BufferStorage *highCutOff = nullptr;
    double sf = 0.0;
    std::size_t taps = 0;
    std::size_t chunkSize = 0;
    std::uint8_t response = 0;
    std::uint8_t window = 0;
    std::uint8_t boundary = 0;
    std::int8_t constantCutOff = -1;
};

struct FirOp : OperatorBase<FirOp> {
    template<Sample T>
    static bool validate(Backend backend, std::int32_t total,
                         std::span<const std::size_t> indices, const FirParams &params);

    template<Sample T>
    void run_single(Backend backend, Buffer<T> &out, const Buffer<T> &in,
                    const FirParams &params, ExecutionFrame &frame) const;

    template<Sample T>
    void run_packed(Backend backend, Buffer<T> &out, const Buffer<T> &in,
                    std::span<const std::size_t> indices,
                    const FirParams &params, ExecutionFrame &frame) const;
};

}  // namespace vdsp::detail
