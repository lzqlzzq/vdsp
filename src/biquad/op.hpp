#pragma once

#include "expr/execution_frame.hpp"
#include "expr/operator_base.hpp"
#include "vdsp/buffer.hpp"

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

struct BiquadOp : OperatorBase<BiquadOp> {
    template<Sample T>
    static void validate(Backend backend, std::int32_t total,
                         std::span<const std::size_t> indices, const BiquadParams &params);

    template<Sample T>
    void run_single(Backend backend, Buffer<T> &out, const Buffer<T> &in,
                    const BiquadParams &params, ExecutionFrame &frame) const;

    template<Sample T>
    void run_packed(Backend backend, Buffer<T> &out, const Buffer<T> &in,
                    std::span<const std::size_t> indices,
                    const BiquadParams &params, ExecutionFrame &frame) const;
};

}  // namespace vdsp::detail
