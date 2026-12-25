#pragma once

#include "expr/execution_frame.hpp"
#include "expr/operator_base.hpp"
#include "vdsp/buffer.hpp"

#include <cstdint>
#include <span>

namespace vdsp::detail {

struct PointwiseUnaryParams {
    double alpha = 1.0;
    double gamma = 0.0;
    std::int32_t op = 0;
};

struct PointwiseBinaryParams {
    double alpha = 1.0;
    double beta = 0.0;
    double gamma = 0.0;
    std::int32_t op = 0;
};

struct PointwiseOp : OperatorBase<PointwiseOp> {
    template<Sample T>
    void run_single(Backend backend, Buffer<T> &out, const Buffer<T> &in,
                    const PointwiseUnaryParams &params, ExecutionFrame &frame) const;

    template<Sample T>
    void run_packed(Backend backend, Buffer<T> &out, const Buffer<T> &in,
                    std::span<const std::size_t> indices,
                    const PointwiseUnaryParams &params, ExecutionFrame &frame) const {
        (void)indices;
        run_single(backend, out, in, params, frame);
    }

    template<Sample T>
    void run_single(Backend backend, Buffer<T> &out, const Buffer<T> &a,
                    const Buffer<T> &b, const PointwiseBinaryParams &params,
                    ExecutionFrame &frame) const;

    template<Sample T>
    void run_packed(Backend backend, Buffer<T> &out, const Buffer<T> &a,
                    std::span<const std::size_t> indices,
                    const Buffer<T> &b, const PointwiseBinaryParams &params,
                    ExecutionFrame &frame) const {
        (void)indices;
        run_single(backend, out, a, b, params, frame);
    }
};

}  // namespace vdsp::detail
