#pragma once

#include "vdsp/buffer.hpp"
#include <HalideBuffer.h>

#include <deque>
#include <functional>
#include <tuple>

namespace vdsp {
namespace detail {
using PipelineBuffer = Halide::Runtime::Buffer<void>;
PipelineBuffer pipeline_input(Backend backend, const BufferStorage *src, const BufferStorage *dst);
void execute_pipeline(Backend backend, BufferStorage *dst, const PipelineBuffer &input,
                      const std::function<int(void *, halide_buffer_t *, halide_buffer_t *)> &call);

template<BufferElement T>
halide_buffer_t *pipeline_arg(std::deque<PipelineBuffer> &buffers, Backend backend,
                              const BufferStorage *dst, const Buffer<T> &arg) {
    return buffers.emplace_back(pipeline_input(backend, arg.storage(), dst)).raw_buffer();
}

template<typename T>
    requires std::is_arithmetic_v<T>
T pipeline_arg(std::deque<PipelineBuffer> &, Backend, const BufferStorage *, T arg) {
    return arg;
}
}  // namespace detail

// Pass the typed generated selector, then the destination and the generator inputs.
// The destination must be disjoint from every input. Scalars keep their ABI types.
template<typename Selector, BufferElement T, BufferElement U, typename... Args>
Buffer<T> &run_pipeline(Backend backend, Selector select, Buffer<T> &dst, const Buffer<U> &x,
                        const Args &...args) {
    auto *storage = dst.storage();
    auto input = detail::pipeline_input(backend, x.storage(), storage);
    std::deque<detail::PipelineBuffer> buffers;
    auto more = std::make_tuple(detail::pipeline_arg(buffers, backend, storage, args)...);
    auto kernel = select(backend);
    detail::execute_pipeline(
        backend, storage, input, [&](void *ctx, halide_buffer_t *src, halide_buffer_t *out) {
            return std::apply([&](auto &...values) { return kernel(ctx, src, values..., out); }, more);
        });
    return dst;
}
}  // namespace vdsp
