#include "vdsp/invoke.hpp"
#include "runtime/operator.hpp"

namespace vdsp::detail {
PipelineBuffer pipeline_input(Backend backend, const BufferStorage *src, const BufferStorage *dst) {
    if (!src || !dst) invalid("invoke", "missing input or destination");
    if (buffers_alias(src, dst)) invalid("invoke", "input overlaps destination");
    const auto raw = src->descriptor();
    runtime::require_input("invoke", backend, raw);
    if (backend != Backend::Cpu && raw.type == halide_type_of<double>())
        invalid("invoke", "GPU does not support double samples");
    auto buffer = src->halide;
    buffer.raw_buffer()->flags = raw.flags;
    return buffer;
}

void invoke_pipeline(Backend backend, BufferStorage *dst, const PipelineBuffer &input,
                     const std::function<int(void *, halide_buffer_t *, halide_buffer_t *)> &call) {
    runtime::require_destination("invoke", backend, dst);
    auto output = dst->halide;
    if (backend != Backend::Cpu && output.type() == halide_type_of<double>())
        invalid("invoke", "GPU does not support double samples");
    runtime::ExecutionScope scope(backend);
    scope.enqueue("invoke", output, call, input);
    scope.sync("invoke", output.raw_buffer());
    dst->mark_written(backend != Backend::Cpu);
}
}  // namespace vdsp::detail
