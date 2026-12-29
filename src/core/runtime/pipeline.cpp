#include "vdsp/pipeline.hpp"
#include "core/runtime/operator.hpp"

namespace vdsp::detail {
PipelineBuffer pipeline_input(Backend backend, const BufferStorage *src, const BufferStorage *dst) {
    if (!src || !dst) invalid("run_pipeline", "missing input or destination");
    if (buffers_alias(src, dst)) invalid("run_pipeline", "input overlaps destination");
    const auto raw = src->descriptor();
    runtime::require_input("run_pipeline", backend, raw);
    if (backend != Backend::Cpu && raw.type == halide_type_of<double>())
        invalid("run_pipeline", "GPU does not support double samples");
    auto buffer = src->halide;
    buffer.raw_buffer()->flags = raw.flags;
    return buffer;
}

void execute_pipeline(Backend backend, BufferStorage *dst, const PipelineBuffer &input,
                      const std::function<int(void *, halide_buffer_t *, halide_buffer_t *)> &call) {
    runtime::require_destination("run_pipeline", backend, dst);
    auto output = dst->halide;
    if (backend != Backend::Cpu && output.type() == halide_type_of<double>())
        invalid("run_pipeline", "GPU does not support double samples");
    runtime::ExecutionScope scope(backend);
    scope.enqueue("run_pipeline", output, call, input);
    scope.sync("run_pipeline", output.raw_buffer());
    dst->mark_written(backend != Backend::Cpu);
}
}  // namespace vdsp::detail
