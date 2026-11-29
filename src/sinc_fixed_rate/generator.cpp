#include "pipeline.hpp"

namespace {
class SincFixedRateGenerator : public Halide::Generator<SincFixedRateGenerator> {
public:
    GeneratorParam<Halide::Type> sample_type{"sample_type", Halide::Float(32)};
    GeneratorParam<bool> varlen{"varlen", false};
    Input<Halide::Buffer<>> x{"x", 1}, table{"table", 2};
    Output<Halide::Buffer<>> output{"output"};

    void configure() {
        x.set_type(sample_type);
        table.set_type(sample_type);
        output.set_type(sample_type);
        if (varlen) {
            blockStart = add_input<Halide::Buffer<int32_t>>("blockStart", 1);
            blockOutStart = add_input<Halide::Buffer<int32_t>>("blockOutStart", 1);
            blockId = add_input<Halide::Buffer<int32_t>>("blockId", 1);
            num = add_input<int32_t>("num");
        } else {
            num = add_input<int32_t>("num");
            start = add_input<int32_t>("start");
            outputs = add_input<int32_t>("outputs");
        }
    }

    void generate() {
        vdsp::detail::sinc_fixed_rate::PipelineInputs in;
        in.x = x;
        in.table = table;
        in.num = *num;
        if (varlen) {
            in.blockStart = *blockStart;
            in.blockOutStart = *blockOutStart;
            in.blockId = *blockId;
            output = vdsp::detail::sinc_fixed_rate::buildPipeline<true>(in, sample_type, get_target());
        } else {
            in.start = *start;
            in.outputs = *outputs;
            output = vdsp::detail::sinc_fixed_rate::buildPipeline<false>(in, sample_type, get_target());
        }
    }

private:
    Input<int32_t> *num = nullptr, *start = nullptr, *outputs = nullptr;
    Input<Halide::Buffer<int32_t>> *blockStart = nullptr, *blockOutStart = nullptr,
                                  *blockId = nullptr;
};
}  // namespace

HALIDE_REGISTER_GENERATOR(SincFixedRateGenerator, vdsp_sinc_fixed_rate)
