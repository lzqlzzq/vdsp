#include "pipeline.hpp"

namespace {
namespace sinc = vdsp::detail::sinc_resample;
using sinc::Mode;

class SincResampleGenerator : public Halide::Generator<SincResampleGenerator> {
public:
    GeneratorParam<Halide::Type> sample_type{"sample_type", Halide::Float(32)};
    GeneratorParam<Mode> mode{
        "mode", Mode::Table, {{"table", Mode::Table}, {"farrow", Mode::Farrow}}};
    GeneratorParam<bool> varlen{"varlen", false};
    Input<Halide::Buffer<>> x{"x", 1}, weights{"weights"};
    Input<int32_t> padMode{"padMode"};
    Output<Halide::Buffer<>> output{"output"};

    void configure() {
        x.set_type(sample_type);
        weights.set_type(sample_type);
        weights.set_dimensions(mode == Mode::Table ? 2 : 3);
        output.set_type(sample_type);
        if (mode == Mode::Farrow) {
            den = add_input<Halide::Buffer<>>("den", sample_type, 2);
            idx = add_input<Halide::Buffer<int32_t>>("idx", 1);
            phase = add_input<Halide::Buffer<>>("phase", sample_type, 1);
        } else {
            outputs = add_input<int32_t>("outputs");
            q = add_input<int32_t>("q");
            magic = add_input<uint32_t>("magic");
            shift = add_input<int32_t>("shift");
        }
        if (varlen) {
            seqStart = add_input<Halide::Buffer<int32_t>>("seqStart", 1);
            seqLen = add_input<Halide::Buffer<int32_t>>("seqLen", 1);
            seqId = add_input<Halide::Buffer<int32_t>>("seqId", 1);
            if (mode == Mode::Table) outStart = add_input<Halide::Buffer<int32_t>>("outStart", 1);
        }
    }

    void generate() {
        sinc::PipelineInputs in;
        in.x = x;
        in.weights = weights;
        in.padMode = padMode;
        if (den) in.den = *den;
        if (idx) {
            in.idx = *idx;
            in.phase = *phase;
        } else {
            in.outputs = *outputs;
            in.q = *q;
            in.magic = *magic;
            in.shift = *shift;
        }
        if (varlen) {
            in.seqStart = *seqStart;
            in.seqLen = *seqLen;
            in.seqId = *seqId;
            if (outStart) in.outStart = *outStart;
        }
        output = sinc::buildPipeline(in, mode, varlen, sample_type, get_target());
    }

private:
    Input<Halide::Buffer<>> *den = nullptr, *phase = nullptr;
    Input<Halide::Buffer<int32_t>> *idx = nullptr, *seqStart = nullptr, *seqLen = nullptr,
                                   *seqId = nullptr, *outStart = nullptr;
    Input<int32_t> *outputs = nullptr, *q = nullptr, *shift = nullptr;
    Input<uint32_t> *magic = nullptr;
};
}  // namespace

HALIDE_REGISTER_GENERATOR(SincResampleGenerator, vdsp_sinc_resample)
