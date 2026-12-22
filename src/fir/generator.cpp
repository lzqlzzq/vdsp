#include "pipeline.hpp"
namespace {
class FirGenerator : public Halide::Generator<FirGenerator> {
  public:
    GeneratorParam<Halide::Type> sample_type{"sample_type", Halide::Float(32)};
    GeneratorParam<bool> varlen{"varlen", false};
    Input<Halide::Buffer<>> x{"x", 1}, h{"h", 2};
    Input<Halide::Buffer<int32_t>> plan{"plan", 2};
    Input<int32_t> base{"base"}, taps{"taps"}, mode{"mode"};
    Input<uint32_t> magic{"magic"};
    Input<int32_t> shift{"shift"};
    Output<Halide::Buffer<>> output{"output", 1};
    void configure() {
        x.set_type(sample_type);
        h.set_type(sample_type);
        output.set_type(sample_type);
    }
    void generate() {
        output = vdsp::detail::fir::pipeline(varlen, get_target(), sample_type, x, h, plan, base, taps,
                                             mode, magic, shift);
    }
};
} // namespace
HALIDE_REGISTER_GENERATOR(FirGenerator, vdsp_fir)
