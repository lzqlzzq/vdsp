#include <vdsp/halide/ir.hpp>

namespace {
class Fused : public Halide::Generator<Fused> {
public:
    GeneratorParam<Halide::Type> sample_type{"sample_type", Halide::Float(32)};
    Input<Buffer<>> x{"x", 1}, window{"window", 1};
    Input<float> gain{"gain"};
    Output<Buffer<>> output{"output", 1};

    void configure() {
        x.set_type(sample_type);
        window.set_type(sample_type);
        output.set_type(sample_type);
    }

    void generate() {
        using namespace Halide;
        Var i;
        Func weighted, clipped;
        weighted(i) = x(i) * window(i) * cast(sample_type, gain);
        clipped(i) = weighted(i) / (1 + abs(weighted(i)));
        vdsp::halide::schedule_1d(clipped, i, x.dim(0).extent(), sample_type, get_target());
        output = clipped;
        output.dim(0).set_bounds(0, x.dim(0).extent());
        window.dim(0).set_bounds(0, x.dim(0).extent());
    }
};
}  // namespace
HALIDE_REGISTER_GENERATOR(Fused, vdsp_fused)
