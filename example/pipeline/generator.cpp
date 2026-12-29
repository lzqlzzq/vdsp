#include <Halide.h>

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
        Var tile, lane;
        clipped.compute_root().bound(i, 0, x.dim(0).extent());
        if (get_target().has_gpu_feature()) {
            clipped.gpu_tile(i, tile, lane, 128, TailStrategy::GuardWithIf);
        } else {
            clipped.split(i, tile, lane, 4096, TailStrategy::GuardWithIf)
                .parallel(tile)
                .vectorize(lane, get_target().natural_vector_size(sample_type), TailStrategy::GuardWithIf);
        }
        output = clipped;
        output.dim(0).set_bounds(0, x.dim(0).extent());
        window.dim(0).set_bounds(0, x.dim(0).extent());
    }
};
}  // namespace
HALIDE_REGISTER_GENERATOR(Fused, vdsp_fused)
