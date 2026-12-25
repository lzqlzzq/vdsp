#include "pipeline.hpp"

namespace {

class PointwiseGenerator : public Halide::Generator<PointwiseGenerator> {
public:
    GeneratorParam<Halide::Type> sample_type{"sample_type", Halide::Float(32)};
    GeneratorParam<bool> binary{"binary", false};
    Input<Halide::Buffer<>> a{"a", 1};
    Output<Halide::Buffer<>> output{"output", 1};

    void configure() {
        a.set_type(sample_type);
        output.set_type(sample_type);
        if (binary) {
            b = add_input<Halide::Buffer<>>("b", sample_type, 1);
        }
        if (sample_type == Halide::Float(32)) {
            alpha32 = add_input<float>("alpha");
            if (binary) beta32 = add_input<float>("beta");
            gamma32 = add_input<float>("gamma");
        } else if (sample_type == Halide::Float(64)) {
            alpha64 = add_input<double>("alpha");
            if (binary) beta64 = add_input<double>("beta");
            gamma64 = add_input<double>("gamma");
        } else {
            throw std::invalid_argument("pointwise supports float32/float64 only");
        }
        op = add_input<int32_t>("op");
    }

    void generate() {
        const Halide::Expr alphaExpr = alpha32 ? Halide::Expr(*alpha32) : Halide::Expr(*alpha64);
        const Halide::Expr gammaExpr = gamma32 ? Halide::Expr(*gamma32) : Halide::Expr(*gamma64);
        if (binary) {
            const Halide::Expr betaExpr = beta32 ? Halide::Expr(*beta32) : Halide::Expr(*beta64);
            output = vdsp::detail::pointwise::buildBinary(
                get_target(), sample_type, a, *b, alphaExpr, betaExpr, gammaExpr, *op);
        } else {
            output = vdsp::detail::pointwise::buildUnary(
                get_target(), sample_type, a, alphaExpr, gammaExpr, *op);
        }
    }

private:
    Input<Halide::Buffer<>> *b = nullptr;
    Input<float> *alpha32 = nullptr, *beta32 = nullptr, *gamma32 = nullptr;
    Input<double> *alpha64 = nullptr, *beta64 = nullptr, *gamma64 = nullptr;
    Input<int32_t> *op = nullptr;
};

}  // namespace

HALIDE_REGISTER_GENERATOR(PointwiseGenerator, vdsp_pointwise)
