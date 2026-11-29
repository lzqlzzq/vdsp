#include "pipeline.hpp"

namespace {
class SincVariableRateGenerator : public Halide::Generator<SincVariableRateGenerator> {
public:
    GeneratorParam<Halide::Type> sample_type{"sample_type", Halide::Float(32)};
    Input<Halide::Buffer<>> x{"x", 1};
    Input<Halide::Buffer<int32_t>> idx{"idx", 1};
    Input<Halide::Buffer<>> dev{"dev", 1};
    Input<Halide::Buffer<>> coef{"coef", 2};
    Input<Halide::Buffer<>> den{"den", 1};
    Output<Halide::Buffer<>> output{"output"};

    void configure() {
        x.set_type(sample_type);
        dev.set_type(sample_type);
        coef.set_type(sample_type);
        den.set_type(sample_type);
        output.set_type(sample_type);
    }

    template<typename T>
    void build() {
        vdsp::detail::sinc_variable_rate::SincInputs in;
        in.x = x;
        in.idx = idx;
        in.dev = dev;
        in.coef = coef;
        in.den = den;
        if constexpr (std::is_same_v<T, float>) {
            if (get_target().has_gpu_feature()) {
                auto graph = vdsp::detail::sinc_variable_rate::buildAlgorithm<T, true>(in);
                vdsp::detail::sinc_variable_rate::scheduleGpu<T>(graph);
                output = graph.out;
                return;
            }
        }
        auto graph = vdsp::detail::sinc_variable_rate::buildAlgorithm<T>(in);
        vdsp::detail::sinc_variable_rate::scheduleCpu<T>(graph);
        output = graph.out;
    }

    void generate() {
        if (sample_type == Halide::Float(64)) {
            if (get_target().has_gpu_feature()) {
                throw std::invalid_argument("GPU sinc_variable_rate supports float only");
            }
            build<double>();
        } else if (sample_type == Halide::Float(32)) {
            build<float>();
        } else {
            throw std::invalid_argument("sinc_variable_rate supports float/double only");
        }
    }
};
}  // namespace

HALIDE_REGISTER_GENERATOR(SincVariableRateGenerator, vdsp_sinc_variable_rate)
