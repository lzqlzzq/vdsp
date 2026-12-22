#include "../../test/fir/reference.hpp"
#include "timing.hpp"
#include <cmath>
#include <random>
int main() {
    using namespace vdsp::fir;
    using Halide::Runtime::Buffer;
    constexpr int n = 65536, length = 64;
    Buffer<float> x(n), cut(n);
    std::mt19937 rng(42);
    std::vector<size_t> starts;
    std::vector<Buffer<float>> inputs, cuts;
    for (int i = 0; i < n; ++i)
        x(i) = std::uniform_real_distribution<float>(-1, 1)(rng);
    for (int i = 0; i < n; i += length) {
        starts.push_back(i);
        inputs.emplace_back(x.data() + i, length);
        cuts.emplace_back(cut.data() + i, length);
    }
    for (bool varying : {false, true}) {
        for (int i = 0; i < n; ++i)
            cut(i) = varying ? 1000 + i % 1500 : 2000;
        for (int k : {31, 127}) {
            std::cout << "varying=" << varying << "\n";
            double single = measure("single", k, [&] { lowpass(x, cut, 48000, k, length); });
            double batch =
                measure("packed", k, [&] { lowpass_varlen(x, cut, 48000, k, length, starts); });
            double loop = measure("loop", k, [&] {
                for (size_t j = 0; j < starts.size(); ++j)
                    lowpass(inputs[j], cuts[j], 48000, k, length);
            });
            auto ref =
                reference::filter(x, cut, cut, 0, k, length, Window::Kaiser, Boundary::Causal, starts);
            auto y = lowpass_varlen(x, cut, 48000, k, length, starts);
            long double error = 0;
            for (int i = 0; i < n; ++i) {
                const auto err = std::abs(ref[i] - y(i));
                if (!std::isfinite(err))
                    return 1;
                error = std::max(error, err);
            }
            std::cout << "speedup=" << loop / batch
                      << " single_nominal_GFLOP/s=" << n * (3 * (k / 2) + 2) / (single * 1000)
                      << " packed_abs_error=" << error << "\n";
            if (!(error < 1e-5L))
                return 1;
        }
    }
}
