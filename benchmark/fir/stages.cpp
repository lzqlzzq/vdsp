#include "core/runtime/halide_ir.hpp"
#include "timing.hpp"
#include "core/utils/divider.hpp"
#include <random>
int main() {
    using namespace Halide;
    auto target = get_host_target();
    ImageParam x(Float(32), 1), h(Float(32), 2), plan(Int(32), 2);
    Param<int32_t> base, taps, mode, shift;
    Param<uint32_t> magic;
    auto graph = vdsp::halide_ir::fir::build_fir_pipeline(false, target, Float(32), x, h, plan,
                                                          base, taps, mode, magic, shift);
    auto fn = graph.compile_to_callable({x, h, plan, base, taps, mode, magic, shift}, target);
    constexpr int n = 65536;
    Runtime::Buffer<float> input(n), output(n);
    Runtime::Buffer<int> rows(1, 1);
    rows.fill(0);
    std::mt19937 rng(42);
    for (int i = 0; i < n; ++i)
        input(i) = std::uniform_real_distribution<float>(-1, 1)(rng);
    auto div = vdsp::detail::make_divider(n);
    std::cout << "stage,taps,median_us\n";
    for (int k : {63, 512, 4096}) {
        Runtime::Buffer<float> table((k + 1) / 2, 1);
        table.fill(1.f / k);
        measure("filter", k, [&] {
            if (fn(input.raw_buffer(), table.raw_buffer(), rows.raw_buffer(), 0, k, 0, div.magic,
                   div.shift, output.raw_buffer()))
                throw std::runtime_error("stage failed");
        });
    }
}
