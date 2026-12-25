#include "vdsp/biquad.hpp"
#include "common.hpp"
#include <cstdio>
#include <stdexcept>
#include <string>

int main(int argc, char **argv) {
    try {
        vdsp::Backend backend = vdsp::Backend::Cpu;
        const char *name = nullptr;
        for (auto choice : {std::pair{vdsp::Backend::Metal, "metal"},
                            std::pair{vdsp::Backend::Cuda, "cuda"},
                            std::pair{vdsp::Backend::OpenCL, "opencl"}}) {
            if ((argc == 2 && std::string(argv[1]) == choice.second) ||
                (argc == 1 && vdsp::backend_enabled(choice.first))) {
                backend = choice.first;
                name = choice.second;
                break;
            }
        }
        if (!name) throw std::invalid_argument("select a built GPU backend: metal, cuda or opencl");
        const int n = 10 * static_cast<int>(example::kSf);
        const auto signal = example::makeSignalF(n, 3);
        const auto cutoff = example::makeCutoffF(n, 200.0, 3000.0);
        auto x = example::toBuffer(signal), cut = example::toBuffer(cutoff);
        auto xd = example::toBuffer(example::toDouble(signal));
        auto cd = example::toBuffer(example::toDouble(cutoff));
        const auto reference = vdsp::biquad::lowpass(xd, cd, example::kSf, example::kQ, 256).eval();
        x.copy_to_device(backend);
        auto lp = vdsp::biquad::lowpass(cut, example::kSf, example::kQ, 256);
        auto y = (x | lp).eval();
        std::printf("%s output device-dirty: %s\n", name, y.device_dirty() ? "yes" : "no");
        auto twice = (x | lp | lp).eval();
        y.copy_to_host();
        twice.copy_to_host();
        const double db = example::relRmsDb(example::toVectorD(y), example::toVectorD(reference));
        std::printf("GPU vs CPU double: %.1f dB relative RMS\n", db);

        const std::vector<std::size_t> indices{0, 96000, 224001, 272640};
        vdsp::PackedBuffer<float> px(x, indices);
        auto packed = (px | lp).eval();
        packed.copy_to_host();
        vdsp::PackedBuffer<double> pxd(xd, indices);
        const auto packedRef =
            (pxd | vdsp::biquad::lowpass(cd, example::kSf, example::kQ, 256)).eval();
        const double packedDb =
            example::relRmsDb(example::toVectorD(packed.buffer()), example::toVectorD(packedRef.buffer()));
        std::printf("GPU varlen vs CPU double: %.1f dB relative RMS\n", packedDb);
        return db < -80 && packedDb < -80 ? 0 : 1;
    } catch (const std::exception &error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
