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
        const auto *device = vdsp::device_interface(backend);
        const int n = 10 * static_cast<int>(example::kSf);
        const auto signal = example::makeSignalF(n, 3);
        const auto cutoff = example::makeCutoffF(n, 200.0, 3000.0);
        auto x = example::toBuffer(signal), cut = example::toBuffer(cutoff);
        auto xd = example::toBuffer(example::makeSignalD(signal));
        auto cd = example::toBuffer(example::makeSignalD(cutoff));
        const auto reference = vdsp::biquad(xd, cd, example::kSf, example::kQ, 256, vdsp::LowPass);
        // The caller owns the external boundary. cut remains on the host for
        // the coefficient-design FP64 island; x is explicitly uploaded once.
        if (x.copy_to_device(device)) throw std::runtime_error("input upload failed");
        auto y = vdsp::biquad(x, cut, example::kSf, example::kQ, 256, vdsp::LowPass, backend);
        std::printf("%s output device-dirty: %s\n", name, y.device_dirty() ? "yes" : "no");
        auto twice = vdsp::biquad(y, cut, example::kSf, example::kQ, 256, vdsp::LowPass, backend);
        // No host transfer is needed between the two operators.
        if (y.copy_to_host() || twice.copy_to_host()) throw std::runtime_error("output download failed");
        const double db = example::relRmsDb(example::toVectorD(y), example::toVectorD(reference));
        std::printf("GPU vs CPU double: %.1f dB relative RMS\n", db);
        const std::vector<std::size_t> indices{0, 96000, 224001, 272640};
        auto packed = vdsp::biquad_varlen(x, cut, example::kSf, example::kQ, indices,
                                         256, vdsp::LowPass, backend);
        if (packed.copy_to_host()) throw std::runtime_error("varlen download failed");
        const auto packedRef = vdsp::biquad_varlen(xd, cd, example::kSf, example::kQ,
                                                 indices, 256, vdsp::LowPass);
        const double packedDb = example::relRmsDb(example::toVectorD(packed), example::toVectorD(packedRef));
        std::printf("GPU varlen vs CPU double: %.1f dB relative RMS\n", packedDb);
        return db < -80 && packedDb < -80 ? 0 : 1;
    } catch (const std::exception &error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
