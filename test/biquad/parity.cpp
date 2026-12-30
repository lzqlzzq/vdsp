#include "../parity_io.hpp"
#include <vdsp/biquad.hpp>

#include <cstdio>
#include <stdexcept>
#include <string>

namespace {

using namespace vdsp::biquad;

Type parse_type(const std::string &name) {
    if (name == "lowpass") return Type::LowPass;
    if (name == "highpass") return Type::HighPass;
    if (name == "bandpass") return Type::BandPass;
    if (name == "notch") return Type::Notch;
    if (name == "allpass") return Type::AllPass;
    if (name == "peaking") return Type::Peaking;
    if (name == "lowshelf") return Type::LowShelf;
    if (name == "highshelf") return Type::HighShelf;
    throw std::invalid_argument("Unknown biquad type: " + name);
}

template<typename S, typename C>
S call_named(const S &x, const C &cut, double sf, double q, double gainDb, std::size_t chunk,
             Type type, vdsp::Backend backend) {
    switch (type) {
    case Type::LowPass: return lowpass(x, cut, sf, q, chunk, backend);
    case Type::HighPass: return highpass(x, cut, sf, q, chunk, backend);
    case Type::BandPass: return bandpass(x, cut, sf, q, chunk, backend);
    case Type::Notch: return notch(x, cut, sf, q, chunk, backend);
    case Type::AllPass: return allpass(x, cut, sf, q, chunk, backend);
    case Type::Peaking: return peaking(x, cut, sf, q, gainDb, chunk, backend);
    case Type::LowShelf: return lowshelf(x, cut, sf, q, gainDb, chunk, backend);
    case Type::HighShelf: return highshelf(x, cut, sf, q, gainDb, chunk, backend);
    }
    throw std::runtime_error("unreachable");
}

template<vdsp::Sample T>
void execute(const parity::Args &args, vdsp::Backend backend) {
    const auto type = parse_type(parity::require(args, "--type"));
    const double sf = std::stod(parity::require(args, "--sf"));
    const double q = std::stod(parity::require(args, "--q"));
    const double gainDb = std::stod(parity::optional_arg(args, "--gain-db").value_or("0"));
    const std::size_t chunk = std::stoull(parity::require(args, "--chunk"));

    auto raw = parity::read_binary<T>(parity::require(args, "--in"));
    auto cutVec = parity::read_binary<T>(parity::require(args, "--cutoff"));
    const auto outPath = parity::require(args, "--out");

    if (const auto startsCsv = parity::optional_arg(args, "--starts")) {
        const auto starts = parity::parse_starts(*startsCsv);
        vdsp::PackedBuffer<T> sig(vdsp::Buffer<T>(std::move(raw)), starts);
        vdsp::PackedBuffer<T> cut(vdsp::Buffer<T>(std::move(cutVec)), starts);
        parity::upload_if_gpu(sig, backend);
        auto named = call_named(sig, cut, sf, q, gainDb, chunk, type, backend);
        auto generic = filter(sig, cut, sf, q, chunk, type, gainDb, backend);
        auto *origData = sig.buffer().data();
        auto &inplace = filter_(sig, cut, sf, q, chunk, type, gainDb, backend);
        if (&inplace != &sig || sig.buffer().data() != origData || named.indices() != starts ||
            generic.indices() != starts || sig.indices() != starts) {
            throw std::runtime_error("biquad packed identity or indices mismatch");
        }
        parity::download_if_gpu(named, backend);
        parity::download_if_gpu(generic, backend);
        parity::download_if_gpu(sig, backend);
        parity::verify_same_bits(named.buffer(), generic.buffer(), "biquad packed named/generic");
        parity::verify_same_bits(named.buffer(), sig.buffer(), "biquad packed alloc/inplace");
        parity::write_binary(outPath, named.buffer().data(), named.buffer().size());
    } else {
        vdsp::Buffer<T> sig(std::move(raw));
        vdsp::Buffer<T> cut(std::move(cutVec));
        parity::upload_if_gpu(sig, backend);
        auto named = call_named(sig, cut, sf, q, gainDb, chunk, type, backend);
        auto generic = filter(sig, cut, sf, q, chunk, type, gainDb, backend);
        auto *origData = sig.data();
        auto &inplace = filter_(sig, cut, sf, q, chunk, type, gainDb, backend);
        if (&inplace != &sig || sig.data() != origData) {
            throw std::runtime_error("biquad single identity mismatch");
        }
        parity::download_if_gpu(named, backend);
        parity::download_if_gpu(generic, backend);
        parity::download_if_gpu(sig, backend);
        parity::verify_same_bits(named, generic, "biquad single named/generic");
        parity::verify_same_bits(named, sig, "biquad single alloc/inplace");
        parity::write_binary(outPath, named.data(), named.size());
    }
}

}  // namespace

int main(int argc, char **argv) {
    try {
        const auto args = parity::parse_args(argc, argv);
        if (args.contains("--probe-gpu")) {
            auto gpu = parity::first_gpu_backend();
            if (!gpu) return 77;
            std::puts(parity::backend_name(*gpu));
            return 0;
        }
        auto backend = parity::select_backend(args);
        if (!backend) return 77;
        const auto dtype = parity::require(args, "--dtype");
        if (dtype == "f64") execute<double>(args, *backend);
        else if (dtype == "f32") execute<float>(args, *backend);
        else throw std::invalid_argument("Unknown dtype: " + dtype);
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "biquad_parity_runner: %s\n", e.what());
        return 1;
    }
}
