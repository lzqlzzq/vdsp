#include "../parity_io.hpp"
#include <vdsp/fir.hpp>

#include <cstdio>
#include <stdexcept>
#include <string>

namespace {

using namespace vdsp::fir;

Window parse_window(const std::string &name) {
    if (name == "kaiser") return Window::Kaiser;
    if (name == "hann") return Window::Hann;
    if (name == "hamming") return Window::Hamming;
    if (name == "blackman") return Window::Blackman;
    throw std::invalid_argument("Unknown window: " + name);
}

Boundary parse_boundary(const std::string &name) {
    if (name == "causal") return Boundary::Causal;
    if (name == "zero") return Boundary::ZeroPad;
    if (name == "clamp") return Boundary::ClampPad;
    if (name == "reflect") return Boundary::ReflectPad;
    if (name == "circular") return Boundary::CircularPad;
    throw std::invalid_argument("Unknown boundary: " + name);
}

template<vdsp::Sample T>
void execute(const parity::Args &args, vdsp::Backend backend) {
    const auto response = parity::require(args, "--response");
    const auto window = parse_window(parity::require(args, "--window"));
    const auto boundary = parse_boundary(parity::require(args, "--boundary"));
    const double sf = std::stod(parity::require(args, "--sf"));
    const std::size_t taps = std::stoull(parity::require(args, "--taps"));
    const std::size_t chunk = std::stoull(parity::require(args, "--chunk"));

    auto raw = parity::read_binary<T>(parity::require(args, "--in"));
    auto lowVec = parity::read_binary<T>(parity::require(args, "--low"));
    vdsp::Buffer<T> lowBuf(std::move(lowVec));
    std::optional<vdsp::Buffer<T>> highBuf;
    if (const auto hp = parity::optional_arg(args, "--high")) {
        highBuf.emplace(parity::read_binary<T>(*hp));
    }

    auto dispatch = [&](auto &signal, const auto &lo, const auto *hi) {
        if (response == "lowpass") {
            auto alloc = lowpass(signal, lo, sf, taps, chunk, window, boundary, backend);
            auto &inplace = lowpass_(signal, lo, sf, taps, chunk, window, boundary, backend);
            return std::pair{std::move(alloc), &inplace == &signal};
        }
        if (response == "highpass") {
            auto alloc = highpass(signal, lo, sf, taps, chunk, window, boundary, backend);
            auto &inplace = highpass_(signal, lo, sf, taps, chunk, window, boundary, backend);
            return std::pair{std::move(alloc), &inplace == &signal};
        }
        if (!hi) throw std::invalid_argument("Missing --high for band filter");
        if (response == "bandpass") {
            auto alloc = bandpass(signal, lo, *hi, sf, taps, chunk, window, boundary, backend);
            auto &inplace = bandpass_(signal, lo, *hi, sf, taps, chunk, window, boundary, backend);
            return std::pair{std::move(alloc), &inplace == &signal};
        }
        if (response == "bandstop") {
            auto alloc = bandstop(signal, lo, *hi, sf, taps, chunk, window, boundary, backend);
            auto &inplace = bandstop_(signal, lo, *hi, sf, taps, chunk, window, boundary, backend);
            return std::pair{std::move(alloc), &inplace == &signal};
        }
        throw std::invalid_argument("Unknown response: " + response);
    };

    const auto outPath = parity::require(args, "--out");
    if (const auto startsCsv = parity::optional_arg(args, "--starts")) {
        const auto starts = parity::parse_starts(*startsCsv);
        vdsp::PackedBuffer<T> sig(vdsp::Buffer<T>(std::move(raw)), starts);
        vdsp::PackedBuffer<T> lo(std::move(lowBuf), starts);
        std::optional<vdsp::PackedBuffer<T>> hi;
        if (highBuf) hi.emplace(std::move(*highBuf), starts);
        parity::upload_if_gpu(sig, backend);
        auto [alloc, sameRef] = dispatch(sig, lo, hi ? &*hi : nullptr);
        if (!sameRef || alloc.indices() != starts || sig.indices() != starts) {
            throw std::runtime_error("FIR packed in-place identity or indices mismatch");
        }
        parity::download_if_gpu(alloc, backend);
        parity::download_if_gpu(sig, backend);
        parity::verify_same_bits(alloc.buffer(), sig.buffer(), "fir packed");
        parity::write_binary(outPath, alloc.buffer().data(), alloc.buffer().size());
    } else {
        vdsp::Buffer<T> sig(std::move(raw));
        parity::upload_if_gpu(sig, backend);
        auto [alloc, sameRef] = dispatch(sig, lowBuf, highBuf ? &*highBuf : nullptr);
        if (!sameRef) throw std::runtime_error("FIR in-place identity mismatch");
        parity::download_if_gpu(alloc, backend);
        parity::download_if_gpu(sig, backend);
        parity::verify_same_bits(alloc, sig, "fir single");
        parity::write_binary(outPath, alloc.data(), alloc.size());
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
        std::fprintf(stderr, "fir_parity_runner: %s\n", e.what());
        return 1;
    }
}
