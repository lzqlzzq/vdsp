#include "../parity_io.hpp"
#include <vdsp/iir.hpp>

#include <cstdio>
#include <optional>
#include <stdexcept>
#include <string>

namespace {

using namespace vdsp::iir;

Padding parse_padding(const std::string &name) {
    if (name == "odd") return Padding::Odd;
    if (name == "even") return Padding::Even;
    if (name == "constant") return Padding::Constant;
    if (name == "none") return Padding::None;
    throw std::invalid_argument("Unknown IIR padding: " + name);
}

template<vdsp::Sample T>
void execute(const parity::Args &args, vdsp::Backend backend) {
    const auto op = parity::require(args, "--op");
    auto raw = parity::read_binary<T>(parity::require(args, "--in"));
    const auto outPath = parity::require(args, "--out");

    std::vector<double> sos;
    if (const auto sp = parity::optional_arg(args, "--sos")) {
        sos = parity::read_binary<double>(*sp);
    }
    const auto pad = parse_padding(parity::optional_arg(args, "--padding").value_or("odd"));
    std::optional<std::size_t> padlen;
    if (const auto pl = parity::optional_arg(args, "--padlen")) {
        padlen = std::stoull(*pl);
    }
    const double param = std::stod(parity::optional_arg(args, "--param").value_or("0.97"));

    auto run_pair = [&](auto &sig) {
        if (op == "sosfilt") {
            auto alloc = sosfilt(sig, sos, backend);
            auto &inplace = sosfilt_(sig, sos, backend);
            return std::pair{std::move(alloc), &inplace == &sig};
        }
        if (op == "filtfilt") {
            auto alloc = filtfilt(sig, sos, pad, padlen, backend);
            auto &inplace = filtfilt_(sig, sos, pad, padlen, backend);
            return std::pair{std::move(alloc), &inplace == &sig};
        }
        if (op == "preemphasis") {
            auto alloc = preemphasis(sig, param, backend);
            auto &inplace = preemphasis_(sig, param, backend);
            return std::pair{std::move(alloc), &inplace == &sig};
        }
        if (op == "deemphasis") {
            auto alloc = deemphasis(sig, param, backend);
            auto &inplace = deemphasis_(sig, param, backend);
            return std::pair{std::move(alloc), &inplace == &sig};
        }
        if (op == "dc_blocker") {
            auto alloc = dc_blocker(sig, param, backend);
            auto &inplace = dc_blocker_(sig, param, backend);
            return std::pair{std::move(alloc), &inplace == &sig};
        }
        throw std::invalid_argument("Unknown IIR op: " + op);
    };

    if (const auto startsCsv = parity::optional_arg(args, "--starts")) {
        const auto starts = parity::parse_starts(*startsCsv);
        vdsp::PackedBuffer<T> sig(vdsp::Buffer<T>(std::move(raw)), starts);
        parity::upload_if_gpu(sig, backend);
        auto *origData = sig.buffer().data();
        auto [alloc, sameRef] = run_pair(sig);
        if (!sameRef || sig.buffer().data() != origData || alloc.indices() != starts ||
            sig.indices() != starts) {
            throw std::runtime_error("IIR packed identity or indices mismatch");
        }
        parity::download_if_gpu(alloc, backend);
        parity::download_if_gpu(sig, backend);
        parity::verify_same_bits(alloc.buffer(), sig.buffer(), "iir packed");
        parity::write_binary(outPath, alloc.buffer().data(), alloc.buffer().size());
    } else {
        vdsp::Buffer<T> sig(std::move(raw));
        parity::upload_if_gpu(sig, backend);
        auto *origData = sig.data();
        auto [alloc, sameRef] = run_pair(sig);
        if (!sameRef || sig.data() != origData) {
            throw std::runtime_error("IIR single identity mismatch");
        }
        parity::download_if_gpu(alloc, backend);
        parity::download_if_gpu(sig, backend);
        parity::verify_same_bits(alloc, sig, "iir single");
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
        std::fprintf(stderr, "iir_parity_runner: %s\n", e.what());
        return 1;
    }
}
