#include "../parity_io.hpp"
#include <vdsp/interp.hpp>

#include <cstdio>
#include <optional>
#include <stdexcept>
#include <string>

namespace {

using namespace vdsp::interp;

Padding parse_padding(const std::string &name) {
    if (name == "zero") return Padding::ZeroPad;
    if (name == "clamp") return Padding::ClampPad;
    if (name == "reflect") return Padding::ReflectPad;
    if (name == "circular") return Padding::CircularPad;
    throw std::invalid_argument("Unknown interp padding: " + name);
}

template<vdsp::Sample T>
void execute(const parity::Args &args, vdsp::Backend backend) {
    const auto op = parity::require(args, "--op");
    const auto pad = parse_padding(parity::optional_arg(args, "--padding").value_or("zero"));
    auto raw = parity::read_binary<T>(parity::require(args, "--in"));
    const auto outPath = parity::require(args, "--out");
    const auto outStartsPath = parity::optional_arg(args, "--out-starts");

    std::optional<double> fixedRatio;
    if (const auto r = parity::optional_arg(args, "--ratio")) fixedRatio = std::stod(*r);
    std::optional<std::vector<T>> varRatios;
    if (const auto rp = parity::optional_arg(args, "--ratios")) {
        varRatios = parity::read_binary<T>(*rp);
    }
    const std::size_t taps = std::stoull(parity::optional_arg(args, "--taps").value_or("64"));
    const std::size_t factor = std::stoull(parity::optional_arg(args, "--factor").value_or("1"));

    if (const auto startsCsv = parity::optional_arg(args, "--starts")) {
        const auto starts = parity::parse_starts(*startsCsv);
        vdsp::PackedBuffer<T> sig(vdsp::Buffer<T>(std::move(raw)), starts);
        parity::upload_if_gpu(sig, backend);

        auto run_and_verify = [&](auto alloc_fn, auto into_fn) {
            auto alloc = alloc_fn();
            vdsp::PackedBuffer<T> dst(vdsp::Buffer<T>(alloc.size(), T(0)), alloc.indices());
            parity::upload_if_gpu(dst, backend);
            auto *origStorage = dst.buffer().storage();
            auto &ref = into_fn(dst);
            if (&ref != &dst || dst.buffer().storage() != origStorage ||
                dst.indices() != alloc.indices()) {
                throw std::runtime_error("interp packed _into destination mismatch");
            }
            parity::download_if_gpu(alloc, backend);
            parity::download_if_gpu(dst, backend);
            parity::verify_same_bits(alloc.buffer(), dst.buffer(), "interp packed");
            parity::write_binary(outPath, alloc.buffer().data(), alloc.buffer().size());
            if (outStartsPath) parity::write_starts(*outStartsPath, alloc.indices());
        };

        if (op == "decimate") {
            run_and_verify(
                [&] { return decimate(sig, factor, taps, pad, backend); },
                [&](auto &dst) -> auto & { return decimate_into(dst, sig, factor, taps, pad, backend); });
        } else if (op == "upsample") {
            run_and_verify(
                [&] { return upsample(sig, factor, taps, pad, backend); },
                [&](auto &dst) -> auto & { return upsample_into(dst, sig, factor, taps, pad, backend); });
        } else if (varRatios) {
            vdsp::PackedBuffer<T> ratios(vdsp::Buffer<T>(std::move(*varRatios)), starts);
            if (op == "sinc") {
                run_and_verify(
                    [&] { return sinc(sig, ratios, taps, pad, backend); },
                    [&](auto &dst) -> auto & { return sinc_into(dst, sig, ratios, taps, pad, backend); });
            } else if (op == "linear") {
                run_and_verify(
                    [&] { return linear(sig, ratios, pad, backend); },
                    [&](auto &dst) -> auto & { return linear_into(dst, sig, ratios, pad, backend); });
            } else if (op == "cubic") {
                run_and_verify(
                    [&] { return cubic(sig, ratios, pad, backend); },
                    [&](auto &dst) -> auto & { return cubic_into(dst, sig, ratios, pad, backend); });
            } else {
                throw std::invalid_argument("Unknown interp op: " + op);
            }
        } else if (fixedRatio) {
            if (op == "sinc") {
                run_and_verify(
                    [&] { return sinc(sig, *fixedRatio, taps, pad, backend); },
                    [&](auto &dst) -> auto & { return sinc_into(dst, sig, *fixedRatio, taps, pad, backend); });
            } else if (op == "linear") {
                run_and_verify(
                    [&] { return linear(sig, *fixedRatio, pad, backend); },
                    [&](auto &dst) -> auto & { return linear_into(dst, sig, *fixedRatio, pad, backend); });
            } else if (op == "cubic") {
                run_and_verify(
                    [&] { return cubic(sig, *fixedRatio, pad, backend); },
                    [&](auto &dst) -> auto & { return cubic_into(dst, sig, *fixedRatio, pad, backend); });
            } else {
                throw std::invalid_argument("Unknown interp op: " + op);
            }
        } else {
            throw std::invalid_argument("Missing --ratio or --ratios");
        }
    } else {
        vdsp::Buffer<T> sig(std::move(raw));
        parity::upload_if_gpu(sig, backend);

        auto run_and_verify = [&](auto alloc_fn, auto into_fn) {
            auto alloc = alloc_fn();
            vdsp::Buffer<T> dst(alloc.size(), T(0));
            parity::upload_if_gpu(dst, backend);
            auto *origStorage = dst.storage();
            auto &ref = into_fn(dst);
            if (&ref != &dst || dst.storage() != origStorage) {
                throw std::runtime_error("interp single _into destination mismatch");
            }
            parity::download_if_gpu(alloc, backend);
            parity::download_if_gpu(dst, backend);
            parity::verify_same_bits(alloc, dst, "interp single");
            parity::write_binary(outPath, alloc.data(), alloc.size());
        };

        if (op == "decimate") {
            run_and_verify(
                [&] { return decimate(sig, factor, taps, pad, backend); },
                [&](auto &dst) -> auto & { return decimate_into(dst, sig, factor, taps, pad, backend); });
        } else if (op == "upsample") {
            run_and_verify(
                [&] { return upsample(sig, factor, taps, pad, backend); },
                [&](auto &dst) -> auto & { return upsample_into(dst, sig, factor, taps, pad, backend); });
        } else if (varRatios) {
            vdsp::Buffer<T> ratios(std::move(*varRatios));
            if (op == "sinc") {
                run_and_verify(
                    [&] { return sinc(sig, ratios, taps, pad, backend); },
                    [&](auto &dst) -> auto & { return sinc_into(dst, sig, ratios, taps, pad, backend); });
            } else if (op == "linear") {
                run_and_verify(
                    [&] { return linear(sig, ratios, pad, backend); },
                    [&](auto &dst) -> auto & { return linear_into(dst, sig, ratios, pad, backend); });
            } else if (op == "cubic") {
                run_and_verify(
                    [&] { return cubic(sig, ratios, pad, backend); },
                    [&](auto &dst) -> auto & { return cubic_into(dst, sig, ratios, pad, backend); });
            } else {
                throw std::invalid_argument("Unknown interp op: " + op);
            }
        } else if (fixedRatio) {
            if (op == "sinc") {
                run_and_verify(
                    [&] { return sinc(sig, *fixedRatio, taps, pad, backend); },
                    [&](auto &dst) -> auto & { return sinc_into(dst, sig, *fixedRatio, taps, pad, backend); });
            } else if (op == "linear") {
                run_and_verify(
                    [&] { return linear(sig, *fixedRatio, pad, backend); },
                    [&](auto &dst) -> auto & { return linear_into(dst, sig, *fixedRatio, pad, backend); });
            } else if (op == "cubic") {
                run_and_verify(
                    [&] { return cubic(sig, *fixedRatio, pad, backend); },
                    [&](auto &dst) -> auto & { return cubic_into(dst, sig, *fixedRatio, pad, backend); });
            } else {
                throw std::invalid_argument("Unknown interp op: " + op);
            }
        } else {
            throw std::invalid_argument("Missing --ratio or --ratios");
        }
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
        std::fprintf(stderr, "interp_parity_runner: %s\n", e.what());
        return 1;
    }
}
