#include <vdsp/vdsp.hpp>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;

template<typename Fn>
void measure(const char *name, int n, int repeats, Fn run) {
    double checksum = run();
    std::vector<double> times;
    for (int i = 0; i < repeats; ++i) {
        const auto start = Clock::now();
        checksum += run();
        times.push_back(std::chrono::duration<double, std::micro>(Clock::now() - start).count());
    }
    std::sort(times.begin(), times.end());
    std::printf("%-15s %9.2f us %8.2f MS/s  check %.6g\n", name, times[repeats / 2],
                n / times[repeats / 2], checksum);
}

template<typename T>
void bench(int n, int repeats) {
    using namespace vdsp::iir;
    constexpr double sos[]{0.125, 0.25, 0.125, 1, -0.75, 0.25,
                          0.25, 0.5, 0.25, 1, -0.5, 0.5};
    vdsp::Buffer<T> x(n);
    std::mt19937 gen(42);
    std::uniform_real_distribution<double> dist(-1, 1);
    for (auto &sample : x) sample = static_cast<T>(dist(gen));
    std::vector<std::size_t> starts;
    constexpr std::size_t sequenceLength = 1021;
    for (std::size_t i = 0; i < x.size(); i += sequenceLength) starts.push_back(i);
    vdsp::PackedBuffer<T> batch(x, starts);
    auto pieces = batch.unpack();
    std::printf("f%zu N=%d sequences=%zu repeats=%d\n", sizeof(T) * 8, n, starts.size(), repeats);
    measure("sosfilt", n, repeats, [&] { return sosfilt(x, sos)[n - 1]; });
    measure("filtfilt", n, repeats, [&] { return filtfilt(x, sos)[n - 1]; });
    measure("preemphasis", n, repeats, [&] { return preemphasis(x)[n - 1]; });
    measure("deemphasis", n, repeats, [&] { return deemphasis(x)[n - 1]; });
    measure("dc_blocker", n, repeats, [&] { return dc_blocker(x)[n - 1]; });
    measure("sosfilt packed", n, repeats, [&] {
        auto y = sosfilt(batch, sos);
        double sum = 0;
        for (auto i : starts) sum += y.buffer()[i];
        return sum;
    });
    measure("sosfilt loop", n, repeats, [&] {
        double sum = 0;
        for (const auto &v : pieces) sum += sosfilt(v, sos)[0];
        return sum;
    });
}
}  // namespace

int main(int argc, char **argv) {
    const int n = argc > 1 ? std::stoi(argv[1]) : 262144;
    const int repeats = argc > 2 ? std::stoi(argv[2]) : 11;
    constexpr int defaultPad = 15;  // Two complete SOS rows with odd padding.
    if (n <= defaultPad || repeats < 1) return 1;
    bench<float>(n, repeats);
    bench<double>(n, repeats);
}
