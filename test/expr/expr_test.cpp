#include "vdsp/vdsp.hpp"

#include <atomic>
#include <barrier>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

using vdsp::Backend;
using vdsp::Buffer;
using vdsp::PackedBuffer;

void check(bool ok, const char *msg) {
    if (!ok) throw std::runtime_error(msg);
}

template<typename F>
void expectInvalid(F &&fn) {
    try {
        fn();
    } catch (const std::invalid_argument &) {
        return;
    }
    throw std::runtime_error("expected invalid_argument");
}

// Compile-time checks for preserves_length and operator|= constraints.
template<typename Buf, typename Stage>
concept PipeInPlaceAssignable = requires(Buf &b, Stage &&s) { b |= std::forward<Stage>(s); };

static_assert(PipeInPlaceAssignable<Buffer<float>,
              decltype(vdsp::fir::lowpass(std::declval<const Buffer<float> &>(), 48000.0, 15, 16))>);
static_assert(PipeInPlaceAssignable<Buffer<float>,
              decltype(vdsp::biquad::lowpass(std::declval<const Buffer<float> &>(), 48000.0, 0.707, 16))>);
static_assert(PipeInPlaceAssignable<Buffer<float>,
              decltype(vdsp::fir::lowpass(std::declval<const Buffer<float> &>(), 48000.0, 15, 16) |
                       vdsp::biquad::lowpass(std::declval<const Buffer<float> &>(), 48000.0, 0.707, 16))>);
static_assert(!PipeInPlaceAssignable<Buffer<float>, decltype(vdsp::interp::sinc(2.0, 16))>);
static_assert(!PipeInPlaceAssignable<Buffer<float>,
              decltype(vdsp::fir::lowpass(std::declval<const Buffer<float> &>(), 48000.0, 15, 16) |
                       vdsp::interp::sinc(2.0, 16))>);
static_assert(!PipeInPlaceAssignable<PackedBuffer<float>, decltype(vdsp::interp::sinc(2.0, 16))>);

static_assert(!vdsp::SignalInput<volatile Buffer<float> &>);
static_assert(!vdsp::ControlInput<const volatile Buffer<float> &>);
static_assert(vdsp::CompatibleControl<PackedBuffer<float>, const Buffer<float> &>);
static_assert(!vdsp::CompatibleControl<Buffer<float>, PackedBuffer<float>>);
static_assert(!vdsp::CompatibleControl<Buffer<float>, Buffer<double>>);

void testDiamondDeduplication() {
    Buffer<double> x(128), cut(128, 1200.0);
    for (std::size_t i = 0; i < x.size(); ++i) x[i] = std::sin(0.1 * static_cast<double>(i));

    auto filtered = x | vdsp::fir::lowpass(cut, 48000.0, 15, 32);
    auto diamond = (filtered | vdsp::biquad::lowpass(cut, 48000.0, 0.707, 32)) + 0.5 * filtered;

    const auto stats = vdsp::detail::inspect_dag(diamond);
    check(stats.totalNodes == 5 && stats.leafNodes == 1 && stats.activeAfterFold == 4,
          "diamond shares the FIR node and folds its scalar gain");

    const auto y = diamond.eval();
    const auto fRef = (x | vdsp::fir::lowpass(cut, 48000.0, 15, 32)).eval();
    const auto bRef = (fRef | vdsp::biquad::lowpass(cut, 48000.0, 0.707, 32)).eval();
    for (std::size_t i = 0; i < y.size(); ++i) {
        check(std::abs(y[i] - (bRef[i] + 0.5 * fRef[i])) < 1e-12, "diamond DAG numeric match");
    }
}

void testRvalueCaptureLifetime() {
    auto rates = vdsp::interp::sinc(2.0, 16) | vdsp::interp::sinc(0.5, 16);
    static_assert(!PipeInPlaceAssignable<Buffer<float>, decltype(rates)>);
    auto delayed = Buffer<float>(16, 1.f).copy_to_host() + 1.f;
    auto batch = [] { return PackedBuffer<float>(Buffer<float>(16, 1000.f), {0, 8}); };
    auto constBatch = []() -> const PackedBuffer<float> {
        return PackedBuffer<float>(Buffer<float>(16, 1000.f), {0, 8});
    };
    auto extracted = batch().copy_to_host().buffer() + 1.f;
    auto fromTuple = batch().get<0>() + 1.f;
    auto fromConstTuple = constBatch().get<0>() + 1.f;
    auto fromConstBuffer = constBatch().buffer() + 1.f;
    auto stage = vdsp::fir::lowpass(constBatch().get<0>(), 48000, 3, 4);
    check(delayed.eval()[0] == 2 && extracted.eval()[0] == 1001 && fromTuple.eval()[0] == 1001 &&
              fromConstTuple.eval()[0] == 1001 && fromConstBuffer.eval()[0] == 1001,
          "temporary signal ownership");
    check((delayed | stage | rates).eval().size() == 16, "temporary control ownership");
    check(batch().indices()[1] == 8 && constBatch().get<1>()[1] == 8, "temporary starts");
    auto expr = (Buffer<float>{1.f, 2.f, 3.f, 4.f} |
                 vdsp::fir::lowpass(Buffer<float>(4, 1000.f), 48000.0, 3, 4)) * 2.0f;
    // Branch the rvalue-backed expression across two paths without copying or dangling.
    auto combined = expr + 0.5f * expr;
    auto y = combined.eval();
    check(y.size() == 4, "rvalue capture evaluates cleanly across statements");
    for (std::size_t i = 0; i < 4; ++i) check(std::isfinite(y[i]), "rvalue capture finite output");
}

void testMultiRatePipelines() {
    // Single-sequence multi-rate: fir -> interp::sinc -> biquad.
    const std::size_t n = 256;
    Buffer<double> x(n), cutIn(n, 2000.0);
    for (std::size_t i = 0; i < n; ++i) x[i] = std::sin(0.08 * static_cast<double>(i));
    const double ratio = 1.5;
    const std::size_t m = vdsp::interp::calc_output_length(n, ratio);
    Buffer<double> cutOut(m, 3000.0);

    auto pipeline = vdsp::fir::lowpass(cutIn, 48000.0, 15, 64) |
                    vdsp::interp::sinc(ratio, 32, vdsp::interp::Padding::ReflectPad) |
                    vdsp::biquad::lowpass(cutOut, 72000.0, 0.707, 64);

    auto y = (x | pipeline).eval();
    check(y.size() == m, "single multi-rate output length");

    auto s1 = vdsp::fir::lowpass(x, cutIn, 48000.0, 15, 64).eval();
    auto s2 = vdsp::interp::sinc(s1, ratio, 32, vdsp::interp::Padding::ReflectPad).eval();
    auto s3 = vdsp::biquad::lowpass(s2, cutOut, 72000.0, 0.707, 64).eval();
    for (std::size_t i = 0; i < m; ++i) {
        check(std::abs(y[i] - s3[i]) < 1e-12, "single multi-rate matches step-by-step");
    }

    // Packed multi-rate: fir -> interp::sinc -> biquad.
    PackedBuffer<double> px(x, {0, 100, 180});
    PackedBuffer<double> pCutIn(cutIn, {0, 100, 180});
    const auto [outTotal, outIdx] = vdsp::interp::calc_output_length(n, ratio, px.indices());
    PackedBuffer<double> pCutOut(Buffer<double>(outTotal, 3000.0), outIdx);

    auto py = (px | vdsp::fir::lowpass(pCutIn, 48000.0, 15, 64) |
               vdsp::interp::sinc(ratio, 32, vdsp::interp::Padding::ClampPad) |
               vdsp::biquad::lowpass(pCutOut, 72000.0, 0.707, 64)).eval();
    check(py.size() == outTotal && py.indices() == outIdx, "packed multi-rate shape & indices");

    auto ps1 = vdsp::fir::lowpass(px, pCutIn, 48000.0, 15, 64).eval();
    auto ps2 = vdsp::interp::sinc(ps1, ratio, 32, vdsp::interp::Padding::ClampPad).eval();
    auto ps3 = vdsp::biquad::lowpass(ps2, pCutOut, 72000.0, 0.707, 64).eval();
    for (std::size_t i = 0; i < outTotal; ++i) {
        check(std::abs(py.buffer()[i] - ps3.buffer()[i]) < 1e-12,
              "packed multi-rate matches step-by-step");
    }

    // Value assignment reallocates cleanly when length changes, and reuses when length matches.
    Buffer<double> target(n, 0.0);
    const double *origPtr = target.data();
    target = (x * 2.0 + 1.0);
    check(target.data() == origPtr && target.size() == n,
          "value assignment reuses uniquely-owned matching buffer");
    target = (x | vdsp::interp::sinc(ratio, 16));
    check(target.size() == m, "value assignment reallocates on length change");
}

void testInPlaceAndAliasing() {
    Buffer<double> x(64), cut(64, 1500.0);
    for (std::size_t i = 0; i < 64; ++i) x[i] = std::cos(0.2 * static_cast<double>(i));

    // Compound arithmetic in-place preserves data pointer.
    Buffer<double> a(x);
    const double *aPtr = a.data();
    a += 1.5;
    a *= 2.0;
    a -= 3.0;
    a /= 2.0;
    check(a.data() == aPtr, "compound scalar arithmetic preserves allocation");
    for (std::size_t i = 0; i < 64; ++i) check(std::abs(a[i] - x[i]) < 1e-12, "compound scalar math");

    a += x;
    a -= 0.5 * x;
    check(a.data() == aPtr, "compound buffer/expr arithmetic preserves allocation");
    for (std::size_t i = 0; i < 64; ++i) {
        check(std::abs(a[i] - 1.5 * x[i]) < 1e-12, "compound buffer/expr math");
    }

    // Pipe |= preserves allocation for both FIR (non-aliasing kernel) and biquad (in-place gather).
    const auto expectedChain =
        (x | vdsp::fir::lowpass(cut, 48000.0, 15, 32) | vdsp::biquad::lowpass(cut, 48000.0, 0.707, 32)).eval();
    Buffer<double> inPlace(x);
    const double *ipPtr = inPlace.data();
    inPlace |= vdsp::fir::lowpass(cut, 48000.0, 15, 32) | vdsp::biquad::lowpass(cut, 48000.0, 0.707, 32);
    check(inPlace.data() == ipPtr, "chained |= preserves allocation");
    for (std::size_t i = 0; i < 64; ++i) {
        check(std::abs(inPlace[i] - expectedChain[i]) < 1e-12, "chained |= matches eval");
    }

    // Aliasing eval_into where dst appears in input AND residual skip connection!
    const auto expectedSkip = ((x | vdsp::fir::lowpass(cut, 48000.0, 15, 32)) + 0.25 * x).eval();
    Buffer<double> aliased(x);
    const double *alPtr = aliased.data();
    ((aliased | vdsp::fir::lowpass(cut, 48000.0, 15, 32)) + 0.25 * aliased).eval_into(aliased);
    check(aliased.data() == alPtr, "aliased eval_into preserves allocation");
    for (std::size_t i = 0; i < 64; ++i) {
        check(std::abs(aliased[i] - expectedSkip[i]) < 1e-12, "aliased eval_into numeric parity");
    }

    // Partially overlapping sub-views from unpack(true) must not race when writing eval_into.
    std::vector<double> backing(64);
    for (std::size_t i = 0; i < 64; ++i) backing[i] = static_cast<double>(i);
    Buffer<double> viewA(backing.data(), 32, true);
    Buffer<double> viewB(backing.data() + 8, 32, true);
    const auto expectedOverlap = (viewA * 2.0 + 1.0).eval();
    (viewA * 2.0 + 1.0).eval_into(viewB);
    for (std::size_t i = 0; i < 32; ++i) {
        check(std::abs(viewB[i] - expectedOverlap[i]) < 1e-12, "shifted overlapping views eval_into");
    }

    // eval_into length mismatch throws invalid_argument.
    Buffer<double> wrongSize(32, 0.0);
    expectInvalid([&] { (x + 1.0).eval_into(wrongSize); });
}

void testLeafAndSingleStage() {
    Buffer<double> x{1, 2, 3, 4}, y{5, 6, 7, 8};
    vdsp::Expr<double> leaf(x);
    auto copy = leaf.eval(Backend::Cpu);
    check(copy.data() != x.data() && copy[3] == x[3], "leaf evaluation returns an independent copy");
    leaf.eval_into(x);
    check(x[0] == 1, "self copy preserves the leaf");
    const auto *ptr = y.data();
    (x + y).eval_into(y, Backend::Cpu);
    check(y.data() == ptr && y[0] == 6 && y[3] == 12, "binary write into second input");
    y = x + x;
    check(y.data() == ptr && y[1] == 4, "shared leaf assignment");

    std::vector<double> data{1, 2, 3, 4, 5};
    Buffer<double> src(data.data(), 4, true), dst(data.data() + 1, 4, true);
    vdsp::Expr<double>(src).eval_into(dst);
    check(dst[3] == 4, "overlapping leaf copy");
    (src + x).eval_into(dst);
    check(dst[0] == 2 && dst[3] == 7, "overlapping binary write");

    PackedBuffer<double> px(x, {0, 2}), py(y, {0, 1});
    vdsp::PackedExpr<double> packed(px);
    expectInvalid([&] { packed.eval_into(py); });
    expectInvalid([&] { (void)(px + py).eval(); });
    const auto *packedPtr = py.buffer().data();
    py = px * 3.0;
    check(py.buffer().data() == packedPtr && py.indices() == px.indices() && py.buffer()[3] == 12,
          "packed assignment updates indices on reuse");
    packed.eval_into(py.buffer());
    check(py.buffer()[2] == 3, "packed leaf writes a plain destination");

    auto sum = x + y;
    auto saved = std::move(y);
    expectInvalid([&] { (void)sum.eval(); });
    expectInvalid([&] { leaf.eval_into(y); });
    y = std::move(saved);
    check(sum.eval()[0] == 3, "binary inputs resolve again after restoration");
}

void testRuntimeDynamicComposition() {
    Buffer<double> x(128), cut(128, 2400.0);
    for (std::size_t i = 0; i < x.size(); ++i) x[i] = std::sin(0.2 * static_cast<double>(i));
    PackedBuffer<double> px(x, {0, 47, 89});
    PackedBuffer<double> pc(cut, px.indices());
    vdsp::Expr<double> y(x);
    vdsp::PackedExpr<double> py(px);
    auto expected = x;
    auto packedExpected = px;
    for (int s = 0; s < 6; ++s) {
        y = y | vdsp::biquad::lowpass(cut, 48000.0, 0.707, 32);
        py = py | vdsp::biquad::lowpass(pc, 48000.0, 0.707, 32);
        expected = vdsp::biquad::lowpass(expected, cut, 48000.0, 0.707, 32).eval();
        packedExpected = vdsp::biquad::lowpass(packedExpected, pc, 48000.0, 0.707, 32).eval();
    }
    const auto packed = py.eval();
    check(packed.indices() == px.indices() && packed.size() == px.size(), "runtime packed domain");
    for (std::size_t i = 0; i < x.size(); ++i) {
        check(std::abs(packed.buffer()[i] - packedExpected.buffer()[i]) < 1e-12, "packed cascade");
    }
    for (bool flag : {false, true}) {
        auto branch = y;
        if (flag) branch = branch | vdsp::fir::lowpass(cut, 48000.0, 15, 32);
        const auto actual = branch.eval();
        const auto ref = flag ? vdsp::fir::lowpass(expected, cut, 48000.0, 15, 32).eval() : expected;
        for (std::size_t i = 0; i < x.size(); ++i) {
            check(std::abs(actual[i] - ref[i]) < 1e-12, "conditional runtime cascade");
        }
    }

    // Planning is per evaluation. Mutating a borrowed control changes the next result.
    Buffer<double> ratios(x.size(), 1.0);
    auto resample = vdsp::interp::sinc(x, ratios, 16);
    check(resample.eval().size() == x.size(), "initial dynamic length");
    ratios.fill(2.0);
    check(resample.eval().size() == 2 * x.size(), "replan after ratio mutation");
    auto filter = vdsp::fir::lowpass(x, cut, 48000.0, 15, 32);
    (void)filter.eval();
    cut[65] = 9000.0;
    const auto updated = filter.eval();
    const auto fresh = vdsp::fir::lowpass(x, cut, 48000.0, 15, 32).eval();
    for (std::size_t i = 0; i < x.size(); ++i) {
        check(std::abs(updated[i] - fresh[i]) < 1e-12, "replan after cutoff mutation");
    }

    auto movedExpr = std::move(y);
    expectInvalid([&] { (void)y.eval(); });
    expectInvalid([&] { (void)(y + x).eval(); });
    auto movedControl = std::move(cut);
    expectInvalid([&] { (void)movedExpr.eval(); });
    expectInvalid([&] { (void)filter.eval(); });
    cut = std::move(movedControl);
    auto movedSignal = std::move(x);
    expectInvalid([&] { (void)movedExpr.eval(); });
    x = std::move(movedSignal);
    check(movedExpr.eval().size() == x.size(), "restored borrowed buffers resolve again");

    auto movedPackedControl = std::move(pc);
    expectInvalid([&] { (void)py.eval(); });
    pc = std::move(movedPackedControl);
    auto movedPackedSignal = std::move(px);
    expectInvalid([&] { (void)py.eval(); });
    px = std::move(movedPackedSignal);
}

void testLargeGraph() {
    const std::size_t n = 64;
    Buffer<double> x(n), cut(n, 2000.0);
    for (std::size_t i = 0; i < n; ++i) x[i] = std::sin(0.1 * static_cast<double>(i)) + 1.5;

    auto s1 = x | vdsp::fir::lowpass(cut, 48000.0, 7, 32);
    auto s2 = s1 | vdsp::fir::lowpass(cut, 48000.0, 7, 32);
    auto s3 = s2 | vdsp::fir::lowpass(cut, 48000.0, 7, 32);
    auto s4 = s3 | vdsp::fir::lowpass(cut, 48000.0, 7, 32);
    auto s5 = s4 | vdsp::fir::lowpass(cut, 48000.0, 7, 32);
    auto s6 = s5 | vdsp::fir::lowpass(cut, 48000.0, 7, 32);
    auto s7 = s6 | vdsp::fir::lowpass(cut, 48000.0, 7, 32);
    auto s8 = s7 | vdsp::fir::lowpass(cut, 48000.0, 7, 32);
    auto expr = (s1 + s2) + (s3 + s4) + (s5 + s6) + (s7 + s8) +
                (s1 * s2) + (s3 * s4) + (s5 * s6) + (s7 * s8);

    const auto stats = vdsp::detail::inspect_dag(expr);
    check(stats.totalNodes == 24 && stats.leafNodes == 1, "shared multibranch graph");

    vdsp::Expr<double> chain(x);
    auto expected = x;
    for (int stage = 0; stage < 64; ++stage) {
        chain = chain | vdsp::biquad::lowpass(cut, 48000.0, 0.707, 32);
        expected = vdsp::biquad::lowpass(expected, cut, 48000.0, 0.707, 32).eval();
    }
    check(vdsp::detail::inspect_dag(chain).activeAfterFold == 65, "64 active stages and a leaf");
    const auto cascade = chain.eval();
    for (std::size_t i = 0; i < n; ++i) {
        check(std::abs(cascade[i] - expected[i]) < 1e-12, "64-stage runtime cascade");
    }

    // Both traversal and destruction must have bounded call stack depth.
    vdsp::Expr<double> deep(x);
    for (int stage = 0; stage < 50000; ++stage) deep = deep + 1.0;
    check(deep.eval()[0] == x[0] + 50000.0, "deep runtime chain");

    // Each thread releases a deep right spine with the same left child.
    auto shared = x + 2.0;
    std::barrier ready(4);
    std::vector<std::thread> releasers;
    for (int i = 0; i < 4; ++i) {
        releasers.emplace_back([&] {
            auto branch = shared;
            for (int j = 0; j < 20000; ++j) branch = shared + branch;
            ready.arrive_and_wait();
        });
    }
    for (auto &thread : releasers) thread.join();
    check(shared.eval()[0] == x[0] + 2.0, "shared child survives concurrent release");

    const auto outEval = expr.eval();
    Buffer<double> outInto(n, 0.0);
    expr.eval_into(outInto);

    const auto r1 = s1.eval();
    const auto r2 = s2.eval();
    const auto r3 = s3.eval();
    const auto r4 = s4.eval();
    const auto r5 = s5.eval();
    const auto r6 = s6.eval();
    const auto r7 = s7.eval();
    const auto r8 = s8.eval();
    for (std::size_t i = 0; i < n; ++i) {
        const double ref = (r1[i] + r2[i]) + (r3[i] + r4[i]) + (r5[i] + r6[i]) + (r7[i] + r8[i]) +
                           (r1[i] * r2[i]) + (r3[i] * r4[i]) + (r5[i] * r6[i]) + (r7[i] * r8[i]);
        check(std::abs(outEval[i] - ref) < 1e-11, "large graph eval numeric parity");
        check(std::abs(outInto[i] - ref) < 1e-11, "large graph eval_into numeric parity");
    }
}

void testConcurrency() {
    Buffer<float> x(512), cut(512, 1800.0f);
    for (std::size_t i = 0; i < 512; ++i) x[i] = std::sin(0.05f * static_cast<float>(i));
    const auto shared =
        ((x | vdsp::fir::lowpass(cut, 48000.0, 31, 64) | vdsp::biquad::lowpass(cut, 48000.0, 0.707, 64)) +
         0.2f * x);
    const auto ref = shared.eval();

    std::atomic<int> failures{0};
    std::vector<std::thread> threads;
    for (int t = 0; t < 4; ++t) {
        threads.emplace_back([&] {
            try {
                for (int iter = 0; iter < 5; ++iter) {
                    const auto out = shared.eval();
                    for (std::size_t i = 0; i < ref.size(); ++i) {
                        const float diff = std::abs(out[i] - ref[i]);
                        if (!std::isfinite(diff) || !(diff <= 1e-6f)) {
                            ++failures;
                            return;
                        }
                    }
                }
            } catch (...) {
                ++failures;
            }
        });
    }
    for (auto &th : threads) th.join();
    check(failures.load() == 0, "concurrent ET pipelines");
}

int testGpu() {
    bool tested = false;
    for (auto backend : {Backend::Metal, Backend::Cuda, Backend::OpenCL}) {
        if (!vdsp::backend_enabled(backend)) continue;
        tested = true;
        const std::size_t n = 256;
        Buffer<float> x(n), cut(n, 2000.0f);
        for (std::size_t i = 0; i < n; ++i) x[i] = std::sin(0.05f * static_cast<float>(i));
        const auto cpuRef =
            ((x | vdsp::fir::lowpass(cut, 48000.0, 15, 64) |
              vdsp::biquad::lowpass(cut, 48000.0, 0.707, 64)) + 0.25f * x).eval();

        x.copy_to_device(backend);
        auto gpuOut =
            ((x | vdsp::fir::lowpass(cut, 48000.0, 15, 64) |
              vdsp::biquad::lowpass(cut, 48000.0, 0.707, 64)) + 0.25f * x).eval();
        check(gpuOut.device_dirty() && gpuOut.backend() == backend, "GPU pipeline stays on device");
        expectInvalid([&] { (void)(gpuOut + 1.0f).eval(Backend::Cpu); });
        auto cpu = vdsp::Expr<float>(x).eval(Backend::Cpu);
        auto unary = (x + 1.0f).eval(Backend::Cpu);
        check(cpu.host_dirty() && !cpu.device_dirty() && !cpu.has_device_allocation() &&
              !unary.has_device_allocation() && unary[0] == x[0] + 1, "explicit CPU on clean upload");
        PackedBuffer<float> px(Buffer<float>(n, 1.f), {0, n / 2});
        px.copy_to_device(backend);
        auto leaf = vdsp::PackedExpr<float>(px).eval(Backend::Cpu);
        check(!leaf.buffer().has_device_allocation() && leaf.indices() == px.indices(), "CPU packed leaf");
        Buffer<float> ratios(n, 1.f);
        auto table = ((px | vdsp::interp::sinc(2.0, 16)) + 1.f).eval();
        auto farrow = ((px | vdsp::interp::sinc(ratios, 16)) + 1.f).eval();
        auto single = ((px.buffer() | vdsp::interp::sinc(ratios, 16)) + 1.f).eval();
        check(table.copy_to_host().buffer()[0] == 2 && farrow.copy_to_host().buffer()[0] == 2 &&
              single.copy_to_host()[0] == 2, "retained interpolation metadata");
        gpuOut.copy_to_host();
        for (std::size_t i = 0; i < n; ++i) {
            check(std::abs(gpuOut[i] - cpuRef[i]) < 1e-4f, "GPU multi-stage pipeline matches CPU");
        }
        std::vector<float> data(64, 3.f);
        Buffer<float> external(data.data(), data.size(), true);
        external.copy_to_device(backend);
        auto shared = external + 1.f;
        std::barrier ready(4);
        std::vector<std::thread> threads;
        std::atomic<int> failures{0};
        for (int i = 0; i < 4; ++i) {
            threads.emplace_back([&] {
                ready.arrive_and_wait();
                try {
                    if (shared.eval().copy_to_host()[0] != 4) ++failures;
                } catch (...) { ++failures; }
            });
        }
        for (auto &thread : threads) thread.join();
        check(failures == 0, "concurrent first device use");
    }
    if (!tested) {
        std::puts("SKIP: no GPU backend built");
        return 77;
    }
    return 0;
}

}  // namespace

int main(int argc, char **argv) {
    try {
        if (argc > 1 && std::string(argv[1]) == "--gpu") return testGpu();
        testDiamondDeduplication();
        testRvalueCaptureLifetime();
        testMultiRatePipelines();
        testInPlaceAndAliasing();
        testLeafAndSingleStage();
        testRuntimeDynamicComposition();
        testLargeGraph();
        testConcurrency();
        std::puts("expr tests passed");
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}
