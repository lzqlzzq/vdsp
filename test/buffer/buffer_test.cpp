#include "vdsp/buffer.hpp"
#include "vdsp/backend.hpp"

#include <cstdio>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace {

using vdsp::Backend;
using vdsp::Buffer;
using vdsp::PackedBuffer;

template<typename B>
concept HasThirdElement = requires(B &&b) { std::forward<B>(b).template get<2>(); };
static_assert(!HasThirdElement<PackedBuffer<float> &> &&
              !HasThirdElement<const PackedBuffer<float> &> &&
              !HasThirdElement<PackedBuffer<float>> &&
              !HasThirdElement<const PackedBuffer<float>>);
static_assert(std::is_same_v<decltype(std::declval<const PackedBuffer<float>>().get<0>()), Buffer<float>>);
static_assert(std::is_same_v<decltype(std::declval<const PackedBuffer<float>>().get<1>()),
                             std::vector<std::size_t>>);
static_assert(!vdsp::ArithmeticScalar<const bool> && !vdsp::ArithmeticScalar<volatile bool>);
static_assert(vdsp::ArithmeticScalar<const double>);

struct alignas(256) Overaligned { float value; };
static_assert(vdsp::BufferElement<float> && vdsp::BufferElement<double> &&
              vdsp::BufferElement<std::int32_t> && vdsp::BufferElement<std::uint32_t> &&
              vdsp::BufferElement<std::int64_t> && vdsp::BufferElement<std::uint64_t>);
static_assert(!vdsp::BufferElement<bool> && !vdsp::BufferElement<std::int8_t> &&
              !vdsp::BufferElement<std::uint8_t> && !vdsp::BufferElement<std::int16_t> &&
              !vdsp::BufferElement<std::uint16_t> && !vdsp::BufferElement<long double> &&
              !vdsp::BufferElement<float *> && !vdsp::BufferElement<Overaligned> &&
              !vdsp::BufferElement<const float> && !vdsp::BufferElement<void>);

void check(bool ok, const char *message) {
    if (!ok) throw std::runtime_error(message);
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

template<vdsp::BufferElement T>
void testBufferBasics() {
    Buffer<T> a(4, static_cast<T>(5));
    check(a.size() == 4 && a.host_dirty() && !a.has_device_allocation() && a.backend() == Backend::Cpu,
          "sized fill buffer");
    for (std::size_t i = 0; i < 4; ++i) check(a[i] == static_cast<T>(5), "fill value");

    // Deep copy by default.
    Buffer<T> b(a);
    check(b.data() != a.data() && b.size() == 4, "copy constructor deep copies");
    b[0] = static_cast<T>(9);
    check(a[0] == static_cast<T>(5), "copy is independent");

    // Zero-copy rvalue vector adoption.
    std::vector<T> vec{static_cast<T>(1), static_cast<T>(2), static_cast<T>(3)};
    const T *vecPtr = vec.data();
    Buffer<T> adopted(std::move(vec));
    check(adopted.data() == vecPtr && adopted.size() == 3 && adopted[2] == static_cast<T>(3),
          "vector&& zero-copy adoption");

    // Copy vs inplace pointer/span views.
    std::vector<T> ext{static_cast<T>(10), static_cast<T>(20), static_cast<T>(30)};
    Buffer<T> copied(ext.data(), ext.size(), false);
    check(copied.data() != ext.data() && copied[1] == static_cast<T>(20), "pointer copy default");
    Buffer<T> view(ext.data(), ext.size(), true);
    check(view.data() == ext.data() && view.size() == 3, "pointer inplace view");
    view[1] = static_cast<T>(77);
    check(ext[1] == static_cast<T>(77), "inplace view writes external storage");
    Buffer<T> spanView(std::span<T>(ext), true);
    check(spanView.data() == ext.data(), "span inplace view");
    spanView[2] = static_cast<T>(88);
    check(ext[2] == static_cast<T>(88), "span inplace writes external storage");

    // Initializer list & span const.
    Buffer<T> il{static_cast<T>(3), static_cast<T>(4)};
    check(il.size() == 2 && il(0) == static_cast<T>(3) && il(1) == static_cast<T>(4),
          "initializer_list constructor");
    Buffer<T> fromConst(std::span<const T>{ext});
    check(fromConst.data() != ext.data() && fromConst[2] == static_cast<T>(88), "const span copy");

    // Move semantics.
    const T *origPtr = il.data();
    Buffer<T> moved(std::move(il));
    check(moved.data() == origPtr && moved.size() == 2 && il.data() == nullptr && il.size() == 0,
          "move constructor");
}

template<vdsp::BufferElement T>
void testPackedRoundTrip() {
    std::vector<Buffer<T>> seqs{
        Buffer<T>{static_cast<T>(1), static_cast<T>(2), static_cast<T>(3)},
        Buffer<T>{static_cast<T>(4)},
        Buffer<T>{static_cast<T>(5), static_cast<T>(6), static_cast<T>(7), static_cast<T>(8), static_cast<T>(9)},
    };
    PackedBuffer<T> packed(seqs);
    check(packed.size() == 9 && packed.num_sequences() == 3, "packed dimensions");
    check(packed.indices() == std::vector<std::size_t>{0, 3, 4}, "packed indices");
    check(packed.sequence_length(0) == 3 && packed.sequence_length(1) == 1 &&
          packed.sequence_length(2) == 5, "sequence_length");
    for (std::size_t i = 0; i < 9; ++i) check(packed.buffer()[i] == static_cast<T>(i + 1), "packed values");

    // Nested initializer_list constructor.
    PackedBuffer<T> nested{{static_cast<T>(1), static_cast<T>(2)}, {static_cast<T>(3)}};
    check(nested.size() == 3 && nested.indices() == std::vector<std::size_t>{0, 2},
          "nested initializer_list PackedBuffer");

    // Copy unpack (inplace = false).
    auto copied = packed.unpack(false);
    check(copied.size() == 3 && copied[0].data() != packed.buffer().data(), "unpack copy independent");
    copied[0][0] = static_cast<T>(99);
    check(packed.buffer()[0] == static_cast<T>(1), "unpack copy does not alias parent");

    // Inplace unpack (const &) shares storage and keeps parent valid.
    auto views = packed.unpack(true);
    check(views.size() == 3, "inplace unpack count");
    check(views[0].data() == packed.buffer().data() &&
          views[1].data() == packed.buffer().data() + 3 &&
          views[2].data() == packed.buffer().data() + 4, "inplace unpack offsets");
    views[1][0] = static_cast<T>(42);
    check(packed.buffer()[3] == static_cast<T>(42), "inplace view aliases parent");
    views[1][0] = static_cast<T>(4);

    // Zero-copy inplace repack from adjacent views!
    PackedBuffer<T> repacked(std::span<const Buffer<T>>(views), true);
    check(repacked.buffer().data() == packed.buffer().data() &&
          repacked.indices() == std::vector<std::size_t>{0, 3, 4},
          "inplace repack from adjacent views is zero-copy");

    // Non-adjacent views rejected by inplace = true.
    std::vector<Buffer<T>> reordered{views[0], views[2]};
    expectInvalid([&] { PackedBuffer<T> bad(std::span<const Buffer<T>>(reordered), true); });

    // Nested inplace unpack survives parent destruction.
    const T *rootPtr = packed.buffer().data();
    auto rvalueViews = std::move(packed).unpack(true);
    check(packed.buffer().data() == nullptr, "rvalue inplace unpack consumes parent");
    PackedBuffer<T> sub(std::move(rvalueViews[2]), {0, 2});
    auto nestedViews = std::move(sub).unpack(true);
    rvalueViews.clear();
    check(nestedViews[0].data() == rootPtr + 4 && nestedViews[1].data() == rootPtr + 6 &&
          nestedViews[0][0] == static_cast<T>(5) && nestedViews[1][2] == static_cast<T>(9),
          "nested inplace views retain root allocation");

    // Rvalue vector<Buffer>&& move single sequence zero-copy.
    std::vector<Buffer<T>> singleVec;
    singleVec.emplace_back(std::vector<T>{static_cast<T>(11), static_cast<T>(12)});
    const T *singlePtr = singleVec[0].data();
    PackedBuffer<T> singlePacked(std::move(singleVec));
    check(singleVec.empty() && singlePacked.buffer().data() == singlePtr &&
          singlePacked.indices() == std::vector<std::size_t>{0},
          "rvalue single sequence zero-copy");

    // Structured bindings.
    auto &[bRef, iRef] = singlePacked;
    check(bRef.data() == singlePtr && iRef == std::vector<std::size_t>{0}, "structured binding &");
    const auto &[cbRef, ciRef] = singlePacked;
    check(cbRef.size() == 2 && ciRef.size() == 1, "structured binding const &");
    auto [bMoved, iMoved] = std::move(singlePacked);
    check(bMoved.data() == singlePtr && iMoved == std::vector<std::size_t>{0}, "structured binding &&");
    auto makeConstPacked = []() -> const PackedBuffer<T> {
        return PackedBuffer<T>(Buffer<T>{static_cast<T>(11), static_cast<T>(12)}, {0});
    };
    auto [cbVal, ciVal] = makeConstPacked();
    check(cbVal.size() == 2 && cbVal[0] == static_cast<T>(11) && ciVal == std::vector<std::size_t>{0},
          "structured binding const &&");

    // Contiguous external views repacked inplace on CPU.
    std::vector<T> ext{static_cast<T>(1), static_cast<T>(2), static_cast<T>(3), static_cast<T>(4)};
    std::vector<Buffer<T>> extViews;
    extViews.emplace_back(ext.data(), 2, true);
    extViews.emplace_back(ext.data() + 2, 2, true);
    PackedBuffer<T> extPacked(std::span<const Buffer<T>>(extViews), true);
    check(extPacked.buffer().data() == ext.data() && extPacked.size() == 4,
          "external contiguous views repack zero-copy");
}

template<vdsp::Sample T>
void testScalars() {
    Buffer<T> b(4, T(3));
    PackedBuffer<T> p(b, {0, 2});
    auto run = [&](auto value) {
        for (auto *x : {&b, &p.buffer()}) check((*x)[0] == 3, "initial scalar value");
        auto apply = [&](auto &dst) {
            dst += value;
            dst *= value;
            dst -= value;
            dst /= value;
        };
        apply(b);
        apply(p);
        for (std::size_t i = 0; i < 4; ++i) {
            check(b[i] == 4 && p.buffer()[i] == 4, "buffer-only scalar operators");
        }
        b.fill(3);
        p.buffer().fill(3);
    };
    run(2);
    run(2.f);
    run(2.0);
}

void testContracts() {
    PackedBuffer<float> batch(Buffer<float>(5, 1.f), {0, 3});
    auto &alias = batch;
    batch = std::move(alias);
    check(batch.sequence_length(1) == 2, "self-move preserves starts");
    auto &[samples, starts] = batch;
    samples = Buffer<float>(2);
    expectInvalid([&] { (void)batch.sequence_length(1); });
    expectInvalid([&] { (void)batch.sequence_length(0); });

    PackedBuffer<float> parent(Buffer<float>(6, 1.f), {0, 2, 4});
    auto slices = parent.unpack(true);
    slices[1].set_host_dirty(false);
    check(parent.buffer().host_dirty() && !slices[1].host_dirty(), "subtract middle host range");
    slices[0].set_host_dirty(false);
    slices[2].set_host_dirty(false);
    check(!parent.buffer().host_dirty(), "all host ranges cleared");
    slices[1] += 1;
    check(parent.buffer().host_dirty() && !slices[0].host_dirty(), "CPU output range");
    parent.buffer().fill(5);
    check(slices[0].host_dirty() && slices[2].host_dirty(), "parent write covers views");
    for (auto &slice : slices) slice.set_host_dirty(false);
    slices.clear();
    check(!parent.buffer().host_dirty(), "destroyed views leave reconciled ranges");

    expectInvalid([] { Buffer<float> b(0); });
    expectInvalid([] { Buffer<float> b(static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()) + 1); });
    expectInvalid([] { Buffer<float> b(static_cast<const float *>(nullptr), 4); });
    expectInvalid([] { Buffer<float> b(static_cast<float *>(nullptr), 4, true); });
    expectInvalid([] {
        std::vector<float> empty;
        Buffer<float> b(std::move(empty));
    });

    Buffer<float> x{1.f, 2.f, 3.f, 4.f};
    const float *ptr = x.data();
    for (const auto &badIdx : std::vector<std::vector<std::size_t>>{
             {}, {1}, {0, 2, 2}, {0, 3, 2}, {0, 4}, {0, 99},
             {0, std::numeric_limits<std::size_t>::max()}}) {
        expectInvalid([&] { PackedBuffer<float> p(x, badIdx); });
        expectInvalid([&] { PackedBuffer<float> p(std::move(x), badIdx); });
        check(x.data() == ptr && x.size() == 4 && x[0] == 1.f,
              "invalid move-pack indices preserve input buffer");
    }
    expectInvalid([] {
        std::vector<Buffer<float>> empty;
        PackedBuffer<float> p(std::span<const Buffer<float>>{empty});
    });
    expectInvalid([&] {
        Buffer<float> movedFrom(std::move(x));
        (void)movedFrom;
        Buffer<float> copyBad(x);
    });
    bool outOfRange = false;
    try {
        PackedBuffer<float> p({{1.f, 2.f}, {3.f}});
        (void)p.sequence_length(2);
    } catch (const std::out_of_range &) {
        outOfRange = true;
    }
    check(outOfRange, "sequence_length out_of_range");
}

int testGpu() {
    bool tested = false;
    for (auto backend : {Backend::Metal, Backend::Cuda, Backend::OpenCL}) {
        if (!vdsp::backend_enabled(backend)) continue;
        tested = true;
        PackedBuffer<float> early(Buffer<float>(6, 3.f), {0, 2, 4});
        auto old = early.unpack(true);
        early.copy_to_device(backend);
        PackedBuffer<float> cpuRepack(old, true);
        check(!cpuRepack.buffer().has_device_allocation(), "CPU views retain residency on repack");
        early += 1;
        cpuRepack.copy_to_host();
        check(cpuRepack.buffer()[0] == 4, "view created before parent upload sees GPU writes");
        Buffer<float> x{1.f, 2.f, 3.f, 4.f, 5.f};
        x.copy_to_device(backend);
        check(x.has_device_allocation() && x.backend() == backend, "GPU upload");
        Buffer<float> copy(x);
        check(copy.has_device_allocation() && copy.device_dirty() && copy.backend() == backend,
              "GPU deep copy stays on device");
        copy.copy_to_host();
        for (std::size_t i = 0; i < 5; ++i) check(copy[i] == static_cast<float>(i + 1), "GPU copy values");

        PackedBuffer<float> packed(std::move(x), {0, 2, 3});
        auto views = packed.unpack(true);
        check(views.size() == 3 && views[0].backend() == backend && views[2].backend() == backend,
              "GPU inplace unpack");
        PackedBuffer<float> repacked(std::span<const Buffer<float>>(views), true);
        check(repacked.backend() == backend && repacked.size() == 5, "GPU zero-copy inplace repack");
        repacked.copy_to_host();
        for (std::size_t i = 0; i < 5; ++i) {
            check(repacked.buffer()[i] == static_cast<float>(i + 1), "GPU repack values");
        }
        expectInvalid([&] { packed.buffer().device_free(); });
        expectInvalid([&] { views[1].device_free(); });
        PackedBuffer<float> pair(std::span<const Buffer<float>>(views).first(2));
        check(pair.buffer().device_dirty() && !pair.buffer().host_dirty(), "GPU copy-pack flags");
        pair.copy_to_host();
        check(pair.buffer()[0] == 1 && pair.buffer()[2] == 3, "GPU copy-pack data");
        auto copies = packed.unpack(false);
        check(copies[2].copy_to_host()[1] == 5, "GPU copy-unpack data");

        views[0] += 1;
        check(packed.buffer().device_dirty() && !views[1].device_dirty(), "GPU slice marks parent");
        repacked.copy_to_host();
        check(packed.buffer()[0] == 2 && !views[0].device_dirty(), "repacked download");
        packed += 2;
        views[0].copy_to_host();
        check(views[0][0] == 4 && packed.buffer().device_dirty(), "partial download");
        views[0].fill(9);
        expectInvalid([&] { packed.copy_to_host(); });
        expectInvalid([&] { repacked.copy_to_device(backend); });
        expectInvalid([&] { packed += 1; });
        views[0].copy_to_device(backend);
        packed.copy_to_host();
        check(views[0][1] == 9 && views[1][0] == 5, "preserve disjoint edits");
        views[1].fill(7);
        expectInvalid([&] { repacked += 1; });
        repacked.copy_to_device(backend);
        repacked += 1;
        packed.copy_to_host();
        check(views[1][0] == 8, "parent sees repacked GPU writes");

        PackedBuffer<float> nested(std::move(views[2]), {0, 1});
        auto inner = nested.unpack(true);
        expectInvalid([&] { inner[1].device_free(); });
        float external[] = {1, 2};
        PackedBuffer<float> full(external, 2, {0}, true);
        full.copy_to_device(backend);
        {
            auto all = full.unpack(true);
            expectInvalid([&] { all.front().device_free(); });
            expectInvalid([&] { full.buffer().device_free(); });
        }
        full.buffer().device_free();
        full.copy_to_device(backend);
        auto survivor = full.unpack(true);
        full = PackedBuffer<float>(Buffer<float>(2), {0});
        survivor[0].device_free();
        survivor[0].copy_to_device(backend);
        check(survivor[0].backend() == backend, "unique external re-upload");
        copy.device_free();
        copy.device_free();
        copy.copy_to_device(backend);
        check(copy.backend() == backend, "unique owner re-upload");

        Buffer<float> host{1.f, 2.f};
        expectInvalid([&] {
            std::vector<Buffer<float>> mixed{host, views[0]};
            PackedBuffer<float> bad(std::span<const Buffer<float>>{mixed});
        });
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
        testBufferBasics<float>();
        testBufferBasics<double>();
        testBufferBasics<std::int32_t>();
        testBufferBasics<std::uint32_t>();
        testBufferBasics<std::int64_t>();
        testBufferBasics<std::uint64_t>();
        testPackedRoundTrip<float>();
        testPackedRoundTrip<double>();
        testPackedRoundTrip<std::int32_t>();
        testPackedRoundTrip<std::uint32_t>();
        testPackedRoundTrip<std::int64_t>();
        testPackedRoundTrip<std::uint64_t>();
        testScalars<float>();
        testScalars<double>();
        testContracts();
        std::puts("buffer tests passed");
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}
