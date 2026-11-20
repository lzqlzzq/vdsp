#include "vdsp/varlen.hpp"
#include "vdsp/backend.hpp"
#include "utils/varlen.hpp"
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>

namespace {
using Halide::Runtime::Buffer;

template<typename T>
concept VarlenCallable = requires(Buffer<T> &x, std::vector<Buffer<T>> &batch,
                                  const std::vector<std::size_t> &indices) {
    vdsp::pack_varlen(std::as_const(batch));
    vdsp::pack_varlen(std::move(batch));
    vdsp::unpack_varlen(std::as_const(x), indices);
    vdsp::unpack_varlen(std::move(x), indices);
};

struct alignas(256) Overaligned { float value; };
static_assert(VarlenCallable<float> && VarlenCallable<double> &&
              VarlenCallable<std::int32_t> && VarlenCallable<std::uint32_t> &&
              VarlenCallable<std::int64_t> && VarlenCallable<std::uint64_t>);
static_assert(!VarlenCallable<bool> && !VarlenCallable<std::int8_t> && !VarlenCallable<std::uint8_t> &&
              !VarlenCallable<std::int16_t> && !VarlenCallable<std::uint16_t> &&
              !VarlenCallable<long double> && !VarlenCallable<float *> &&
              !VarlenCallable<Overaligned> && !VarlenCallable<const float> && !VarlenCallable<void>);

void check(bool ok, const char *message) {
    if (!ok) throw std::runtime_error(message);
}

template<typename F>
void invalid(F &&fn) {
    try { fn(); } catch (const std::invalid_argument &) { return; }
    throw std::runtime_error("expected invalid_argument");
}

template<typename T>
void roundTrip() {
    std::vector<Buffer<T>> input{Buffer<T>(3), Buffer<T>(1), Buffer<T>(5)};
    int value = 0;
    for (auto &sequence : input)
        for (int i = 0; i < sequence.width(); ++i) sequence(i) = static_cast<T>(++value);
    const auto [packed, indices] = vdsp::pack_varlen(input);
    check(indices == std::vector<std::size_t>{0, 3, 4}, "sequence starts");
    check(packed.width() == 9 && packed.host_dirty() && !packed.has_device_allocation(), "packed layout/residency");
    for (int i = 0; i < 9; ++i) check(packed(i) == static_cast<T>(i + 1), "packed order");
    auto output = vdsp::unpack_varlen(packed, indices);
    check(output.size() == input.size(), "sequence count");
    for (std::size_t s = 0; s < input.size(); ++s) {
        check(output[s].width() == input[s].width() && output[s].dim(0).min() == 0 &&
              output[s].dim(0).stride() == 1, "unpacked layout");
        check(output[s].host_dirty() && !output[s].has_device_allocation(), "unpacked residency");
        for (int i = 0; i < input[s].width(); ++i)
            check(output[s](i) == input[s](i), "unpacked values");
    }
    output[0](0) = static_cast<T>(99);
    input[0](0) = static_cast<T>(88);
    check(packed(0) == static_cast<T>(1), "independent allocations");
    const auto single = vdsp::unpack_varlen(packed, {0});
    check(single.size() == 1 && single[0].width() == 9 && single[0](8) == static_cast<T>(9), "single sequence");
    auto detached = [&] {
        Buffer<T> temporary(2);
        temporary.fill(static_cast<T>(7));
        return vdsp::unpack_varlen(temporary, {0, 1});
    }();
    check(detached[1](0) == static_cast<T>(7), "unpacked lifetime");
}

void contracts() {
    Buffer<float> x(8);
    x.fill(1);
    for (const auto &indices : std::vector<std::vector<std::size_t>>{
             {}, {1}, {0, 2, 2}, {0, 5, 3}, {0, 8}, {0, 9},
             {0, std::numeric_limits<std::size_t>::max()}}) {
        invalid([&] { vdsp::unpack_varlen(x, indices); });
        invalid([&] { vdsp::unpack_varlen(std::move(x), indices); });
        check(x.width() == 8 && x(0) == 1, "invalid move indices preserve input");
    }
    invalid([] { vdsp::pack_varlen<float>({}); });
    const auto badBuffer = [&](const Buffer<float> &bad) {
        invalid([&] { vdsp::pack_varlen<float>({x, bad}); });
        invalid([&] { vdsp::unpack_varlen(bad, {0}); });
    };
    badBuffer(Buffer<float>());
    badBuffer(Buffer<float>(0));
    badBuffer(Buffer<float>(2, 4));
    auto shifted = x;
    shifted.set_min(1);
    badBuffer(shifted);
    Buffer<float> storage(2, 8);
    badBuffer(storage.sliced(0, 0));
    auto bad = x;
    bad.raw_buffer()->type = halide_type_of<double>();
    badBuffer(bad);
    bad = x;
    bad.raw_buffer()->host = nullptr;
    badBuffer(bad);
    bad = x;
    bad.set_host_dirty(false);
    bad.set_device_dirty();
    badBuffer(bad);
    bad.set_device_dirty(false);
    // Validation must reject overflow before reading or allocating large buffers.
    bad = x;
    bad.raw_buffer()->dim[0].extent = std::numeric_limits<std::int32_t>::max();
    invalid([&] { vdsp::pack_varlen<float>({bad, x}); });
    check(x.width() == 8 && x(0) == 1 && x.host_dirty(), "failed calls preserve input");
}

template<typename T>
void moves() {
    Buffer<T> x(5);
    x.fill(static_cast<T>(7));
    const auto data = x.data();
    invalid([&] { vdsp::unpack_varlen(std::move(x), {0, 5}); });
    check(x.data() == data, "failed move-unpack preserves input");
    auto single = vdsp::unpack_varlen(std::move(x), {0});
    check(!x.data() && single[0].data() == data, "single unpack moves storage");
    auto [packed, indices] = vdsp::pack_varlen(std::move(single));
    check(single.empty() && packed.data() == data && indices == std::vector<std::size_t>{0},
          "single pack moves storage");
    auto alias = packed;
    auto split = vdsp::unpack_varlen(std::move(packed), {0, 1, 4});
    check(!packed.data() && split.size() == 3 && split[1].width() == 3, "multi unpack consumes input");
    check(split[0].data() == data && split[1].data() == data + 1 && split[2].data() == data + 4,
          "multi unpack shares original storage");
    split[1](0) = static_cast<T>(9);
    check(alias(1) == static_cast<T>(9) && split[0](0) == static_cast<T>(7) &&
          split[2](0) == static_cast<T>(7), "disjoint views preserve existing aliases");
    alias.reset();
    auto joined = vdsp::pack_varlen(std::move(split));
    check(split.empty() && joined.first.width() == 5 && joined.first(4) == static_cast<T>(7),
          "multi pack consumes input");
    auto views = vdsp::unpack_varlen(std::move(joined.first), {0, 1});
    const auto view_data = views[1].data();
    auto nested = vdsp::unpack_varlen(std::move(views[1]), {0, 2});
    views.clear();
    check(nested[0].data() == view_data && nested[1].data() == view_data + 2 &&
          nested[0].dim(0).min() == 0 && nested[1].dim(0).min() == 0 &&
          nested[0](0) == static_cast<T>(9) && nested[1](1) == static_cast<T>(7),
          "nested views retain storage after parent destruction");
    std::vector<Buffer<T>> bad{Buffer<T>(2), Buffer<T>()};
    const auto first = bad[0].data();
    invalid([&] { vdsp::pack_varlen(std::move(bad)); });
    check(bad.size() == 2 && bad[0].data() == first, "failed move-pack preserves batch");
}

template<vdsp::VarlenSample T>
void gpuType(const halide_device_interface_t *device) {
    Buffer<T> x(7);
    x.fill(static_cast<T>(13));
    x(1) = std::numeric_limits<T>::max();
    check(x.copy_to_device(device) == 0, "typed upload");
    x.set_device_dirty();
    const auto copies = vdsp::unpack_varlen(x, {0, 1, 3});
    auto packed = vdsp::pack_varlen(copies);
    auto views = vdsp::unpack_varlen(std::move(packed.first), packed.second);
    auto result = vdsp::pack_varlen(std::move(views));
    check(result.first.raw_buffer()->device_interface == device && result.first.device_dirty(),
          "typed round trip retains device");
    check(result.first.copy_to_host() == 0, "typed download");
    for (int i = 0; i < 7; ++i)
        check(std::as_const(result.first)(i) == (i == 1 ? std::numeric_limits<T>::max() : static_cast<T>(13)),
              "typed device round trip preserves values");
}

int gpu() {
    bool tested = false;
    for (auto backend : {vdsp::Backend::Metal, vdsp::Backend::Cuda, vdsp::Backend::OpenCL}) {
        if (!vdsp::backend_enabled(backend)) continue;
        tested = true;
        const auto *device = vdsp::device_interface(backend);
        gpuType<float>(device);
        gpuType<double>(device);
        gpuType<std::int32_t>(device);
        gpuType<std::uint32_t>(device);
        gpuType<std::int64_t>(device);
        gpuType<std::uint64_t>(device);
        for (int mode = 0; mode < 3; ++mode) {
            Buffer<float> x(9);
            for (int i = 0; i < 9; ++i) x(i) = static_cast<float>(i + 1);
            check(x.copy_to_device(device) == 0, "upload");
            if (mode != 0) {
                for (int i = 0; i < 9; ++i) x.data()[i] = -1;
                x.set_device_dirty();
            }
            if (mode == 2) x.raw_buffer()->host = nullptr;
            const auto handle = x.raw_buffer()->device;
            auto sequences = vdsp::unpack_varlen(x, {0, 3, 4});
            for (const auto &sequence : sequences)
                check(sequence.device_dirty() && !sequence.host_dirty() &&
                      sequence.raw_buffer()->device_interface == device, "unpack follows device");
            auto [packed, indices] = vdsp::pack_varlen(sequences);
            check(packed.device_dirty() && packed.raw_buffer()->device_interface == device &&
                  indices == std::vector<std::size_t>{0, 3, 4}, "pack follows device");
            check(x.device_dirty() == (mode != 0) && !x.host_dirty() &&
                  x.raw_buffer()->device == handle, "lvalue input flags unchanged");
            check(packed.copy_to_host() == 0, "packed download");
            for (int i = 0; i < 9; ++i)
                check(std::as_const(packed)(i) == i + 1, "device copy values and offsets");
            int value = 1;
            for (auto &sequence : sequences) {
                check(sequence.copy_to_host() == 0, "sequence download");
                for (int i = 0; i < sequence.width(); ++i)
                    check(std::as_const(sequence)(i) == value++, "unpack device values");
            }
            Buffer<float> host(1);
            host.fill(0);
            invalid([&] { vdsp::pack_varlen<float>({host, x}); });
            invalid([&] { vdsp::pack_varlen<float>({x, host}); });
            auto moved = vdsp::unpack_varlen(std::move(x), {0});
            check(!x.has_device_allocation() && moved[0].raw_buffer()->device == handle,
                  "single unpack moves device");
            auto joined = vdsp::pack_varlen(std::move(moved));
            check(moved.empty() && joined.first.raw_buffer()->device == handle, "single pack moves device");
            const auto original_host = joined.first.data();
            auto alias = joined.first;
            auto split = vdsp::unpack_varlen(std::move(joined.first), {0, 3, 4});
            check(!joined.first.has_device_allocation(), "multi unpack consumes device input");
            for (std::size_t i = 0; i < split.size(); ++i) {
                const int offset = i == 0 ? 0 : i == 1 ? 3 : 4;
                check(split[i].device_ownership() == Halide::Runtime::BufferDeviceOwnership::Cropped &&
                      split[i].raw_buffer()->device_interface == device && split[i].dim(0).min() == 0 &&
                      split[i].device_dirty() == (mode != 0) && !split[i].host_dirty() &&
                      split[i].data() == (original_host ? original_host + offset : nullptr),
                      "device views preserve ownership, flags and host offsets");
            }
            Buffer<float> replacement(1);
            replacement.fill(99);
            check(replacement.copy_to_device(device) == 0, "alias test upload");
            check(device->buffer_copy(nullptr, replacement.raw_buffer(), device, split[1].raw_buffer()) == 0 &&
                  split[1].device_sync() == 0, "write through device view");
            alias.set_device_dirty();
            auto alias_copy = vdsp::unpack_varlen(alias, {0});
            check(alias_copy[0].copy_to_host() == 0 && std::as_const(alias_copy[0])(3) == 99 &&
                  std::as_const(alias_copy[0])(2) == 3 && std::as_const(alias_copy[0])(4) == 5,
                  "device view writes reach parent at the correct offset");
            alias.reset();
            auto result = vdsp::pack_varlen(std::move(split));
            check(split.empty() && result.first.device_dirty(), "multi pack consumes device input");
            check(result.first.copy_to_host() == 0 && std::as_const(result.first)(8) == 9,
                  "device move round trip");
            auto views = vdsp::unpack_varlen(std::move(result.first), {0, 4});
            auto nested = vdsp::unpack_varlen(std::move(views[1]), {0, 2});
            views.clear();
            auto nested_copy = vdsp::pack_varlen(nested);
            check(nested_copy.first.copy_to_host() == 0 && nested_copy.first.width() == 5,
                  "nested device views retain original allocation");
            for (int i = 0; i < 5; ++i)
                check(std::as_const(nested_copy.first)(i) == i + 5, "nested device crop offsets");
        }
        Buffer<float> stale(2);
        stale.fill(1);
        check(stale.copy_to_device(device) == 0, "stale test upload");
        stale(0) = 2;
        invalid([&] { vdsp::unpack_varlen(stale, {0}); });
        invalid([&] { vdsp::pack_varlen<float>({stale}); });
        check(stale.copy_to_device(device) == 0, "explicit refresh");
        auto recovered = vdsp::unpack_varlen(stale, {0});
        check(recovered[0].copy_to_host() == 0 && std::as_const(recovered[0])(0) == 2,
              "recovery after stale-device rejection");
        auto failing_device = *device;
        failing_device.device_crop = [](void *context, const halide_buffer_t *, halide_buffer_t *) -> int {
            return context ? halide_error_code_device_crop_unsupported : halide_error_code_generic_error;
        };
        auto crop_source = stale;
        crop_source.raw_buffer()->device_interface = &failing_device;
        bool failed_crop = false;
        try {
            vdsp::detail::crop_varlen_buffer(crop_source, backend, 0, 1);
        } catch (const std::runtime_error &error) {
            failed_crop = std::string(error.what()).find(std::to_string(halide_error_code_device_crop_unsupported)) !=
                          std::string::npos;
        }
        check(failed_crop && crop_source.raw_buffer()->device_interface == &failing_device &&
              crop_source.raw_buffer()->device == stale.raw_buffer()->device,
              "crop failure uses call context and preserves source");
        crop_source.raw_buffer()->device_interface = device;
        auto recovered_views = vdsp::unpack_varlen(std::move(crop_source), {0, 1});
        check(recovered_views[0].has_device_allocation(), "crop recovery retains device");
    }
    if (!tested) std::puts("SKIP: no GPU backend built");
    return tested ? 0 : 77;
}
}  // namespace

int main(int argc, char **argv) {
    try {
        if (argc > 1 && std::string(argv[1]) == "--gpu") return gpu();
        roundTrip<float>();
        roundTrip<double>();
        roundTrip<std::int32_t>();
        roundTrip<std::uint32_t>();
        roundTrip<std::int64_t>();
        roundTrip<std::uint64_t>();
        moves<float>();
        moves<double>();
        moves<std::int32_t>();
        moves<std::uint32_t>();
        moves<std::int64_t>();
        moves<std::uint64_t>();
        contracts();
        std::puts("varlen utilities passed");
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}
