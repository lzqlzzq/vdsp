#pragma once

#include "vdsp/buffer.hpp"
#include <HalideBuffer.h>

#include <cstdint>
#include <memory>
#include <vector>

namespace vdsp::detail {

struct RootAllocation {
    // Declare vecHolder before rootHalide so rootHalide releases device/host
    // references before an adopted std::vector is destroyed.
    std::shared_ptr<void> vecHolder;
    Halide::Runtime::Buffer<void> rootHalide;
    std::int32_t rootExtent = 0;
    std::uint64_t deviceId = 0;
};

struct BufferStorage {
    Halide::Runtime::Buffer<void> halide;
    std::shared_ptr<RootAllocation> root;
    std::int32_t rootOffset = 0;
    std::int32_t rootExtent = 0;
    std::uint64_t rootDeviceId = 0;
    bool nonOwningExternal = false;

    bool is_uniquely_owned() const noexcept {
        return !nonOwningExternal && root && root.use_count() == 1 &&
               rootOffset == 0 && halide.dimensions() == 1 &&
               halide.dim(0).extent() == rootExtent;
    }

    void sync_root_device() noexcept {
        if (root && rootOffset == 0 && halide.dimensions() == 1 &&
            halide.dim(0).extent() == rootExtent && halide.has_device_allocation()) {
            const auto dev = halide.raw_buffer()->device;
            if (root->deviceId == 0 || root->deviceId == dev) {
                root->rootHalide = halide;
                root->deviceId = dev;
                rootDeviceId = dev;
            }
        }
    }

    template<BufferElement T>
    Halide::Runtime::Buffer<T> to_typed() const {
        return Halide::Runtime::Buffer<T>(halide);
    }

    template<BufferElement T>
    void update_from(const Halide::Runtime::Buffer<T> &typed) {
        halide = typed;
        sync_root_device();
    }

    template<BufferElement T>
    static Buffer<T> wrap(T *data, std::size_t size, BufferStorage *storage) noexcept {
        return Buffer<T>(data, size, storage);
    }

    // Non-owning read-only view over an existing BufferStorage for internal executor dispatch.
    // The caller must guarantee the referenced BufferStorage outlives the returned Buffer<T>
    // and never escapes execute_plan.
    template<BufferElement T>
    static Buffer<T> wrap_borrowed(const BufferStorage *storage) noexcept {
        Buffer<T> buf(nullptr, 0, nullptr);
        if (!storage) return buf;
        auto *mut = const_cast<BufferStorage *>(storage);
        buf.data_ = reinterpret_cast<T *>(mut->halide.data());
        buf.size_ = static_cast<std::size_t>(mut->halide.dim(0).extent());
        buf.storage_ = std::unique_ptr<BufferStorage, void (*)(BufferStorage *)>(
            mut, [](BufferStorage *) noexcept {});
        return buf;
    }

    template<BufferElement T>
    static Buffer<T> make_empty() noexcept {
        return Buffer<T>(nullptr, 0, nullptr);
    }

    template<BufferElement T>
    static Buffer<T> adopt_halide(Halide::Runtime::Buffer<T> &&hb) {
        const auto extent = hb.dim(0).extent();
        auto *data = hb.data();
        auto rootAlloc = std::make_shared<RootAllocation>();
        rootAlloc->rootHalide = hb;
        rootAlloc->rootExtent = extent;
        rootAlloc->deviceId = hb.has_device_allocation() ? hb.raw_buffer()->device : 0;

        auto *storage = new BufferStorage();
        storage->halide = std::move(hb);
        storage->root = std::move(rootAlloc);
        storage->rootOffset = 0;
        storage->rootExtent = extent;
        storage->rootDeviceId = storage->root->deviceId;
        storage->nonOwningExternal = false;
        return Buffer<T>(data, static_cast<std::size_t>(extent), storage);
    }

    template<BufferElement T>
    static PackedBuffer<T> make_packed(Buffer<T> &&buf, std::vector<std::size_t> &&indices) {
        return PackedBuffer<T>(std::move(buf), std::move(indices));
    }

    template<BufferElement T>
    static void set_packed_indices(PackedBuffer<T> &pb, std::vector<std::size_t> indices) noexcept {
        pb.indices_ = std::move(indices);
    }
};

Halide::Runtime::Buffer<void> crop_varlen_buffer(Halide::Runtime::Buffer<void> source,
                                                 Backend backend, int start, int length);

void copy_varlen_buffer(const char *op, Backend backend, const halide_buffer_t &src, int src_start,
                        halide_buffer_t &dst, int dst_start, int length);

bool buffers_alias(const BufferStorage *a, const BufferStorage *b) noexcept;

}  // namespace vdsp::detail
