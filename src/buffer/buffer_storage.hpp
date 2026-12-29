#pragma once

#include "vdsp/buffer.hpp"
#include <HalideBuffer.h>

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <vector>

namespace vdsp::detail {

// Sorted, disjoint half-open sample intervals. Only a view boundary can
// split an interval. Keep the common whole-allocation case allocation-free.
class DirtyRanges {
public:
    void add(int begin, int end);
    void subtract(int begin, int end);
    bool overlaps(int begin, int end) const;

private:
    struct Range { int begin, end; };
    Range first_{0, 0};
    std::vector<Range> ranges_;  // Replaces first_ when fragmented.
};

struct RootAllocation {
    // Declare vecHolder before rootHalide so rootHalide releases device/host
    // references before an adopted std::vector is destroyed.
    std::shared_ptr<void> vecHolder;
    Halide::Runtime::Buffer<void> rootHalide;
    // Once a view exists, it can leave this descriptor stale even after
    // its destruction. Concurrent read-only unpack calls can set this bit.
    std::atomic<bool> viewsCreated{false};
    std::uint64_t deviceId = 0;
    std::mutex mutex;
    DirtyRanges hostDirtyRanges;
    DirtyRanges deviceDirtyRanges;
};

struct BufferStorage {
    Halide::Runtime::Buffer<void> halide;
    std::shared_ptr<RootAllocation> root;
    std::int32_t rootOffset = 0;
    std::int32_t rootExtent = 0;
    std::uint64_t rootDeviceId = 0;
    bool nonOwningExternal = false;

    bool is_full_view() const noexcept {
        return rootOffset == 0 && halide.dim(0).extent() == rootExtent;
    }

    // Read flags into a local descriptor. Concurrent evaluations must never
    // write flags or initialize a lazy device refcount on a shared input.
    halide_buffer_t descriptor() const {
        auto raw = *halide.raw_buffer();
        if (root->viewsCreated.load(std::memory_order_relaxed)) reconcile(raw);
        return raw;
    }
    void reconcile(halide_buffer_t &raw) const;
    void mark_written(bool device);
    void mark_copied(bool toDevice);
    void attach_device(Backend backend);
    void refresh_flags();

    template<BufferElement T>
    Halide::Runtime::Buffer<T> to_typed() const {
        Halide::Runtime::Buffer<T> typed(halide);
        if (root->viewsCreated.load(std::memory_order_relaxed)) reconcile(*typed.raw_buffer());
        return typed;
    }

    template<BufferElement T>
    void update_from(const Halide::Runtime::Buffer<T> &typed) {
        halide = typed;
        mark_written(typed.device_dirty());
    }

    template<BufferElement T>
    static Buffer<T> wrap(T *data, std::size_t size, BufferStorage *storage) noexcept {
        return Buffer<T>(data, size, storage);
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
        // This first copy initializes Halide's device reference counter.
        rootAlloc->rootHalide = hb;
        rootAlloc->deviceId = hb.has_device_allocation() ? hb.raw_buffer()->device : 0;

        if (hb.host_dirty()) rootAlloc->hostDirtyRanges.add(0, extent);
        if (hb.device_dirty()) rootAlloc->deviceDirtyRanges.add(0, extent);
        auto *storage = new BufferStorage();
        storage->halide = std::move(hb);
        storage->root = std::move(rootAlloc);
        storage->rootOffset = 0;
        storage->rootExtent = extent;
        storage->rootDeviceId = storage->root->deviceId;
        storage->nonOwningExternal = false;
        return Buffer<T>(data, static_cast<std::size_t>(extent), storage);
    }
};

Halide::Runtime::Buffer<void> crop_varlen_buffer(Halide::Runtime::Buffer<void> source,
                                                 Backend backend, int start, int length);

void copy_varlen_buffer(const char *op, Backend backend, const halide_buffer_t &src, int src_start,
                        halide_buffer_t &dst, int dst_start, int length);

bool buffers_alias(const BufferStorage *a, const BufferStorage *b) noexcept;

}  // namespace vdsp::detail
