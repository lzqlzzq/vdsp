#include "core/buffer/buffer_storage.hpp"
#include "core/runtime/runtime.hpp"
#include "core/utils/validation.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

namespace vdsp::detail {

void release_storage(BufferStorage *p) noexcept {
    delete p;
}

namespace {

// Buffer::cropped has no context argument; forward its device call through ours.
struct CropInterface : halide_device_interface_t {
    const halide_device_interface_t *original;
    void *context;
    mutable int status = 0;

    static int crop(void *, const halide_buffer_t *src, halide_buffer_t *dst) {
        const auto &bridge = *static_cast<const CropInterface *>(src->device_interface);
        // Restore the local source before cropped() retains it as the view owner.
        const_cast<halide_buffer_t *>(src)->device_interface = bridge.original;
        bridge.status = bridge.original->device_crop(bridge.context, src, dst);
        if (bridge.status) {
            if (dst->device) bridge.original->device_release_crop(bridge.context, dst);
            dst->device = 0;
            dst->device_interface = nullptr;
        }
        return bridge.status;
    }
};

std::int32_t validate_size(const char *op, std::size_t size) {
    if (size == 0 || size > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
        invalid(op, "buffer size must be in [1, INT32_MAX]");
    }
    return static_cast<std::int32_t>(size);
}

Backend device_backend_of(const char *op, const halide_buffer_t &buf) {
    for (const auto backend : {Backend::Metal, Backend::Cuda, Backend::OpenCL}) {
        if (backend_enabled(backend) && buf.device_interface == device_interface(backend)) {
            return backend;
        }
    }
    invalid(op, "unknown device interface");
}

Backend require_valid_buffer(const char *op, const BufferStorage *storage, halide_type_t type) {
    if (!storage) invalid(op, "cannot use a moved-from buffer");
    const auto raw = storage->descriptor();
    require_1d_buffer(op, "buffer", raw, type);
    return runtime::buffer_backend(op, raw);
}

template<BufferElement T>
Buffer<T> make_owned_uninitialized(std::size_t size) {
    const auto extent = validate_size("Buffer", size);
    Halide::Runtime::Buffer<T> hb(extent);
    hb.set_host_dirty(true);
    return BufferStorage::adopt_halide(std::move(hb));
}

template<BufferElement T>
Buffer<T> make_view_from_storage(const BufferStorage &src, Backend backend, int start, int length) {
    Halide::Runtime::Buffer<void> cropped =
        (start == 0 && length == src.halide.dim(0).extent())
            ? src.halide
            : crop_varlen_buffer(src.halide, backend, start, length);

    auto *storage = new BufferStorage();
    storage->halide = std::move(cropped);
    storage->root = src.root;
    storage->root->viewsCreated.store(true, std::memory_order_relaxed);
    storage->rootOffset = src.rootOffset + start;
    storage->rootExtent = src.rootExtent;
    storage->rootDeviceId = src.rootDeviceId;
    storage->nonOwningExternal = src.nonOwningExternal;
    T *data = reinterpret_cast<T *>(storage->halide.data());
    return BufferStorage::wrap<T>(data, static_cast<std::size_t>(length), storage);
}

template<BufferElement T>
Buffer<T> pack_sequences_impl(std::span<const Buffer<T>> sequences, bool inplace,
                              std::vector<std::size_t> &indicesOut) {
    if (sequences.empty()) invalid("PackedBuffer", "empty sequence batch");
    std::vector<std::size_t> indices;
    indices.reserve(sequences.size());
    std::size_t total = 0;
    Backend backend = Backend::Cpu;
    for (const auto &seq : sequences) {
        const auto current =
            require_valid_buffer("PackedBuffer", seq.storage(), halide_type_of<T>());
        if (indices.empty()) {
            backend = current;
        } else if (current != backend) {
            invalid("PackedBuffer", "all sequences must reside on the same backend");
        }
        const auto len = seq.size();
        if (len > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()) - total) {
            invalid("PackedBuffer", "packed length exceeds INT32_MAX");
        }
        indices.push_back(total);
        total += len;
    }

    if (inplace) {
        if (sequences.size() == 1) {
            indicesOut = std::move(indices);
            return make_view_from_storage<T>(*sequences[0].storage(), backend, 0,
                                             static_cast<int>(total));
        }

        const auto *first = sequences[0].storage();
        bool sameRootContiguous = (first->root != nullptr);
        if (sameRootContiguous) {
            std::int32_t expectedOffset = first->rootOffset;
            for (const auto &seq : sequences) {
                const auto *st = seq.storage();
                if (st->root != first->root || st->rootOffset != expectedOffset) {
                    sameRootContiguous = false;
                    break;
                }
                if (backend != Backend::Cpu) {
                    if (st->rootDeviceId == 0 || st->rootDeviceId != first->root->deviceId ||
                        !first->root->rootHalide.has_device_allocation() ||
                        first->root->rootHalide.raw_buffer()->device != st->rootDeviceId ||
                        first->root->rootHalide.raw_buffer()->device_interface !=
                            device_interface(backend)) {
                        sameRootContiguous = false;
                        break;
                    }
                }
                expectedOffset += static_cast<std::int32_t>(seq.size());
            }
        }

        if (sameRootContiguous) {
            auto view = first->root->rootHalide;
            // A sibling may have uploaded the root after these CPU views
            // were created. Repacking must preserve their selected backend.
            if (backend == Backend::Cpu && view.has_device_allocation()) {
                view.set_device_dirty(false);
                view.device_deallocate();
            }
            if (first->rootOffset != 0 || static_cast<int>(total) != first->rootExtent) {
                view = crop_varlen_buffer(std::move(view), backend, first->rootOffset,
                                          static_cast<int>(total));
            }
            if (backend == Backend::Cpu) {
                bool anyHostDirty = false;
                for (const auto &seq : sequences) anyHostDirty |= seq.host_dirty();
                view.set_device_dirty(false);
                view.set_host_dirty(anyHostDirty);
            } else {
                bool anyDevDirty = false;
                for (const auto &seq : sequences) anyDevDirty |= seq.device_dirty();
                view.set_host_dirty(false);
                view.set_device_dirty(anyDevDirty);
            }
            auto *storage = new BufferStorage();
            storage->halide = std::move(view);
            storage->root = first->root;
            storage->rootOffset = first->rootOffset;
            storage->rootExtent = first->rootExtent;
            storage->rootDeviceId = first->rootDeviceId;
            storage->nonOwningExternal = first->nonOwningExternal;
            T *data = reinterpret_cast<T *>(storage->halide.data());
            indicesOut = std::move(indices);
            return BufferStorage::wrap<T>(data, total, storage);
        }

        // Check contiguous external host pointers on CPU.
        bool externalContiguous = (backend == Backend::Cpu && first->nonOwningExternal);
        if (externalContiguous) {
            const T *expectedPtr = sequences[0].data();
            for (const auto &seq : sequences) {
                if (!seq.storage()->nonOwningExternal || seq.data() != expectedPtr) {
                    externalContiguous = false;
                    break;
                }
                expectedPtr += seq.size();
            }
        }
        if (externalContiguous) {
            indicesOut = std::move(indices);
            return Buffer<T>(const_cast<T *>(sequences[0].data()), total, true);
        }

        invalid("PackedBuffer", "inplace packing requires contiguous adjacent slices");
    }

    // Copy path on active backend.
    Buffer<T> packed = make_owned_uninitialized<T>(total);
    auto *dstRaw = packed.storage()->halide.raw_buffer();
    for (std::size_t i = 0; i < sequences.size(); ++i) {
        copy_varlen_buffer("PackedBuffer", backend, sequences[i].storage()->descriptor(), 0,
                           *dstRaw, static_cast<int>(indices[i]),
                           static_cast<int>(sequences[i].size()));
    }
    if (backend != Backend::Cpu) {
        packed.storage()->mark_written(true);
    }
    indicesOut = std::move(indices);
    return packed;
}

}  // namespace

Halide::Runtime::Buffer<void> crop_varlen_buffer(Halide::Runtime::Buffer<void> source, Backend backend,
                                                 int start, int length) {
    Halide::Runtime::Buffer<void> result;
    if (backend == Backend::Cpu) {
        result = source.cropped(0, start, length);
    } else {
        const auto *device = source.raw_buffer()->device_interface;
        runtime::invoke_device("PackedBuffer::unpack", backend, [&](void *context) {
            CropInterface bridge;
            static_cast<halide_device_interface_t &>(bridge) = *device;
            bridge.original = device;
            bridge.context = context;
            bridge.device_crop = CropInterface::crop;
            source.raw_buffer()->device_interface = &bridge;
            try {
                result = source.cropped(0, start, length);
            } catch (...) {
                source.raw_buffer()->device_interface = device;
                throw;
            }
            source.raw_buffer()->device_interface = device;
            if (bridge.status) return bridge.status;
            return result.has_device_allocation() ? 0 : halide_error_code_device_crop_failed;
        });
    }
    // set_min() drops the device handle; the crop already contains its offset.
    result.raw_buffer()->dim[0].min = 0;
    if (result.has_device_allocation()) {
        Halide::Runtime::Buffer<void> initRef(result);
    }
    return result;
}

void copy_varlen_buffer(const char *op, Backend backend, const halide_buffer_t &src, int src_start,
                        halide_buffer_t &dst, int dst_start, int length) {
    if (backend == Backend::Cpu) {
        const auto bytes = static_cast<std::size_t>(src.type.bytes());
        std::memcpy(dst.host + static_cast<std::size_t>(dst_start) * bytes,
                    src.host + static_cast<std::size_t>(src_start) * bytes,
                    static_cast<std::size_t>(length) * bytes);
        dst.set_host_dirty(true);
        return;
    }
    dst.set_host_dirty(false);
    const auto *device = src.device_interface;
    runtime::invoke_device(op, backend, [&](void *context) {
        int status = 0;
        if (!dst.device) {
            status = device->device_malloc(context, &dst, device);
            if (status) return status;
        }
        halide_dimension_t shape{dst_start, length, 1, 0};
        halide_buffer_t crop{};
        crop.type = dst.type;
        crop.dimensions = 1;
        crop.dim = &shape;
        status = device->device_crop(context, &dst, &crop);
        if (status) {
            if (crop.device) device->device_release_crop(context, &crop);
            return status;
        }
        // The crop already carries its device offset; align only its coordinates.
        shape.min = src_start;
        auto source = src;
        source.host = nullptr;
        status = device->buffer_copy(context, &source, device, &crop);
        const int sync_status = device->device_sync(context, &dst);
        const int release_status = device->device_release_crop(context, &crop);
        if (status) return status;
        if (sync_status) return sync_status;
        if (release_status) return release_status;
        dst.set_device_dirty(true);
        return 0;
    });
}

bool DirtyRanges::overlaps(int begin, int end) const {
    auto intersects = [&](Range r) { return begin < r.end && r.begin < end; };
    if (ranges_.empty()) return intersects(first_);
    return std::ranges::any_of(ranges_, intersects);
}

void DirtyRanges::add(int begin, int end) {
    if (ranges_.empty()) {
        if (first_.end == 0) {
            first_ = {begin, end};
            return;
        }
        if (begin <= first_.end && first_.begin <= end) {
            first_ = {std::min(first_.begin, begin), std::max(first_.end, end)};
            return;
        }
        ranges_.push_back(first_);
        first_ = {};
    }
    auto it = std::ranges::find_if(ranges_, [&](Range r) { return r.end >= begin; });
    if (it == ranges_.end() || it->begin > end) {
        ranges_.insert(it, {begin, end});
        return;
    }
    it->begin = std::min(it->begin, begin);
    it->end = std::max(it->end, end);
    auto next = it + 1;
    while (next != ranges_.end() && next->begin <= it->end) {
        it->end = std::max(it->end, next->end);
        ++next;
    }
    ranges_.erase(it + 1, next);
}

void DirtyRanges::subtract(int begin, int end) {
    if (ranges_.empty()) {
        if (begin >= first_.end || end <= first_.begin) return;
        if (first_.begin < begin && end < first_.end) {
            ranges_ = {{first_.begin, begin}, {end, first_.end}};
            first_ = {};
        } else if (first_.begin < begin) {
            first_.end = begin;
        } else if (end < first_.end) {
            first_.begin = end;
        } else {
            first_ = {};
        }
        return;
    }
    for (auto it = ranges_.begin(); it != ranges_.end() && it->begin < end; ++it) {
        if (it->end <= begin) continue;
        if (it->begin < begin && end < it->end) {
            it = ranges_.insert(it, {it->begin, begin});
            (it + 1)->begin = end;
            return;
        }
        if (it->begin < begin) it->end = begin;
        else it->begin = std::min(end, it->end);
    }
    std::erase_if(ranges_, [](Range r) { return r.begin == r.end; });
}

void BufferStorage::reconcile(halide_buffer_t &raw) const {
    const int end = rootOffset + raw.dim[0].extent;
    std::lock_guard lock(root->mutex);
    const bool host = root->hostDirtyRanges.overlaps(rootOffset, end);
    const bool device = root->deviceDirtyRanges.overlaps(rootOffset, end);
    if (host && device) invalid("Buffer", "synchronize disjoint host and device edits through their views");
    raw.set_host_dirty(host);
    raw.set_device_dirty(device);
}

void BufferStorage::refresh_flags() {
    halide.raw_buffer()->flags = descriptor().flags;
}

void BufferStorage::mark_written(bool device) {
    const int end = rootOffset + halide.dim(0).extent();
    std::lock_guard lock(root->mutex);
    auto &dirty = device ? root->deviceDirtyRanges : root->hostDirtyRanges;
    auto &clean = device ? root->hostDirtyRanges : root->deviceDirtyRanges;
    dirty.add(rootOffset, end);
    clean.subtract(rootOffset, end);
    halide.raw_buffer()->set_host_dirty(!device);
    halide.raw_buffer()->set_device_dirty(device);
    if (device && !rootDeviceId && is_full_view()) {
        // Raw device copies can attach an allocation without a C++ refcount.
        root->rootHalide = halide;
        rootDeviceId = root->deviceId = halide.raw_buffer()->device;
    }
}

void BufferStorage::mark_copied(bool toDevice) {
    std::lock_guard lock(root->mutex);
    auto &ranges = toDevice ? root->hostDirtyRanges : root->deviceDirtyRanges;
    ranges.subtract(rootOffset, rootOffset + halide.dim(0).extent());
    if (toDevice) halide.set_host_dirty(false);
    else halide.set_device_dirty(false);
    if (halide.has_device_allocation() && !rootDeviceId && is_full_view()) {
        root->rootHalide = halide;
        rootDeviceId = root->deviceId = halide.raw_buffer()->device;
    }
}

void BufferStorage::attach_device(Backend backend) {
    if (halide.has_device_allocation()) return;
    std::lock_guard lock(root->mutex);
    auto &owner = root->rootHalide;
    const auto *iface = device_interface(backend);
    if (!owner.has_device_allocation()) {
        if (is_full_view() && !root->viewsCreated.load(std::memory_order_relaxed)) {
            return;  // The sole uploader can allocate directly in copy_to_device.
        }
        // A CPU slice uploaded first must share a backing allocation with
        // future uploads of sibling slices. Leave other samples on the host.
        runtime::invoke_device("Buffer::copy_to_device", backend, [&](void *ctx) {
            return owner.device_malloc(iface, ctx);
        });
        root->deviceId = owner.raw_buffer()->device;
        root->hostDirtyRanges.add(0, rootExtent);
    }
    if (owner.raw_buffer()->device_interface != iface) invalid("Buffer", "device backend mismatch");
    const int extent = halide.dim(0).extent();
    halide = is_full_view() ? owner : crop_varlen_buffer(owner, backend, rootOffset, extent);
    rootDeviceId = root->deviceId;
    halide.raw_buffer()->set_host_dirty(root->hostDirtyRanges.overlaps(rootOffset, rootOffset + extent));
    halide.raw_buffer()->set_device_dirty(root->deviceDirtyRanges.overlaps(rootOffset, rootOffset + extent));
}

bool buffers_alias(const BufferStorage *a, const BufferStorage *b) noexcept {
    if (!a || !b) return false;
    if (a == b) return true;
    if (a->root && a->root == b->root) {
        const std::int64_t a0 = a->rootOffset;
        const std::int64_t a1 = a0 + a->halide.dim(0).extent();
        const std::int64_t b0 = b->rootOffset;
        const std::int64_t b1 = b0 + b->halide.dim(0).extent();
        return a0 < b1 && b0 < a1;
    }
    const auto *ra = a->halide.raw_buffer();
    const auto *rb = b->halide.raw_buffer();
    if (ra->host && rb->host) {
        const auto a0 = reinterpret_cast<std::uintptr_t>(ra->host);
        const auto a1 = a0 + static_cast<std::uintptr_t>(ra->dim[0].extent) * ra->type.bytes();
        const auto b0 = reinterpret_cast<std::uintptr_t>(rb->host);
        const auto b1 = b0 + static_cast<std::uintptr_t>(rb->dim[0].extent) * rb->type.bytes();
        if (a0 < b1 && b0 < a1) return true;
    }
    if (ra->device && rb->device && ra->device_interface == rb->device_interface &&
        ra->device == rb->device) {
        return true;
    }
    return false;
}

}  // namespace vdsp::detail

namespace vdsp {

template<BufferElement T>
Buffer<T>::Buffer(T *data, std::size_t size, detail::BufferStorage *storage) noexcept
    : data_(data), size_(size), storage_(storage, &detail::release_storage) {}

template<BufferElement T>
Buffer<T>::Buffer(std::size_t size) {
    *this = detail::make_owned_uninitialized<T>(size);
}

template<BufferElement T>
Buffer<T>::Buffer(std::size_t size, T fillValue) : Buffer(size) {
    fill(fillValue);
}

template<BufferElement T>
Buffer<T>::Buffer(std::initializer_list<T> values) : Buffer(values.size()) {
    std::copy(values.begin(), values.end(), data_);
    storage_->halide.set_host_dirty(true);
}

template<BufferElement T>
Buffer<T>::Buffer(std::span<const T> values) : Buffer(values.size()) {
    std::memcpy(data_, values.data(), values.size() * sizeof(T));
    storage_->halide.set_host_dirty(true);
}

template<BufferElement T>
Buffer<T>::Buffer(std::vector<T> &&values) {
    const auto extent = detail::validate_size("Buffer", values.size());
    auto holder = std::make_shared<std::vector<T>>(std::move(values));
    Halide::Runtime::Buffer<T> hb(holder->data(), extent);
    hb.set_host_dirty(true);
    *this = detail::BufferStorage::adopt_halide(std::move(hb));
    storage_->root->vecHolder = std::move(holder);
}

template<BufferElement T>
Buffer<T>::Buffer(const T *data, std::size_t size) {
    if (!data) detail::invalid("Buffer", "null data pointer");
    *this = Buffer(std::span<const T>(data, size));
}

template<BufferElement T>
Buffer<T>::Buffer(T *data, std::size_t size, bool inplace) {
    if (!data) detail::invalid("Buffer", "null data pointer");
    const auto extent = detail::validate_size("Buffer", size);
    if (!inplace) {
        *this = Buffer(std::span<const T>(data, size));
        return;
    }
    Halide::Runtime::Buffer<T> hb(data, extent);
    hb.set_host_dirty(true);
    // External memory still needs a shared device owner for derived views.
    *this = detail::BufferStorage::adopt_halide(std::move(hb));
    storage_->nonOwningExternal = true;
}

template<BufferElement T>
Buffer<T>::Buffer(std::span<T> values, bool inplace)
    : Buffer(values.data(), values.size(), inplace) {}

template<BufferElement T>
Buffer<T>::Buffer(const Buffer &other) {
    const auto activeBackend =
        detail::require_valid_buffer("Buffer", other.storage_.get(), halide_type_of<T>());
    Buffer<T> copy = detail::make_owned_uninitialized<T>(other.size_);
    auto *dstRaw = copy.storage_->halide.raw_buffer();
    detail::copy_varlen_buffer("Buffer", activeBackend, other.storage_->descriptor(), 0,
                               *dstRaw, 0, static_cast<int>(other.size_));
    if (activeBackend != Backend::Cpu) {
        copy.storage_->mark_written(true);
    }
    *this = std::move(copy);
}

template<BufferElement T>
Buffer<T> &Buffer<T>::operator=(const Buffer &other) {
    if (this == &other) return *this;
    Buffer<T> copy(other);
    *this = std::move(copy);
    return *this;
}

template<BufferElement T>
Buffer<T>::Buffer(Buffer &&other) noexcept
    : data_(std::exchange(other.data_, nullptr)),
      size_(std::exchange(other.size_, 0)),
      storage_(std::move(other.storage_)) {}

template<BufferElement T>
Buffer<T> &Buffer<T>::operator=(Buffer &&other) noexcept {
    if (this == &other) return *this;
    data_ = std::exchange(other.data_, nullptr);
    size_ = std::exchange(other.size_, 0);
    storage_ = std::move(other.storage_);
    return *this;
}

template<BufferElement T>
void Buffer<T>::fill(T value) {
    if (!storage_) detail::invalid("Buffer::fill", "cannot fill a moved-from buffer");
    if (!data_) detail::invalid("Buffer::fill", "buffer has no host storage");
    set_host_dirty();
    std::fill_n(data_, size_, value);
}

template<BufferElement T>
Backend Buffer<T>::backend() const {
    return detail::require_valid_buffer("Buffer::backend", storage_.get(), halide_type_of<T>());
}

template<BufferElement T>
bool Buffer<T>::has_device_allocation() const noexcept {
    return storage_ && storage_->halide.has_device_allocation();
}

template<BufferElement T>
bool Buffer<T>::host_dirty() const {
    return storage_ && storage_->descriptor().host_dirty();
}

template<BufferElement T>
bool Buffer<T>::device_dirty() const {
    return storage_ && storage_->descriptor().device_dirty();
}

template<BufferElement T>
void Buffer<T>::set_host_dirty(bool dirty) {
    if (!storage_) return;
    if (!dirty) {
        storage_->mark_copied(true);
        return;
    }
    if (device_dirty()) detail::invalid("Buffer::set_host_dirty", "download device edits first");
    storage_->mark_written(false);
}

template<BufferElement T>
Buffer<T> &Buffer<T>::copy_to_device(Backend targetBackend) & {
    if (!storage_) detail::invalid("Buffer::copy_to_device", "cannot upload a moved-from buffer");
    if (targetBackend == Backend::Cpu) {
        detail::invalid("Buffer::copy_to_device", "target backend must be a GPU backend");
    }
    if (!backend_enabled(targetBackend)) {
        detail::invalid("Buffer::copy_to_device", "backend not included in this build");
    }
    const auto *iface = device_interface(targetBackend);
    storage_->refresh_flags();
    storage_->attach_device(targetBackend);
    auto *raw = storage_->halide.raw_buffer();
    if (!raw->host) detail::invalid("Buffer::copy_to_device", "buffer has no host storage");
    if (raw->device && raw->device_interface != iface) {
        detail::invalid("Buffer::copy_to_device",
                        "buffer already has a device allocation on another backend");
    }
    if (!raw->device) raw->set_host_dirty(true);
    runtime::invoke_device("Buffer::copy_to_device", targetBackend, [&](void *ctx) {
        return storage_->halide.copy_to_device(iface, ctx);
    });
    storage_->mark_copied(true);
    return *this;
}

template<BufferElement T>
Buffer<T> Buffer<T>::copy_to_device(Backend backend) && {
    copy_to_device(backend);
    return std::move(*this);
}

template<BufferElement T>
Buffer<T> Buffer<T>::copy_to_host() && {
    copy_to_host();
    return std::move(*this);
}

template<BufferElement T>
Buffer<T> &Buffer<T>::copy_to_host() & {
    if (!storage_) detail::invalid("Buffer::copy_to_host", "cannot download a moved-from buffer");
    storage_->refresh_flags();
    if (!storage_->halide.has_device_allocation() && storage_->halide.device_dirty()) {
        const auto &owner = storage_->root->rootHalide;
        storage_->attach_device(detail::device_backend_of("Buffer::copy_to_host", *owner.raw_buffer()));
    }
    auto *raw = storage_->halide.raw_buffer();
    if (!raw->device) return *this;
    const auto activeBackend = detail::device_backend_of("Buffer::copy_to_host", *raw);
    runtime::invoke_device("Buffer::copy_to_host", activeBackend, [&](void *ctx) {
        return storage_->halide.copy_to_host(ctx);
    });
    storage_->mark_copied(false);
    return *this;
}

template<BufferElement T>
void Buffer<T>::device_free() {
    if (!storage_ || !storage_->halide.has_device_allocation()) return;
    auto &st = *storage_;
    if (!st.is_full_view() || st.root.use_count() != 1 ||
        st.halide.device_ownership() != Halide::Runtime::BufferDeviceOwnership::Allocated) {
        detail::invalid("Buffer::device_free", "cannot free device memory of a shared or cropped view");
    }
    st.refresh_flags();
    auto *raw = st.halide.raw_buffer();
    const auto backend = detail::device_backend_of("Buffer::device_free", *raw);
    st.root->rootHalide = Halide::Runtime::Buffer<void>();
    runtime::invoke_device("Buffer::device_free", backend, [&](void *ctx) {
        return st.halide.device_free(ctx);
    });
    st.rootDeviceId = st.root->deviceId = 0;
    st.halide.set_device_dirty(false);
    if (raw->host) st.mark_written(false);
    st.root->rootHalide = st.halide;
}

// ---------------- PackedBuffer<T> ----------------

template<BufferElement T>
PackedBuffer<T>::PackedBuffer(std::span<const Buffer<T>> sequences, bool inplace)
    : buffer_(detail::BufferStorage::make_empty<T>()) {
    buffer_ = detail::pack_sequences_impl<T>(sequences, inplace, indices_);
}

template<BufferElement T>
PackedBuffer<T>::PackedBuffer(std::initializer_list<Buffer<T>> sequences, bool inplace)
    : PackedBuffer(std::span<const Buffer<T>>(sequences.begin(), sequences.size()), inplace) {}

template<BufferElement T>
PackedBuffer<T>::PackedBuffer(std::initializer_list<std::initializer_list<T>> sequences)
    : buffer_(detail::BufferStorage::make_empty<T>()) {
    if (sequences.size() == 0) detail::invalid("PackedBuffer", "empty sequence batch");
    std::vector<std::size_t> idx;
    idx.reserve(sequences.size());
    std::size_t total = 0;
    for (const auto &seq : sequences) {
        if (seq.size() == 0) detail::invalid("PackedBuffer", "each sequence must be non-empty");
        if (seq.size() > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()) - total) {
            detail::invalid("PackedBuffer", "packed length exceeds INT32_MAX");
        }
        idx.push_back(total);
        total += seq.size();
    }
    Buffer<T> buf(total);
    std::size_t pos = 0;
    for (const auto &seq : sequences) {
        std::copy(seq.begin(), seq.end(), buf.data() + pos);
        pos += seq.size();
    }
    buf.set_host_dirty(true);
    buffer_ = std::move(buf);
    indices_ = std::move(idx);
}

template<BufferElement T>
PackedBuffer<T>::PackedBuffer(std::vector<Buffer<T>> &&sequences, bool inplace)
    : buffer_(detail::BufferStorage::make_empty<T>()) {
    if (sequences.empty()) detail::invalid("PackedBuffer", "empty sequence batch");
    if (sequences.size() == 1) {
        detail::require_valid_buffer("PackedBuffer", sequences[0].storage(), halide_type_of<T>());
        buffer_ = std::move(sequences[0]);
        indices_ = {0};
        sequences.clear();
        return;
    }
    std::vector<std::size_t> idx;
    Buffer<T> packed = detail::pack_sequences_impl<T>(
        std::span<const Buffer<T>>(sequences.data(), sequences.size()), inplace, idx);
    buffer_ = std::move(packed);
    indices_ = std::move(idx);
    sequences.clear();
}

template<BufferElement T>
PackedBuffer<T>::PackedBuffer(const Buffer<T> &contiguous, std::vector<std::size_t> indices)
    : buffer_(detail::BufferStorage::make_empty<T>()) {
    detail::require_valid_buffer("PackedBuffer", contiguous.storage(), halide_type_of<T>());
    detail::require_indices("PackedBuffer", indices, static_cast<std::int32_t>(contiguous.size()));
    buffer_ = Buffer<T>(contiguous);
    indices_ = std::move(indices);
}

template<BufferElement T>
PackedBuffer<T>::PackedBuffer(const Buffer<T> &contiguous, std::initializer_list<std::size_t> indices)
    : PackedBuffer(contiguous, std::vector<std::size_t>(indices)) {}

template<BufferElement T>
PackedBuffer<T>::PackedBuffer(Buffer<T> &&contiguous, std::vector<std::size_t> indices)
    : buffer_(detail::BufferStorage::make_empty<T>()) {
    detail::require_valid_buffer("PackedBuffer", contiguous.storage(), halide_type_of<T>());
    detail::require_indices("PackedBuffer", indices, static_cast<std::int32_t>(contiguous.size()));
    buffer_ = std::move(contiguous);
    indices_ = std::move(indices);
}

template<BufferElement T>
PackedBuffer<T>::PackedBuffer(Buffer<T> &&contiguous, std::initializer_list<std::size_t> indices)
    : PackedBuffer(std::move(contiguous), std::vector<std::size_t>(indices)) {}

template<BufferElement T>
PackedBuffer<T>::PackedBuffer(const T *contiguousData, std::size_t totalSize,
                              std::vector<std::size_t> indices)
    : buffer_(detail::BufferStorage::make_empty<T>()) {
    const auto extent = detail::validate_size("PackedBuffer", totalSize);
    detail::require_indices("PackedBuffer", indices, extent);
    buffer_ = Buffer<T>(contiguousData, totalSize);
    indices_ = std::move(indices);
}

template<BufferElement T>
PackedBuffer<T>::PackedBuffer(T *contiguousData, std::size_t totalSize,
                              std::vector<std::size_t> indices, bool inplace)
    : buffer_(detail::BufferStorage::make_empty<T>()) {
    const auto extent = detail::validate_size("PackedBuffer", totalSize);
    detail::require_indices("PackedBuffer", indices, extent);
    buffer_ = Buffer<T>(contiguousData, totalSize, inplace);
    indices_ = std::move(indices);
}

template<BufferElement T>
std::vector<Buffer<T>> PackedBuffer<T>::unpack(bool inplace) const & {
    const auto activeBackend =
        detail::require_valid_buffer("PackedBuffer::unpack", buffer_.storage(), halide_type_of<T>());
    const auto total = static_cast<std::int32_t>(buffer_.size());
    detail::require_indices("PackedBuffer::unpack", indices_, total);

    std::vector<Buffer<T>> out;
    out.reserve(indices_.size());
    if (inplace) {
        for (std::size_t i = 0; i < indices_.size(); ++i) {
            const int start = static_cast<int>(indices_[i]);
            const int end =
                i + 1 < indices_.size() ? static_cast<int>(indices_[i + 1]) : static_cast<int>(total);
            out.push_back(detail::make_view_from_storage<T>(*buffer_.storage(), activeBackend, start,
                                                            end - start));
        }
        return out;
    }

    const auto srcRaw = buffer_.storage()->descriptor();
    for (std::size_t i = 0; i < indices_.size(); ++i) {
        const int start = static_cast<int>(indices_[i]);
        const int end =
            i + 1 < indices_.size() ? static_cast<int>(indices_[i + 1]) : static_cast<int>(total);
        const int length = end - start;
        Buffer<T> slice = detail::make_owned_uninitialized<T>(static_cast<std::size_t>(length));
        auto *dstRaw = slice.storage()->halide.raw_buffer();
        detail::copy_varlen_buffer("PackedBuffer::unpack", activeBackend, srcRaw, start, *dstRaw, 0,
                                   length);
        if (activeBackend != Backend::Cpu) {
            slice.storage()->mark_written(true);
        }
        out.push_back(std::move(slice));
    }
    return out;
}

template<BufferElement T>
std::vector<Buffer<T>> PackedBuffer<T>::unpack(bool inplace) && {
    const auto activeBackend =
        detail::require_valid_buffer("PackedBuffer::unpack", buffer_.storage(), halide_type_of<T>());
    const auto total = static_cast<std::int32_t>(buffer_.size());
    detail::require_indices("PackedBuffer::unpack", indices_, total);

    if (!inplace) {
        return std::as_const(*this).unpack(false);
    }
    if (indices_.size() == 1) {
        std::vector<Buffer<T>> out;
        out.reserve(1);
        out.push_back(std::move(buffer_));
        indices_.clear();
        return out;
    }
    std::vector<Buffer<T>> out;
    out.reserve(indices_.size());
    for (std::size_t i = 0; i < indices_.size(); ++i) {
        const int start = static_cast<int>(indices_[i]);
        const int end =
            i + 1 < indices_.size() ? static_cast<int>(indices_[i + 1]) : static_cast<int>(total);
        out.push_back(detail::make_view_from_storage<T>(*buffer_.storage(), activeBackend, start,
                                                        end - start));
    }
    buffer_ = detail::BufferStorage::make_empty<T>();
    indices_.clear();
    return out;
}

template<BufferElement T>
std::size_t PackedBuffer<T>::sequence_length(std::size_t seq) const {
    if (seq >= indices_.size()) {
        throw std::out_of_range("vdsp::PackedBuffer::sequence_length: sequence index out of range");
    }
    const std::size_t end = seq + 1 < indices_.size() ? indices_[seq + 1] : buffer_.size();
    if (indices_.front() != 0 || indices_.back() >= buffer_.size() || end <= indices_[seq]) {
        detail::invalid("PackedBuffer::sequence_length", "sequence starts do not fit the buffer");
    }
    return end - indices_[seq];
}

#define VDSP_INSTANTIATE_BUFFER(T)                                                                      \
    static_assert(sizeof(T) == halide_type_of<T>().bytes());                                            \
    template class Buffer<T>;                                                                           \
    template class PackedBuffer<T>;

VDSP_INSTANTIATE_BUFFER(float)
VDSP_INSTANTIATE_BUFFER(double)
VDSP_INSTANTIATE_BUFFER(std::int32_t)
VDSP_INSTANTIATE_BUFFER(std::uint32_t)
VDSP_INSTANTIATE_BUFFER(std::int64_t)
VDSP_INSTANTIATE_BUFFER(std::uint64_t)

#undef VDSP_INSTANTIATE_BUFFER

}  // namespace vdsp
