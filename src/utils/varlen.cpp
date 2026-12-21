#include "vdsp/varlen.hpp"
#include "varlen.hpp"
#include "runtime/runtime.hpp"
#include "validation.hpp"
#include <cstring>
#include <limits>
#include <stdexcept>

namespace vdsp::detail {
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
}  // namespace

Backend require_varlen_buffer(const char *op, const halide_buffer_t &buffer, halide_type_t type) {
    require_1d_buffer(op, "input", buffer, type);
    return runtime::buffer_backend(op, buffer);
}

void require_varlen_indices(const std::vector<std::size_t> &indices, int length) {
    require_indices("unpack_varlen", indices, length);
}

Halide::Runtime::Buffer<void> crop_varlen_buffer(Halide::Runtime::Buffer<void> source, Backend backend,
                                                 int start, int length) {
    Halide::Runtime::Buffer<void> result;
    if (backend == Backend::Cpu) {
        result = source.cropped(0, start, length);
    } else {
        const auto *device = source.raw_buffer()->device_interface;
        runtime::invoke_device("unpack_varlen", backend, [&](void *context) {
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
    return result;
}

void copy_varlen_buffer(const char *op, Backend backend, const halide_buffer_t &src, int src_start,
                        halide_buffer_t &dst, int dst_start, int length) {
    if (backend == Backend::Cpu) {
        const auto bytes = static_cast<std::size_t>(src.type.bytes());
        std::memcpy(dst.host + dst_start * bytes, src.host + src_start * bytes, length * bytes);
        dst.set_host_dirty(true);
        return;
    }
    const auto *device = src.device_interface;
    runtime::invoke_device(op, backend, [&](void *context) {
        int status = device->device_malloc(context, &dst, device);
        if (status) return status;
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
}  // namespace vdsp::detail

namespace vdsp {
using Halide::Runtime::Buffer;

template<VarlenSample T>
std::pair<Buffer<T>, std::vector<std::size_t>> pack_varlen(const std::vector<Buffer<T>> &x) {
    if (x.empty()) throw std::invalid_argument("vdsp::pack_varlen: empty batch");
    std::vector<std::size_t> indices;
    indices.reserve(x.size());
    std::size_t total = 0;
    Backend backend = Backend::Cpu;
    for (const auto &sequence : x) {
        const auto current =
            detail::require_varlen_buffer("pack_varlen", *sequence.raw_buffer(), halide_type_of<T>());
        if (indices.empty())
            backend = current;
        else if (current != backend)
            throw std::invalid_argument("vdsp::pack_varlen: inputs must use the same backend");
        const auto length = static_cast<std::size_t>(sequence.dim(0).extent());
        if (length > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()) - total)
            throw std::invalid_argument("vdsp::pack_varlen: packed length exceeds INT32_MAX");
        indices.push_back(total);
        total += length;
    }
    Buffer<T> packed(static_cast<int>(total));
    for (std::size_t i = 0; i < x.size(); ++i)
        detail::copy_varlen_buffer("pack_varlen", backend, *x[i].raw_buffer(), 0, *packed.raw_buffer(),
                                   static_cast<int>(indices[i]), x[i].dim(0).extent());
    return {std::move(packed), std::move(indices)};
}

template<VarlenSample T>
std::pair<Buffer<T>, std::vector<std::size_t>> pack_varlen(std::vector<Buffer<T>> &&x) {
    if (x.size() == 1) {
        detail::require_varlen_buffer("pack_varlen", *x.front().raw_buffer(), halide_type_of<T>());
        std::vector<std::size_t> indices{0};
        auto packed = std::move(x.front());
        x.clear();
        return {std::move(packed), std::move(indices)};
    }
    auto result = pack_varlen(std::as_const(x));
    x.clear();
    return result;
}

template<VarlenSample T>
std::vector<Buffer<T>> unpack_varlen(const Buffer<T> &x, const std::vector<std::size_t> &indices) {
    const auto backend =
        detail::require_varlen_buffer("unpack_varlen", *x.raw_buffer(), halide_type_of<T>());
    const auto total = static_cast<std::size_t>(x.dim(0).extent());
    detail::require_varlen_indices(indices, x.dim(0).extent());
    std::vector<Buffer<T>> sequences;
    sequences.reserve(indices.size());
    for (std::size_t i = 0; i < indices.size(); ++i) {
        const auto end = i + 1 < indices.size() ? indices[i + 1] : total;
        const auto length = end - indices[i];
        auto &sequence = sequences.emplace_back(static_cast<int>(length));
        detail::copy_varlen_buffer("unpack_varlen", backend, *x.raw_buffer(),
                                   static_cast<int>(indices[i]), *sequence.raw_buffer(), 0,
                                   static_cast<int>(length));
    }
    return sequences;
}

template<VarlenSample T>
std::vector<Buffer<T>> unpack_varlen(Buffer<T> &&x, const std::vector<std::size_t> &indices) {
    const auto backend =
        detail::require_varlen_buffer("unpack_varlen", *x.raw_buffer(), halide_type_of<T>());
    const int total = x.dim(0).extent();
    detail::require_varlen_indices(indices, total);
    std::vector<Buffer<T>> sequences;
    sequences.reserve(indices.size());
    if (indices.size() == 1) {
        sequences.push_back(std::move(x));
        return sequences;
    }
    for (std::size_t i = 0; i < indices.size(); ++i) {
        const int start = static_cast<int>(indices[i]);
        const int end = i + 1 < indices.size() ? static_cast<int>(indices[i + 1]) : total;
        sequences.emplace_back(detail::crop_varlen_buffer(x, backend, start, end - start));
    }
    x.reset();
    return sequences;
}

#define VDSP_INSTANTIATE_VARLEN(T)                                                                      \
    static_assert(sizeof(T) == halide_type_of<T>().bytes());                                            \
    template std::pair<Buffer<T>, std::vector<std::size_t>> pack_varlen<T>(                             \
        const std::vector<Buffer<T>> &);                                                                \
    template std::pair<Buffer<T>, std::vector<std::size_t>> pack_varlen<T>(std::vector<Buffer<T>> &&);  \
    template std::vector<Buffer<T>> unpack_varlen<T>(const Buffer<T> &,                                 \
                                                     const std::vector<std::size_t> &);                 \
    template std::vector<Buffer<T>> unpack_varlen<T>(Buffer<T> &&, const std::vector<std::size_t> &);

VDSP_INSTANTIATE_VARLEN(float)
VDSP_INSTANTIATE_VARLEN(double)
VDSP_INSTANTIATE_VARLEN(std::int32_t)
VDSP_INSTANTIATE_VARLEN(std::uint32_t)
VDSP_INSTANTIATE_VARLEN(std::int64_t)
VDSP_INSTANTIATE_VARLEN(std::uint64_t)

#undef VDSP_INSTANTIATE_VARLEN

}  // namespace vdsp
