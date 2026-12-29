#pragma once

#include "buffer/buffer_storage.hpp"
#include "runtime/execution_scope.hpp"
#include "utils/validation.hpp"

#include <optional>

namespace vdsp::runtime {
template<Sample T>
Backend resolve(const char *op, const Buffer<T> &x, std::optional<Backend> requested) {
    if (!x.storage()) detail::invalid(op, "missing input buffer");
    const auto raw = x.storage()->descriptor();
    detail::require_1d_buffer(op, "input", raw, halide_type_of<T>());
    const auto active = requested ? *requested : buffer_backend(op, raw);
    if (requested) require_input(op, active, raw);
    if (active != Backend::Cpu && std::same_as<T, double>)
        detail::invalid(op, "GPU supports float samples only");
    return active;
}

inline void require_destination(const char *op, Backend backend, const detail::BufferStorage *dst) {
    if (!dst) detail::invalid(op, "missing destination");
    const auto raw = dst->descriptor();
    if (backend == Backend::Cpu) {
        if (!raw.host || raw.device || raw.device_dirty())
            detail::invalid(op, "CPU destination must be host-only");
    } else if (!raw.device || raw.device_interface != device_interface(backend)) {
        detail::invalid(op, "destination must reside on the selected GPU");
    }
}

template<Sample T>
void copy_back(const char *op, Backend backend, Buffer<T> &dst, const Buffer<T> &src) {
    auto *storage = dst.storage();
    detail::copy_varlen_buffer(op, backend, src.storage()->descriptor(), 0,
                               *storage->halide.raw_buffer(), 0, static_cast<int>(src.size()));
    storage->mark_written(backend != Backend::Cpu);
}
}  // namespace vdsp::runtime
