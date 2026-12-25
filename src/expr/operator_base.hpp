#pragma once

#include "vdsp/buffer.hpp"

#include <cstddef>
#include <span>
#include <utility>

namespace vdsp::detail {

template<typename Derived>
struct OperatorBase {
    const Derived &self() const noexcept { return static_cast<const Derived &>(*this); }

    template<Sample T, typename... Args>
    void dispatch(Backend backend, Buffer<T> &out, const Buffer<T> &in, Args &&...args) const {
        self().run_single(backend, out, in, std::forward<Args>(args)...);
    }

    template<Sample T, typename... Args>
    void dispatch(Backend backend, Buffer<T> &out, const Buffer<T> &in,
                  std::span<const std::size_t> indices, Args &&...args) const {
        if (indices.size() <= 1) {
            self().run_single(backend, out, in, std::forward<Args>(args)...);
            return;
        }
        self().run_packed(backend, out, in, indices, std::forward<Args>(args)...);
    }
};

}  // namespace vdsp::detail
