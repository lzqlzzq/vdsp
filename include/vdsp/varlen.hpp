#pragma once

#include <HalideBuffer.h>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace vdsp {
// Scalar types with 4- or 8-byte elements; other types are rejected at compile time.
template<typename T>
concept VarlenSample = std::same_as<T, float> || std::same_as<T, double> ||
                       std::same_as<T, std::int32_t> || std::same_as<T, std::uint32_t> ||
                       std::same_as<T, std::int64_t> || std::same_as<T, std::uint64_t>;

// Nonempty, one-dimensional, contiguous, zero-based buffers. Outputs follow the
// input backend: a device allocation requires a current device copy, otherwise
// a current host copy is required. No implicit host/device transfers. All pack
// inputs must use the same backend. Lvalue outputs own independent storage;
// inputs and their residency flags are unchanged. Device copies finish on return.
// Empty batches/sequences, invalid layouts/indices and packed lengths exceeding
// INT32_MAX throw invalid_argument.
// Inputs must satisfy alignof(T). Views preserve natural element alignment,
// not stronger SIMD alignment. Backend-specific view alignment (including
// OpenCL sub-buffer offsets at kernel binding) remains the caller's contract;
// no additional runtime alignment checks are performed.
// Returns {concatenated samples, sequence starts}, without an end sentinel.
template<VarlenSample T>
std::pair<Halide::Runtime::Buffer<T>, std::vector<std::size_t>> pack_varlen(
    const std::vector<Halide::Runtime::Buffer<T>> &x);

// Consumes the batch after success. A single sequence transfers its allocation;
// multiple sequences still require a copy into one contiguous allocation.
template<VarlenSample T>
std::pair<Halide::Runtime::Buffer<T>, std::vector<std::size_t>> pack_varlen(
    std::vector<Halide::Runtime::Buffer<T>> &&x);

// indices must be nonempty, strictly increasing, start at 0 and end below
// x.length(). Each output is zero-based and does not alias x or other outputs.
template<VarlenSample T>
std::vector<Halide::Runtime::Buffer<T>> unpack_varlen(
    const Halide::Runtime::Buffer<T> &x, const std::vector<std::size_t> &indices);

// Consumes x after success without copying samples. Multiple sequences are
// disjoint, zero-based views retaining the original allocation and device.
// Existing aliases see writes; callers coordinate their independent dirty flags.
// External storage must outlive all views. Failure leaves x unchanged.
template<VarlenSample T>
std::vector<Halide::Runtime::Buffer<T>> unpack_varlen(
    Halide::Runtime::Buffer<T> &&x, const std::vector<std::size_t> &indices);
}  // namespace vdsp
