#pragma once

#include "runtime/runtime.hpp"
#include "vdsp/backend.hpp"
#include <HalideBuffer.h>

#include <utility>
#include <vector>

namespace vdsp::detail {

// Retains per-stage uploaded metadata and temporary device buffers across an
// ordered GPU stream until a single terminal device_sync completes. On early
// exit (exception), drains any enqueued device work before destroying buffers.
class ExecutionFrame {
public:
    explicit ExecutionFrame(Backend backend) noexcept : backend_(backend) {}

    ExecutionFrame(const ExecutionFrame &) = delete;
    ExecutionFrame &operator=(const ExecutionFrame &) = delete;

    ~ExecutionFrame() noexcept {
        if (backend_ != Backend::Cpu && !synced_ && lastOutput_.has_device_allocation()) {
            auto *raw = lastOutput_.raw_buffer();
            if (raw->device && raw->device_interface) {
                raw->device_interface->device_sync(nullptr, raw);
            }
        }
    }

    Backend backend() const noexcept { return backend_; }

    template<typename T>
    void retain(Halide::Runtime::Buffer<T> buf) {
        if (backend_ != Backend::Cpu) {
            retained_.emplace_back(std::move(buf));
        }
    }

    template<typename T>
    void record_output(const Halide::Runtime::Buffer<T> &out) {
        if (backend_ != Backend::Cpu) {
            lastOutput_ = out;
            synced_ = false;
        }
    }

    void sync(const char *op, halide_buffer_t *finalOutput) {
        if (backend_ != Backend::Cpu) {
            runtime::finish(op, backend_, finalOutput);
            synced_ = true;
        }
    }

private:
    Backend backend_;
    bool synced_ = true;
    Halide::Runtime::Buffer<void> lastOutput_;
    std::vector<Halide::Runtime::Buffer<void>> retained_;
};

}  // namespace vdsp::detail
