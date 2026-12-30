#pragma once

#include <vdsp/buffer.hpp>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace parity {

using Args = std::unordered_map<std::string, std::string>;

inline Args parse_args(int argc, char **argv) {
    Args args;
    for (int i = 1; i < argc; ++i) {
        std::string key = argv[i];
        if (key.rfind("--", 0) != 0) {
            throw std::invalid_argument("Unexpected positional argument: " + key);
        }
        if (key == "--probe-gpu") {
            args[key] = "1";
            continue;
        }
        if (i + 1 >= argc) {
            throw std::invalid_argument("Missing value for " + key);
        }
        args[key] = argv[++i];
    }
    return args;
}

inline std::string require(const Args &args, const std::string &key) {
    auto it = args.find(key);
    if (it == args.end()) throw std::invalid_argument("Missing required option " + key);
    return it->second;
}

inline std::optional<std::string> optional_arg(const Args &args, const std::string &key) {
    auto it = args.find(key);
    if (it == args.end()) return std::nullopt;
    return it->second;
}

inline std::vector<std::size_t> parse_starts(const std::string &csv) {
    std::vector<std::size_t> result;
    std::stringstream ss(csv);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) result.push_back(std::stoull(item));
    }
    return result;
}

inline std::optional<vdsp::Backend> first_gpu_backend() {
    for (auto b : {vdsp::Backend::Metal, vdsp::Backend::Cuda, vdsp::Backend::OpenCL}) {
        if (vdsp::backend_enabled(b)) return b;
    }
    return std::nullopt;
}

inline const char *backend_name(vdsp::Backend b) {
    switch (b) {
    case vdsp::Backend::Cpu: return "cpu";
    case vdsp::Backend::Cuda: return "cuda";
    case vdsp::Backend::Metal: return "metal";
    case vdsp::Backend::OpenCL: return "opencl";
    }
    return "unknown";
}

inline std::optional<vdsp::Backend> select_backend(const Args &args) {
    const auto name = optional_arg(args, "--backend").value_or("cpu");
    if (name == "cpu") return vdsp::Backend::Cpu;
    if (name == "gpu") return first_gpu_backend();
    throw std::invalid_argument("Unknown backend: " + name);
}

template<typename T>
std::vector<T> read_binary(const std::string &path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) throw std::runtime_error("Cannot open input file: " + path);
    const auto bytes = in.tellg();
    if (bytes < 0 || static_cast<std::size_t>(bytes) % sizeof(T) != 0) {
        throw std::runtime_error("Invalid binary file size: " + path);
    }
    std::vector<T> data(static_cast<std::size_t>(bytes) / sizeof(T));
    in.seekg(0);
    if (!data.empty() && !in.read(reinterpret_cast<char *>(data.data()), bytes)) {
        throw std::runtime_error("Failed reading input file: " + path);
    }
    return data;
}

template<typename T>
void write_binary(const std::string &path, const T *ptr, std::size_t count) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) throw std::runtime_error("Cannot open output file: " + path);
    if (count > 0 &&
        !out.write(reinterpret_cast<const char *>(ptr),
                   static_cast<std::streamsize>(count * sizeof(T)))) {
        throw std::runtime_error("Failed writing output file: " + path);
    }
}

template<typename T>
void write_starts(const std::string &path, const std::vector<T> &starts) {
    std::vector<std::uint64_t> values(starts.begin(), starts.end());
    write_binary(path, values.data(), values.size());
}

template<vdsp::Sample T>
void verify_same_bits(const vdsp::Buffer<T> &a, const vdsp::Buffer<T> &b, const char *label) {
    if (a.size() != b.size()) throw std::runtime_error(std::string(label) + ": length mismatch");
    if (a.size() > 0 && std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) != 0) {
        throw std::runtime_error(std::string(label) + ": in-place/alloc mismatch");
    }
}

template<vdsp::Sample T>
void upload_if_gpu(vdsp::Buffer<T> &buf, vdsp::Backend backend) {
    if (backend != vdsp::Backend::Cpu) buf.copy_to_device(backend);
}

template<vdsp::Sample T>
void upload_if_gpu(vdsp::PackedBuffer<T> &buf, vdsp::Backend backend) {
    if (backend != vdsp::Backend::Cpu) buf.copy_to_device(backend);
}

template<vdsp::Sample T>
void download_if_gpu(vdsp::Buffer<T> &buf, vdsp::Backend backend) {
    if (backend != vdsp::Backend::Cpu) {
        if (!buf.device_dirty() || buf.backend() != backend) {
            throw std::runtime_error("GPU output residency or dirty flag mismatch");
        }
        buf.copy_to_host();
    }
}

template<vdsp::Sample T>
void download_if_gpu(vdsp::PackedBuffer<T> &buf, vdsp::Backend backend) {
    if (backend != vdsp::Backend::Cpu) {
        if (!buf.buffer().device_dirty() || buf.backend() != backend) {
            throw std::runtime_error("GPU packed output residency or dirty flag mismatch");
        }
        buf.copy_to_host();
    }
}

}  // namespace parity
