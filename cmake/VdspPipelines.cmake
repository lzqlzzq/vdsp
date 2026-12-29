include_guard(GLOBAL)

# An installed package supplies the runtime symbols and the deployment targets.
if(DEFINED vdsp_COMPILATION)
    if(NOT DEFINED VDSP_COMPILATION)
        set(VDSP_COMPILATION "${vdsp_COMPILATION}")
    endif()
    foreach(option IN ITEMS GPU_BACKENDS AOT_TARGETS CUDA_CAPABILITY)
        set(VDSP_${option} "${vdsp_${option}}")
    endforeach()
endif()

function(vdsp_add_pipeline target)
    cmake_parse_arguments(PARSE_ARGV 1 arg "" "NAME;GENERATOR" "SOURCES")
    if(NOT arg_NAME OR NOT arg_SOURCES OR arg_UNPARSED_ARGUMENTS)
        message(FATAL_ERROR "Declare NAME and SOURCES for ${target}")
    endif()
    set(name "${arg_NAME}")
    if(NOT arg_GENERATOR)
        set(arg_GENERATOR vdsp_${name})
    endif()
    set_property(TARGET ${target} PROPERTY VDSP_GENERATOR_${name} "${arg_GENERATOR}")
    set(dir "${CMAKE_CURRENT_BINARY_DIR}/generated")
    file(MAKE_DIRECTORY "${dir}")
    target_include_directories(${target} PRIVATE "${dir}")
    target_compile_features(${target} PRIVATE cxx_std_20)
    if(NOT target STREQUAL "vdsp")
        target_link_libraries(${target} PRIVATE vdsp::vdsp)
    endif()
    set(header "${dir}/${name}_kernels.hpp")
    file(WRITE "${header}" "#pragma once\n#include <vdsp/backend.hpp>\n#include <HalideRuntime.h>\n#include <stdexcept>\n#include <type_traits>\n")
    if(VDSP_COMPILATION STREQUAL "JIT")
        file(WRITE "${dir}/vdsp_jit_support.hpp" [=[
#ifndef VDSP_JIT_SUPPORT_HPP
#define VDSP_JIT_SUPPORT_HPP

#include "vdsp/backend.hpp"
#include <Halide.h>
#include <map>
#include <mutex>
#include <stdexcept>

namespace vdsp::runtime {
inline Halide::Target generator_target(Backend backend) {
    if (!backend_enabled(backend)) throw std::invalid_argument("vdsp: backend not built");
    auto target = Halide::get_host_target();
    switch (backend) {
    case Backend::Cpu:
        break;
    case Backend::Metal:
        target.set_feature(Halide::Target::Metal);
        break;
    case Backend::Cuda:
        target.set_feature(Halide::Target::CUDA);
        break;
    case Backend::OpenCL:
        target.set_feature(Halide::Target::OpenCL);
        break;
    }
    return target;
}

// Keep a separate slot for each generated variant and C++ sample type.
class JitGeneratorSlot {
    std::mutex mutex_;
    std::map<Backend, Halide::Callable> entries_;

public:
    const Halide::Callable &get(Backend backend, const char *name,
                                const Halide::GeneratorParamsMap &params) {
        std::lock_guard lock(mutex_);
        if (auto it = entries_.find(backend); it != entries_.end()) return it->second;
        try {
            Halide::GeneratorContext context(generator_target(backend));
            auto gen = Halide::Internal::GeneratorRegistry::create(name, context);
            if (!gen) throw std::runtime_error(std::string("vdsp: unknown generator ") + name);
            gen->set_generatorparam_values(params);
            auto fn = gen->compile_to_callable();
            return entries_.emplace(backend, std::move(fn)).first->second;
        } catch (const Halide::Error &e) {
            throw std::runtime_error(std::string("vdsp: JIT compilation failed for ") + name + ": " +
                                     e.what());
        }
    }
};

// Adapt the opaque invocation context to the Halide callable ABI.
struct JitKernel {
    const Halide::Callable &fn;

    template<typename... Args> int operator()(void *context, Args... args) const {
        try {
#ifdef VDSP_EXTERNAL_JIT
            // The installed AOT library uses a different runtime and context ABI.
            (void)context;
            return fn(args...);
#else
            return fn(static_cast<Halide::JITUserContext *>(context), args...);
#endif
        } catch (const Halide::Error &e) {
            throw std::runtime_error(std::string("vdsp: JIT execution failed: ") + e.what());
        }
    }
};
}  // namespace vdsp::runtime
#endif
]=])
        list(POP_FRONT arg_SOURCES source)
        get_filename_component(source "${source}" ABSOLUTE)
        set(definition "namespace vdsp::kernels::detail { void anchor_${name}() {} }\n")
        get_target_property(target_type ${target} TYPE)
        if(target_type STREQUAL "STATIC_LIBRARY")
            # Keep the registration and its referenced anchor in the same archive member.
            set(wrapper "${dir}/${name}_jit_gen.cpp")
            file(WRITE "${wrapper}" "#include \"${source}\"\n${definition}")
            target_sources(${target} PRIVATE "${wrapper}" ${arg_SOURCES})
        else()
            set(anchor "${dir}/${name}_jit_anchor.cpp")
            file(WRITE "${anchor}" "${definition}")
            target_sources(${target} PRIVATE "${source}" "${anchor}" ${arg_SOURCES})
        endif()
        target_link_libraries(${target} PRIVATE Halide::Halide)
        if(DEFINED vdsp_COMPILATION)
            target_compile_definitions(${target} PRIVATE VDSP_EXTERNAL_JIT)
        endif()
        file(APPEND "${header}" "#include \"vdsp_jit_support.hpp\"\nnamespace vdsp::kernels::detail { void anchor_${name}(); }\n")
    elseif(VDSP_COMPILATION STREQUAL "AOT")
        add_halide_generator(${name}_generator SOURCES ${arg_SOURCES})
        target_compile_features(${name}_generator PRIVATE cxx_std_20)
        target_include_directories(${name}_generator PRIVATE
            $<TARGET_PROPERTY:vdsp::vdsp,INTERFACE_INCLUDE_DIRECTORIES>)
        if(NOT TARGET vdsp_runtime)
            add_library(vdsp_runtime INTERFACE)
            target_link_libraries(vdsp_runtime INTERFACE vdsp::vdsp)
        endif()
        if(NOT target STREQUAL "vdsp")
            # Multi-target wrappers require a hidden, unprefixed CPU feature probe.
            target_sources(${target} PRIVATE "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/VdspFeatureProbe.cpp")
        endif()
    else()
        message(FATAL_ERROR "VDSP_COMPILATION must be AOT or JIT")
    endif()
endfunction()

function(vdsp_add_pipeline_variant target operator variant)
    cmake_parse_arguments(PARSE_ARGV 3 arg "" "" "CPU_TYPES;GPU_TYPES;PARAMS")
    if(arg_UNPARSED_ARGUMENTS OR NOT arg_CPU_TYPES)
        message(FATAL_ERROR "${operator}/${variant}: declare CPU_TYPES, optional GPU_TYPES and PARAMS")
    endif()
    get_target_property(generator ${target} VDSP_GENERATOR_${operator})
    if(NOT generator)
        message(FATAL_ERROR "Call vdsp_add_pipeline for ${operator} first")
    endif()
    set(params "")
    foreach(param IN LISTS arg_PARAMS)
        if(NOT param MATCHES "^([^=]+)=(.*)$")
            message(FATAL_ERROR "Expected key=value in ${param}")
        endif()
        string(APPEND params ", {\"${CMAKE_MATCH_1}\", \"${CMAKE_MATCH_2}\"}")
    endforeach()
    set(header "${CMAKE_CURRENT_BINARY_DIR}/generated/${operator}_kernels.hpp")
    set(includes "")
    set(cases "")
    set(typed_cases "")
    set(first_kernel "")
    foreach(backend IN ITEMS cpu ${VDSP_GPU_BACKENDS})
        set(types ${arg_GPU_TYPES})
        set(targets ${VDSP_AOT_TARGETS})
        if(backend STREQUAL "cpu")
            set(types ${arg_CPU_TYPES})
            set(enum Cpu)
        else()
            list(GET VDSP_AOT_TARGETS -1 targets)
            list(TRANSFORM targets APPEND "-${backend}")
            if(backend STREQUAL "cuda")
                set(enum Cuda)
                list(TRANSFORM targets APPEND "-cuda_capability_${VDSP_CUDA_CAPABILITY}")
            elseif(backend STREQUAL "metal")
                set(enum Metal)
            else()
                set(enum OpenCL)
            endif()
        endif()
        list(TRANSFORM targets APPEND "-user_context")
        foreach(type IN LISTS types)
            if(NOT type MATCHES "^(float|int|uint)([0-9]+)$")
                message(FATAL_ERROR "Unsupported scalar type: ${type}")
            endif()
            set(code "halide_type_${CMAKE_MATCH_1}")
            set(bits "${CMAKE_MATCH_2}")
            if(type STREQUAL "float32")
                set(cxx_type "float")
            elseif(type STREQUAL "float64")
                set(cxx_type "double")
            else()
                set(cxx_type "${CMAKE_MATCH_1}${bits}_t")
            endif()
            if(VDSP_COMPILATION STREQUAL "JIT")
                if(NOT (DEFINED vdsp_COMPILATION AND NOT backend STREQUAL "cpu"))
                    string(APPEND typed_cases "    if constexpr (std::is_same_v<SampleT, ${cxx_type}>) { if (backend == Backend::${enum}) return {slot.get(backend, \"${generator}\", {{\"sample_type\", \"${type}\"}${params}})}; }\n")
                endif()
                continue()
            endif()
            set(kernel "vdsp_${operator}_${backend}_${type}_${variant}")
            add_halide_library(${kernel} FROM ${operator}_generator GENERATOR ${generator}
                USE_RUNTIME vdsp_runtime TARGETS ${targets}
                OUTPUT_DIR "${CMAKE_CURRENT_BINARY_DIR}/generated"
                PARAMS sample_type=${type} ${arg_PARAMS}
                    runtime_prefixes.import=vdsp_rt_ runtime_prefixes.internal=vdsp_rt_internal_)
            target_link_libraries(${target} PRIVATE ${kernel})
            if(NOT first_kernel)
                set(first_kernel "${kernel}")
            endif()
            string(APPEND includes "#include \"${kernel}.h\"\n")
            string(APPEND cases "    if (backend == Backend::${enum} && type == halide_type_t{${code}, ${bits}}) return &${kernel};\n")

        endforeach()
    endforeach()
    set(fn "${operator}_${variant}")
    set(error "    throw std::invalid_argument(\"vdsp::${operator}: unsupported backend/type for ${variant}\");\n")
    file(APPEND "${header}" "${includes}namespace vdsp::kernels {\n")
    if(VDSP_COMPILATION STREQUAL "JIT")
        file(APPEND "${header}" "template<typename SampleT>\ninline runtime::JitKernel ${fn}(Backend backend) {\n    detail::anchor_${operator}();\n    static runtime::JitGeneratorSlot slot;\n${typed_cases}${error}}\n")
    else()
        file(APPEND "${header}" "inline auto ${fn}(Backend backend, halide_type_t type) -> decltype(&${first_kernel}) {\n${cases}${error}}\n")
        file(APPEND "${header}" "template<typename SampleT>\ninline auto ${fn}(Backend backend) {\n    return ${fn}(backend, halide_type_of<SampleT>());\n}\n")
    endif()
    file(APPEND "${header}" "}  // namespace vdsp::kernels\n")
endfunction()
