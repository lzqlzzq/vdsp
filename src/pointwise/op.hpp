#pragma once

#include "expr/primitive.hpp"

#include <cstdint>
#include <span>

namespace vdsp::detail {

struct PointwiseUnaryParams {
    double alpha = 1.0;
    double gamma = 0.0;
    std::int32_t op = 0;
};

struct PointwiseBinaryParams {
    double alpha = 1.0;
    double beta = 0.0;
    double gamma = 0.0;
    std::int32_t op = 0;
};

}  // namespace vdsp::detail
