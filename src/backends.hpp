#pragma once

// Private factory functions for the concrete backends. Use lumen::make_backend instead.

#include "lumen/backend.hpp"

#include <memory>

namespace lumen::detail {

std::unique_ptr<Backend> make_cpu_backend(unsigned threads);

#ifdef LUMEN_HAS_CUDA
std::unique_ptr<Backend> make_cuda_backend();
#endif

}  // namespace lumen::detail
