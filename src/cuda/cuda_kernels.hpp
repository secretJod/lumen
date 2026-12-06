#pragma once

// Plain-pointer interface to the CUDA code in cuda_kernels.cu. That file is compiled by nvcc as
// C++17, so this header must not need C++20 (no <span>, no lumen/backend.hpp). All pointers are
// device pointers unless the name says host. Every function throws lumen::Error on a CUDA error.

#include <cstddef>

namespace lumen::cuda {

// Throws Error if there is no usable CUDA device.
void require_device();

float* alloc_zeroed(std::size_t count);
void release(float* data) noexcept;
void to_device(float* dst, const float* host_src, std::size_t count);
void to_host(float* host_dst, const float* src, std::size_t count);
void device_copy(float* dst, const float* src, std::size_t count);
void synchronize();

void rmsnorm(float* out, const float* x, const float* weight, int n, float eps);
void matmul(float* out, const float* x, const float* w, int n, int d);
void rope(float* q, float* k, int pos, int dim, int kv_dim, int head_dim, float theta);

struct AttentionShape {
    int n_heads;
    int head_dim;
    int kv_dim;
    int kv_group;
};
void attention(float* out, const float* q, const float* key_cache, const float* value_cache, int pos,
               const AttentionShape& shape);

void swiglu(float* gate, const float* up, std::size_t n);
void add(float* x, const float* y, std::size_t n);

}  // namespace lumen::cuda
