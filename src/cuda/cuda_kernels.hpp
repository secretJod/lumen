#pragma once

// Plain-pointer interface to the CUDA code in cuda_kernels.cu. That file is compiled by nvcc as
// C++17, so this header must not need C++20 (no <span>, no lumen/backend.hpp). All pointers are
// device pointers unless the name says host. Every function throws lumen::Error on a CUDA error.

#include <cstddef>
#include <memory>

namespace lumen::cuda {

struct AttentionShape {
    int n_heads;
    int head_dim;
    int kv_dim;
    int kv_group;
};

// One CUDA stream and everything tied to it: all work is queued on that stream, downloads go through
// a pinned staging buffer, and attention keeps its scratch buffer here.
class Device {
public:
    Device();  // throws Error if there is no usable CUDA device
    ~Device();
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;

    float* alloc_zeroed(std::size_t count);
    void release(float* data) noexcept;
    void to_device(float* dst, const float* host_src, std::size_t count);
    void to_host(float* host_dst, const float* src, std::size_t count);  // waits for queued work
    void device_copy(float* dst, const float* src, std::size_t count);
    void synchronize();

    void rmsnorm(float* out, const float* x, const float* weight, int n, float eps);
    void matmul(float* out, const float* x, const float* w, int n, int d);
    void qkv(float* q, float* k, float* v, const float* x, const float* wq, const float* wk, const float* wv, int n,
             int dq, int dkv);
    void gate_up(float* gate, const float* x, const float* w1, const float* w3, int n, int d);
    void add_rmsnorm(float* x, const float* y, float* out, const float* weight, int n, float eps);
    void rope(float* q, float* k, int pos, int dim, int kv_dim, int head_dim, float theta);
    void attention(float* out, const float* q, const float* key_cache, const float* value_cache, int pos,
                   const AttentionShape& shape);
    void swiglu(float* gate, const float* up, std::size_t n);
    void add(float* x, const float* y, std::size_t n);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace lumen::cuda
