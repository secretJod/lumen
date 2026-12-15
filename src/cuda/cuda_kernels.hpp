#pragma once

// Plain-pointer interface to the CUDA code in cuda_kernels.cu. That file is compiled by nvcc as
// C++17, so this header must not need C++20 (no <span>, no lumen/backend.hpp). All pointers are
// device pointers unless the name says host. Every function throws lumen::Error on a CUDA error.

#include <cstddef>
#include <cstdint>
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

    void rmsnorm(float* out, const float* x, const float* weight, int n, float eps, int batch = 1);
    void matmul(float* out, const float* x, const float* w, int n, int d);
    void qkv(float* q, float* k, float* v, const float* x, const float* wq, const float* wk, const float* wv, int n,
             int dq, int dkv);
    void gate_up(float* gate, const float* x, const float* w1, const float* w3, int n, int d);
    void add_rmsnorm(float* x, const float* y, float* out, const float* weight, int n, float eps);
    // batch rows: q (batch, dim), k (batch, kv_dim), row t at position pos + t.
    void rope(float* q, float* k, int pos, int dim, int kv_dim, int head_dim, float theta, int batch = 1);
    // Row t of q and out is the token at position pos + t.
    void attention(float* out, const float* q, const float* key_cache, const float* value_cache, int pos,
                   const AttentionShape& shape, int batch = 1);
    // int8 weights: values (d * n bytes) and one scale per 32 weights; n % 32 == 0.
    void matmul_q8(float* out, const float* x, const std::int8_t* w, const float* scales, int n, int d);
    void dequantize_row(float* out, const std::int8_t* w, const float* scales, int row, int n);
    // x (batch, n), out (batch, d). w is float32 when wq is null, else int8 wq with scales.
    void matmul_batch(float* out, const float* x, const float* w, const std::int8_t* wq, const float* scales, int n,
                      int d, int batch);
    void swiglu(float* gate, const float* up, std::size_t n);
    void add(float* x, const float* y, std::size_t n);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace lumen::cuda
