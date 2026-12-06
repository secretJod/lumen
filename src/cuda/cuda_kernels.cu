// CUDA kernels for the forward pass. Correct first, not tuned yet: every launch runs on the default
// stream, so kernels run in order and a blocking cudaMemcpy to the host waits for all of them.

#include "cuda_kernels.hpp"

#include "lumen/config.hpp"

#include <cuda_runtime.h>

#include <string>

#define LUMEN_CUDA_CHECK(call) ::lumen::cuda::check((call), #call, __FILE__, __LINE__)

namespace lumen::cuda {

namespace {

void check(cudaError_t status, const char* what, const char* file, int line) {
    if (status != cudaSuccess) {
        throw Error(std::string("CUDA error at ") + file + ":" + std::to_string(line) + ": " + what + ": " +
                    cudaGetErrorString(status));
    }
}

// Kernel launches report configuration errors through cudaGetLastError.
#define LUMEN_CUDA_CHECK_LAUNCH() LUMEN_CUDA_CHECK(cudaGetLastError())

constexpr int kWarp = 32;
constexpr int kBlock = 256;  // threads per block for the reductions and elementwise kernels

__device__ float warp_sum(float v) {
    for (int offset = kWarp / 2; offset > 0; offset /= 2) {
        v += __shfl_down_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ float warp_max(float v) {
    for (int offset = kWarp / 2; offset > 0; offset /= 2) {
        v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, offset));
    }
    return v;
}

// Sum over the whole block; every thread gets the result. blockDim.x must be a multiple of 32.
__device__ float block_sum(float v, float* shared) {
    const int lane = threadIdx.x % kWarp;
    const int warp = threadIdx.x / kWarp;
    v = warp_sum(v);
    __syncthreads();  // shared may still be in use by a previous reduction
    if (lane == 0) shared[warp] = v;
    __syncthreads();
    const int warps = blockDim.x / kWarp;
    v = threadIdx.x < warps ? shared[threadIdx.x] : 0.0f;
    if (warp == 0) {
        v = warp_sum(v);
        if (lane == 0) shared[0] = v;
    }
    __syncthreads();
    return shared[0];
}

__device__ float block_max(float v, float* shared) {
    const int lane = threadIdx.x % kWarp;
    const int warp = threadIdx.x / kWarp;
    v = warp_max(v);
    __syncthreads();
    if (lane == 0) shared[warp] = v;
    __syncthreads();
    const int warps = blockDim.x / kWarp;
    v = threadIdx.x < warps ? shared[threadIdx.x] : -INFINITY;
    if (warp == 0) {
        v = warp_max(v);
        if (lane == 0) shared[0] = v;
    }
    __syncthreads();
    return shared[0];
}

// One block. out may alias x: every read of x finishes before the reduction returns.
__global__ void rmsnorm_kernel(float* out, const float* x, const float* weight, int n, float eps) {
    __shared__ float shared[kWarp];
    float ss = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) ss += x[i] * x[i];
    ss = block_sum(ss, shared);
    const float scale = 1.0f / sqrtf(ss / static_cast<float>(n) + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) out[i] = weight[i] * (scale * x[i]);
}

// One warp per output row: lanes stride across the row, then a shuffle reduction.
__global__ void matmul_kernel(float* out, const float* x, const float* w, int n, int d) {
    const int row = blockIdx.x * (blockDim.x / kWarp) + threadIdx.x / kWarp;
    const int lane = threadIdx.x % kWarp;
    if (row >= d) return;  // whole warps exit together, so the shuffles stay full
    const float* wr = w + static_cast<std::size_t>(row) * static_cast<std::size_t>(n);
    float sum = 0.0f;
    for (int j = lane; j < n; j += kWarp) sum += wr[j] * x[j];
    sum = warp_sum(sum);
    if (lane == 0) out[row] = sum;
}

// One thread per (even, odd) pair of q; the first kv_dim / 2 threads also rotate k.
__global__ void rope_kernel(float* q, float* k, int pos, int dim, int kv_dim, int head_dim, float theta) {
    const int i = 2 * (blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= dim) return;
    const int pair = i % head_dim;
    const float freq = 1.0f / powf(theta, static_cast<float>(pair) / static_cast<float>(head_dim));
    const float angle = static_cast<float>(pos) * freq;
    const float c = cosf(angle);
    const float s = sinf(angle);
    const float q0 = q[i], q1 = q[i + 1];
    q[i] = q0 * c - q1 * s;
    q[i + 1] = q0 * s + q1 * c;
    if (i < kv_dim) {
        const float k0 = k[i], k1 = k[i + 1];
        k[i] = k0 * c - k1 * s;
        k[i + 1] = k0 * s + k1 * c;
    }
}

// One block per query head. Scores for positions 0..pos live in dynamic shared memory.
__global__ void attention_kernel(float* out, const float* q, const float* key_cache, const float* value_cache,
                                 int pos, int head_dim, int kv_dim, int kv_group) {
    extern __shared__ float scores[];
    __shared__ float shared[kWarp];
    const int h = blockIdx.x;
    const int positions = pos + 1;
    const float* qh = q + h * head_dim;
    const int kv_offset = (h / kv_group) * head_dim;
    const float scale = 1.0f / sqrtf(static_cast<float>(head_dim));

    float local_max = -INFINITY;
    for (int t = threadIdx.x; t < positions; t += blockDim.x) {
        const float* kt = key_cache + static_cast<std::size_t>(t) * kv_dim + kv_offset;
        float s = 0.0f;
        for (int i = 0; i < head_dim; ++i) s += qh[i] * kt[i];
        s *= scale;
        scores[t] = s;
        local_max = fmaxf(local_max, s);
    }
    const float max = block_max(local_max, shared);

    float local_sum = 0.0f;
    for (int t = threadIdx.x; t < positions; t += blockDim.x) {
        const float e = expf(scores[t] - max);
        scores[t] = e;
        local_sum += e;
    }
    const float sum = block_sum(local_sum, shared);  // also syncs, so every score is written

    for (int i = threadIdx.x; i < head_dim; i += blockDim.x) {
        float acc = 0.0f;
        for (int t = 0; t < positions; ++t) {
            acc += scores[t] * value_cache[static_cast<std::size_t>(t) * kv_dim + kv_offset + i];
        }
        out[h * head_dim + i] = acc / sum;
    }
}

__global__ void swiglu_kernel(float* gate, const float* up, std::size_t n) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        const float g = gate[i];
        gate[i] = g / (1.0f + expf(-g)) * up[i];
    }
}

__global__ void add_kernel(float* x, const float* y, std::size_t n) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) x[i] += y[i];
}

unsigned blocks_for(std::size_t n, int per_block) {
    return static_cast<unsigned>((n + static_cast<std::size_t>(per_block) - 1) / static_cast<std::size_t>(per_block));
}

}  // namespace

void require_device() {
    int count = 0;
    const cudaError_t status = cudaGetDeviceCount(&count);
    if (status != cudaSuccess || count == 0) {
        throw Error(std::string("cuda backend: no usable CUDA device (") +
                    (status != cudaSuccess ? cudaGetErrorString(status) : "device count is 0") + ")");
    }
}

float* alloc_zeroed(std::size_t count) {
    void* p = nullptr;
    if (count == 0) return nullptr;
    LUMEN_CUDA_CHECK(cudaMalloc(&p, count * sizeof(float)));
    const cudaError_t status = cudaMemset(p, 0, count * sizeof(float));
    if (status != cudaSuccess) {
        cudaFree(p);
        LUMEN_CUDA_CHECK(status);
    }
    return static_cast<float*>(p);
}

void release(float* data) noexcept { cudaFree(data); }  // cannot throw from a destructor; errors ignored

void to_device(float* dst, const float* host_src, std::size_t count) {
    if (count == 0) return;
    LUMEN_CUDA_CHECK(cudaMemcpy(dst, host_src, count * sizeof(float), cudaMemcpyHostToDevice));
}

void to_host(float* host_dst, const float* src, std::size_t count) {
    if (count == 0) return;
    LUMEN_CUDA_CHECK(cudaMemcpy(host_dst, src, count * sizeof(float), cudaMemcpyDeviceToHost));
}

void device_copy(float* dst, const float* src, std::size_t count) {
    if (count == 0) return;
    LUMEN_CUDA_CHECK(cudaMemcpy(dst, src, count * sizeof(float), cudaMemcpyDeviceToDevice));
}

void synchronize() { LUMEN_CUDA_CHECK(cudaDeviceSynchronize()); }

void rmsnorm(float* out, const float* x, const float* weight, int n, float eps) {
    rmsnorm_kernel<<<1, 1024>>>(out, x, weight, n, eps);
    LUMEN_CUDA_CHECK_LAUNCH();
}

void matmul(float* out, const float* x, const float* w, int n, int d) {
    constexpr int rows_per_block = kBlock / kWarp;
    matmul_kernel<<<blocks_for(static_cast<std::size_t>(d), rows_per_block), kBlock>>>(out, x, w, n, d);
    LUMEN_CUDA_CHECK_LAUNCH();
}

void rope(float* q, float* k, int pos, int dim, int kv_dim, int head_dim, float theta) {
    rope_kernel<<<blocks_for(static_cast<std::size_t>(dim / 2), kBlock), kBlock>>>(q, k, pos, dim, kv_dim,
                                                                                   head_dim, theta);
    LUMEN_CUDA_CHECK_LAUNCH();
}

void attention(float* out, const float* q, const float* key_cache, const float* value_cache, int pos,
               const AttentionShape& shape) {
    const std::size_t shared_bytes = (static_cast<std::size_t>(pos) + 1) * sizeof(float);
    if (shared_bytes > 48 * 1024) {
        throw Error("cuda backend: attention over more than 12288 positions is not supported yet");
    }
    attention_kernel<<<static_cast<unsigned>(shape.n_heads), kBlock, shared_bytes>>>(
        out, q, key_cache, value_cache, pos, shape.head_dim, shape.kv_dim, shape.kv_group);
    LUMEN_CUDA_CHECK_LAUNCH();
}

void swiglu(float* gate, const float* up, std::size_t n) {
    if (n == 0) return;
    swiglu_kernel<<<blocks_for(n, kBlock), kBlock>>>(gate, up, n);
    LUMEN_CUDA_CHECK_LAUNCH();
}

void add(float* x, const float* y, std::size_t n) {
    if (n == 0) return;
    add_kernel<<<blocks_for(n, kBlock), kBlock>>>(x, y, n);
    LUMEN_CUDA_CHECK_LAUNCH();
}

}  // namespace lumen::cuda
