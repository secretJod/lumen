// CUDA kernels for the forward pass, and the Device that queues them. Everything runs on one stream
// owned by the Device; the only host wait in a forward pass is the download of the logits.

#include "cuda_kernels.hpp"

#include "lumen/config.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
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
constexpr int kBlock = 256;  // threads per block for the matmul, attention and elementwise kernels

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
// One block per row of a (gridDim.x, n) matrix.
__global__ void rmsnorm_kernel(float* out, const float* x, const float* weight, int n, float eps) {
    __shared__ float shared[kWarp];
    x += static_cast<std::size_t>(blockIdx.x) * n;
    out += static_cast<std::size_t>(blockIdx.x) * n;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) ss += x[i] * x[i];
    ss = block_sum(ss, shared);
    const float scale = 1.0f / sqrtf(ss / static_cast<float>(n) + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) out[i] = weight[i] * (scale * x[i]);
}

// x += y, then out = rmsnorm(x) * weight, in one block. out may alias x or y: each thread reads y[i]
// and writes x[i] for its own i before the reduction, and writes out[i] only after it.
__global__ void add_rmsnorm_kernel(float* x, const float* y, float* out, const float* weight, int n, float eps) {
    __shared__ float shared[kWarp];
    float ss = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = x[i] + y[i];
        x[i] = v;
        ss += v * v;
    }
    ss = block_sum(ss, shared);
    const float scale = 1.0f / sqrtf(ss / static_cast<float>(n) + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) out[i] = weight[i] * (scale * x[i]);
}

// Dot product of one weight row with x, summed over the warp. With Vec4 every lane loads 16 bytes at a
// time; that needs n % 4 == 0 and 16-byte aligned row and x.
template <bool Vec4>
__device__ float row_dot(const float* __restrict__ wr, const float* __restrict__ x, int n, int lane) {
    float sum = 0.0f;
    if constexpr (Vec4) {
        const auto* w4 = reinterpret_cast<const float4*>(wr);
        const auto* x4 = reinterpret_cast<const float4*>(x);
        for (int j = lane; j < n / 4; j += kWarp) {
            const float4 a = __ldg(w4 + j);
            const float4 b = __ldg(x4 + j);
            sum += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
        }
    } else {
        for (int j = lane; j < n; j += kWarp) sum += wr[j] * x[j];
    }
    return warp_sum(sum);
}

// One warp per output row.
template <bool Vec4>
__global__ void matmul_kernel(float* __restrict__ out, const float* __restrict__ x, const float* __restrict__ w,
                              int n, int d) {
    const int row = blockIdx.x * (blockDim.x / kWarp) + threadIdx.x / kWarp;
    const int lane = threadIdx.x % kWarp;
    if (row >= d) return;  // whole warps exit together, so the shuffles stay full
    const float sum = row_dot<Vec4>(w + static_cast<std::size_t>(row) * static_cast<std::size_t>(n), x, n, lane);
    if (lane == 0) out[row] = sum;
}

// q, k and v in one launch: rows [0, dq) are q, then dkv rows of k, then dkv rows of v. The pointers
// are chosen with selects, not by indexing an array, which would put the arguments in local memory.
template <bool Vec4>
__global__ void qkv_kernel(float* q, float* k, float* v, const float* __restrict__ x, const float* wq,
                           const float* wk, const float* wv, int n, int dq, int dkv) {
    int row = blockIdx.x * (blockDim.x / kWarp) + threadIdx.x / kWarp;
    const int lane = threadIdx.x % kWarp;
    if (row >= dq + 2 * dkv) return;
    float* out = q;
    const float* w = wq;
    if (row >= dq + dkv) {
        out = v;
        w = wv;
        row -= dq + dkv;
    } else if (row >= dq) {
        out = k;
        w = wk;
        row -= dq;
    }
    const float sum = row_dot<Vec4>(w + static_cast<std::size_t>(row) * static_cast<std::size_t>(n), x, n, lane);
    if (lane == 0) out[row] = sum;
}

// gate[r] = silu(w1[r] . x) * (w3[r] . x): two dot products per warp, no round trip through memory.
template <bool Vec4>
__global__ void gate_up_kernel(float* gate, const float* __restrict__ x, const float* __restrict__ w1,
                               const float* __restrict__ w3, int n, int d) {
    const int row = blockIdx.x * (blockDim.x / kWarp) + threadIdx.x / kWarp;
    const int lane = threadIdx.x % kWarp;
    if (row >= d) return;
    const std::size_t offset = static_cast<std::size_t>(row) * static_cast<std::size_t>(n);
    const float a = row_dot<Vec4>(w1 + offset, x, n, lane);
    const float b = row_dot<Vec4>(w3 + offset, x, n, lane);
    if (lane == 0) gate[row] = a / (1.0f + expf(-a)) * b;
}

// One thread per (even, odd) pair of q; the first kv_dim / 2 threads also rotate k.
// blockIdx.y selects the row of a batch: position pos + row.
__global__ void rope_kernel(float* q, float* k, int pos, int dim, int kv_dim, int head_dim, float theta) {
    const int i = 2 * (blockIdx.x * blockDim.x + threadIdx.x);
    pos += blockIdx.y;
    q += static_cast<std::size_t>(blockIdx.y) * dim;
    k += static_cast<std::size_t>(blockIdx.y) * kv_dim;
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

constexpr int kChunk = 32;  // positions per attention block

// Attention in two passes, split over positions so that even one head keeps many SMs busy.
// Pass 1: block (h, c) handles positions [c * kChunk, (c + 1) * kChunk) of head h. Each warp takes
// a position at a time (lanes over head_dim, coalesced), the block keeps the scores in shared memory
// and writes, for its chunk, the max score m, the sum l of exp(s - m) and acc = sum exp(s - m) * v.
// Pass 2 rescales the chunks to a common max and divides (the usual split softmax).
__global__ void attention_chunk_kernel(float* __restrict__ partial, const float* __restrict__ q,
                                       const float* __restrict__ key_cache, const float* __restrict__ value_cache,
                                       int pos, int head_dim, int kv_dim, int kv_group) {
    __shared__ float scores[kChunk];
    const int h = blockIdx.x;
    const int chunk = blockIdx.y;
    const int row = blockIdx.z;  // token of a batch, at position pos + row
    pos += row;
    const int first = chunk * kChunk;
    if (first > pos) return;  // this token has fewer chunks than the last one of the batch
    const int count = min(kChunk, pos + 1 - first);
    const float* qh = q + (static_cast<std::size_t>(row) * gridDim.x + h) * head_dim;
    partial += static_cast<std::size_t>(row) * gridDim.x * gridDim.y * (head_dim + 2);
    const int kv_offset = (h / kv_group) * head_dim;
    const float scale = 1.0f / sqrtf(static_cast<float>(head_dim));
    const int lane = threadIdx.x % kWarp;
    const int warp = threadIdx.x / kWarp;
    const int warps = blockDim.x / kWarp;

    for (int t = warp; t < count; t += warps) {
        const float* kt = key_cache + static_cast<std::size_t>(first + t) * kv_dim + kv_offset;
        float s = 0.0f;
        for (int i = lane; i < head_dim; i += kWarp) s += qh[i] * kt[i];
        s = warp_sum(s);
        if (lane == 0) scores[t] = s * scale;
    }
    __syncthreads();
    float m = -INFINITY;
    for (int t = 0; t < count; ++t) m = fmaxf(m, scores[t]);  // every thread, from shared memory

    // Threads over (output element i, slice of positions); partial sums meet in shared memory.
    float* out = partial + (static_cast<std::size_t>(h) * gridDim.y + chunk) * (head_dim + 2);
    const float* vh = value_cache + static_cast<std::size_t>(first) * kv_dim + kv_offset;
    for (int i0 = 0; i0 < head_dim; i0 += blockDim.x) {
        const int i = i0 + threadIdx.x;
        float acc = 0.0f;
        if (i < head_dim) {
#pragma unroll 8  // independent loads: keep several in flight instead of waiting on each
            for (int t = 0; t < count; ++t) acc += expf(scores[t] - m) * vh[static_cast<std::size_t>(t) * kv_dim + i];
            out[2 + i] = acc;
        }
    }
    if (threadIdx.x == 0) {
        float l = 0.0f;
        for (int t = 0; t < count; ++t) l += expf(scores[t] - m);
        out[0] = m;
        out[1] = l;
    }
}

// One block per head: combine the chunks of pass 1.
// blockIdx.y is the token of a batch; it has (pos + row) / kChunk + 1 chunks out of max_chunks.
__global__ void attention_combine_kernel(float* out, const float* __restrict__ partial, int pos, int max_chunks,
                                         int head_dim) {
    const int h = blockIdx.x;
    const int row = blockIdx.y;
    const int chunks = (pos + row) / kChunk + 1;
    out += static_cast<std::size_t>(row) * gridDim.x * head_dim;
    const float* ph = partial + (static_cast<std::size_t>(row) * gridDim.x + h) * max_chunks * (head_dim + 2);
    float m = -INFINITY;
    for (int c = 0; c < chunks; ++c) m = fmaxf(m, ph[c * (head_dim + 2)]);
    float l = 0.0f;
    for (int c = 0; c < chunks; ++c) l += expf(ph[c * (head_dim + 2)] - m) * ph[c * (head_dim + 2) + 1];
    for (int i = threadIdx.x; i < head_dim; i += blockDim.x) {
        float acc = 0.0f;
        for (int c = 0; c < chunks; ++c) acc += expf(ph[c * (head_dim + 2)] - m) * ph[c * (head_dim + 2) + 2 + i];
        out[h * head_dim + i] = acc / l;
    }
}

// int8 dot product of one row with x over the warp: each lane takes 4 weights (one char4) at a time,
// so every 8 lanes share a group scale. Vec4 loads x as float4 (needs x 16-byte aligned).
template <bool Vec4>
__global__ void matmul_q8_kernel(float* __restrict__ out, const float* __restrict__ x,
                                 const std::int8_t* __restrict__ w, const float* __restrict__ scales, int n, int d) {
    const int row = blockIdx.x * (blockDim.x / kWarp) + threadIdx.x / kWarp;
    const int lane = threadIdx.x % kWarp;
    if (row >= d) return;
    const auto* w4 = reinterpret_cast<const char4*>(w + static_cast<std::size_t>(row) * n);
    const float* s = scales + static_cast<std::size_t>(row) * (n / 32);
    float sum = 0.0f;
    for (int j = lane; j < n / 4; j += kWarp) {
        const char4 q = w4[j];
        float4 a;
        if constexpr (Vec4) {
            a = __ldg(reinterpret_cast<const float4*>(x) + j);
        } else {
            a = make_float4(x[4 * j], x[4 * j + 1], x[4 * j + 2], x[4 * j + 3]);
        }
        sum += __ldg(s + j / 8) * (q.x * a.x + q.y * a.y + q.z * a.z + q.w * a.w);
    }
    sum = warp_sum(sum);
    if (lane == 0) out[row] = sum;
}

__global__ void dequantize_row_kernel(float* out, const std::int8_t* w, const float* scales, int row, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const std::size_t at = static_cast<std::size_t>(row) * n + i;
    out[i] = static_cast<float>(w[at]) * scales[at / 32];
}

constexpr int kBatchTile = 8;  // tokens that share one pass over a weight row

// Matrix-matrix product for prompt processing: one warp per weight row, and each pass over the row
// serves kBatchTile tokens, so the weights are read batch / kBatchTile times instead of batch times.
template <bool Q8>
__global__ void matmul_batch_kernel(float* __restrict__ out, const float* __restrict__ x, const float* __restrict__ w,
                                    const std::int8_t* __restrict__ wq, const float* __restrict__ scales, int n, int d,
                                    int batch) {
    const int row = blockIdx.x * (blockDim.x / kWarp) + threadIdx.x / kWarp;
    const int lane = threadIdx.x % kWarp;
    if (row >= d) return;
    const std::size_t base = static_cast<std::size_t>(row) * n;
    for (int t0 = 0; t0 < batch; t0 += kBatchTile) {
        const int tn = min(kBatchTile, batch - t0);
        float acc[kBatchTile] = {};
        for (int j = lane; j < n; j += kWarp) {
            float wv;
            if constexpr (Q8) {
                wv = static_cast<float>(wq[base + j]) * __ldg(scales + (base + j) / 32);
            } else {
                wv = __ldg(w + base + j);
            }
#pragma unroll
            for (int t = 0; t < kBatchTile; ++t) {
                if (t < tn) acc[t] += wv * __ldg(x + static_cast<std::size_t>(t0 + t) * n + j);
            }
        }
#pragma unroll
        for (int t = 0; t < kBatchTile; ++t) {
            const float sum = warp_sum(acc[t]);
            if (lane == 0 && t < tn) out[static_cast<std::size_t>(t0 + t) * d + row] = sum;
        }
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

bool aligned16(const void* p) { return reinterpret_cast<std::uintptr_t>(p) % 16 == 0; }

}  // namespace

struct Device::Impl {
    cudaStream_t stream = nullptr;
    float* staging = nullptr;  // pinned host memory for downloads
    std::size_t staging_count = 0;
    float* partial = nullptr;  // attention scratch: (n_heads, chunks, head_dim + 2)
    std::size_t partial_count = 0;
};

Device::Device() : impl_(std::make_unique<Impl>()) {
    int count = 0;
    const cudaError_t status = cudaGetDeviceCount(&count);
    if (status != cudaSuccess || count == 0) {
        throw Error(std::string("cuda backend: no usable CUDA device (") +
                    (status != cudaSuccess ? cudaGetErrorString(status) : "device count is 0") + ")");
    }
    LUMEN_CUDA_CHECK(cudaStreamCreateWithFlags(&impl_->stream, cudaStreamNonBlocking));
}

Device::~Device() {
    // Cannot throw from a destructor; errors are ignored.
    if (impl_->partial != nullptr) cudaFree(impl_->partial);
    if (impl_->staging != nullptr) cudaFreeHost(impl_->staging);
    cudaStreamDestroy(impl_->stream);
}

float* Device::alloc_zeroed(std::size_t count) {
    void* p = nullptr;
    if (count == 0) return nullptr;
    LUMEN_CUDA_CHECK(cudaMalloc(&p, count * sizeof(float)));
    const cudaError_t status = cudaMemsetAsync(p, 0, count * sizeof(float), impl_->stream);
    if (status != cudaSuccess) {
        cudaFree(p);
        LUMEN_CUDA_CHECK(status);
    }
    return static_cast<float*>(p);
}

void Device::release(float* data) noexcept { cudaFree(data); }  // cudaFree waits for the device first

void Device::to_device(float* dst, const float* host_src, std::size_t count) {
    if (count == 0) return;
    LUMEN_CUDA_CHECK(cudaMemcpyAsync(dst, host_src, count * sizeof(float), cudaMemcpyHostToDevice, impl_->stream));
    LUMEN_CUDA_CHECK(cudaStreamSynchronize(impl_->stream));  // the host buffer may go away after we return
}

void Device::to_host(float* host_dst, const float* src, std::size_t count) {
    if (count == 0) return;
    if (count > impl_->staging_count) {
        if (impl_->staging != nullptr) LUMEN_CUDA_CHECK(cudaFreeHost(impl_->staging));
        impl_->staging = nullptr;
        impl_->staging_count = 0;
        LUMEN_CUDA_CHECK(cudaMallocHost(&impl_->staging, count * sizeof(float)));
        impl_->staging_count = count;
    }
    LUMEN_CUDA_CHECK(
        cudaMemcpyAsync(impl_->staging, src, count * sizeof(float), cudaMemcpyDeviceToHost, impl_->stream));
    LUMEN_CUDA_CHECK(cudaStreamSynchronize(impl_->stream));
    std::memcpy(host_dst, impl_->staging, count * sizeof(float));
}

void Device::device_copy(float* dst, const float* src, std::size_t count) {
    if (count == 0) return;
    LUMEN_CUDA_CHECK(cudaMemcpyAsync(dst, src, count * sizeof(float), cudaMemcpyDeviceToDevice, impl_->stream));
}

void Device::synchronize() { LUMEN_CUDA_CHECK(cudaStreamSynchronize(impl_->stream)); }

void Device::rmsnorm(float* out, const float* x, const float* weight, int n, float eps, int batch) {
    if (batch <= 0) return;
    rmsnorm_kernel<<<static_cast<unsigned>(batch), 1024, 0, impl_->stream>>>(out, x, weight, n, eps);
    LUMEN_CUDA_CHECK_LAUNCH();
}

void Device::matmul(float* out, const float* x, const float* w, int n, int d) {
    constexpr int rows_per_block = kBlock / kWarp;
    const unsigned blocks = blocks_for(static_cast<std::size_t>(d), rows_per_block);
    if (n % 4 == 0 && aligned16(x) && aligned16(w)) {
        matmul_kernel<true><<<blocks, kBlock, 0, impl_->stream>>>(out, x, w, n, d);
    } else {
        matmul_kernel<false><<<blocks, kBlock, 0, impl_->stream>>>(out, x, w, n, d);
    }
    LUMEN_CUDA_CHECK_LAUNCH();
}

void Device::qkv(float* q, float* k, float* v, const float* x, const float* wq, const float* wk, const float* wv,
                 int n, int dq, int dkv) {
    constexpr int rows_per_block = kBlock / kWarp;
    const std::size_t rows = static_cast<std::size_t>(dq) + 2 * static_cast<std::size_t>(dkv);
    const unsigned blocks = blocks_for(rows, rows_per_block);
    if (n % 4 == 0 && aligned16(x) && aligned16(wq) && aligned16(wk) && aligned16(wv)) {
        qkv_kernel<true><<<blocks, kBlock, 0, impl_->stream>>>(q, k, v, x, wq, wk, wv, n, dq, dkv);
    } else {
        qkv_kernel<false><<<blocks, kBlock, 0, impl_->stream>>>(q, k, v, x, wq, wk, wv, n, dq, dkv);
    }
    LUMEN_CUDA_CHECK_LAUNCH();
}

void Device::gate_up(float* gate, const float* x, const float* w1, const float* w3, int n, int d) {
    constexpr int rows_per_block = kBlock / kWarp;
    const unsigned blocks = blocks_for(static_cast<std::size_t>(d), rows_per_block);
    if (n % 4 == 0 && aligned16(x) && aligned16(w1) && aligned16(w3)) {
        gate_up_kernel<true><<<blocks, kBlock, 0, impl_->stream>>>(gate, x, w1, w3, n, d);
    } else {
        gate_up_kernel<false><<<blocks, kBlock, 0, impl_->stream>>>(gate, x, w1, w3, n, d);
    }
    LUMEN_CUDA_CHECK_LAUNCH();
}

void Device::add_rmsnorm(float* x, const float* y, float* out, const float* weight, int n, float eps) {
    add_rmsnorm_kernel<<<1, 1024, 0, impl_->stream>>>(x, y, out, weight, n, eps);
    LUMEN_CUDA_CHECK_LAUNCH();
}

void Device::rope(float* q, float* k, int pos, int dim, int kv_dim, int head_dim, float theta, int batch) {
    if (batch <= 0) return;
    const dim3 grid(blocks_for(static_cast<std::size_t>(dim / 2), kBlock), static_cast<unsigned>(batch));
    rope_kernel<<<grid, kBlock, 0, impl_->stream>>>(
        q, k, pos, dim, kv_dim, head_dim, theta);
    LUMEN_CUDA_CHECK_LAUNCH();
}

void Device::attention(float* out, const float* q, const float* key_cache, const float* value_cache, int pos,
                       const AttentionShape& shape, int batch) {
    if (batch <= 0) return;
    const int last = pos + batch - 1;
    const int chunks = (last + kChunk) / kChunk;  // ceil((last + 1) / kChunk): the most any row needs
    const std::size_t need = static_cast<std::size_t>(batch) * static_cast<std::size_t>(shape.n_heads) *
                             static_cast<std::size_t>(chunks) * static_cast<std::size_t>(shape.head_dim + 2);
    if (need > impl_->partial_count) {
        // Grows rarely (doubling); cudaFree waits for queued kernels that still use the old buffer.
        // Room for 64 chunks (2048 positions) up front, so short contexts never reallocate.
        const std::size_t count = std::max({need, 2 * impl_->partial_count, need / chunks * 64});
        if (impl_->partial != nullptr) LUMEN_CUDA_CHECK(cudaFree(impl_->partial));
        impl_->partial = nullptr;
        impl_->partial_count = 0;
        LUMEN_CUDA_CHECK(cudaMalloc(&impl_->partial, count * sizeof(float)));
        impl_->partial_count = count;
    }
    constexpr int threads = 128;
    const dim3 grid(static_cast<unsigned>(shape.n_heads), static_cast<unsigned>(chunks), static_cast<unsigned>(batch));
    attention_chunk_kernel<<<grid, threads, 0, impl_->stream>>>(impl_->partial, q, key_cache, value_cache, pos, shape.head_dim,
                                              shape.kv_dim, shape.kv_group);
    LUMEN_CUDA_CHECK_LAUNCH();
    attention_combine_kernel<<<dim3(static_cast<unsigned>(shape.n_heads), static_cast<unsigned>(batch)), threads, 0,
                               impl_->stream>>>(out, impl_->partial, pos, chunks, shape.head_dim);
    LUMEN_CUDA_CHECK_LAUNCH();
}

void Device::matmul_q8(float* out, const float* x, const std::int8_t* w, const float* scales, int n, int d) {
    constexpr int rows_per_block = kBlock / kWarp;
    const unsigned blocks = blocks_for(static_cast<std::size_t>(d), rows_per_block);
    if (aligned16(x)) {
        matmul_q8_kernel<true><<<blocks, kBlock, 0, impl_->stream>>>(out, x, w, scales, n, d);
    } else {
        matmul_q8_kernel<false><<<blocks, kBlock, 0, impl_->stream>>>(out, x, w, scales, n, d);
    }
    LUMEN_CUDA_CHECK_LAUNCH();
}

void Device::dequantize_row(float* out, const std::int8_t* w, const float* scales, int row, int n) {
    dequantize_row_kernel<<<blocks_for(static_cast<std::size_t>(n), kBlock), kBlock, 0, impl_->stream>>>(
        out, w, scales, row, n);
    LUMEN_CUDA_CHECK_LAUNCH();
}

void Device::matmul_batch(float* out, const float* x, const float* w, const std::int8_t* wq, const float* scales,
                          int n, int d, int batch) {
    if (batch <= 0) return;
    constexpr int rows_per_block = kBlock / kWarp;
    const unsigned blocks = blocks_for(static_cast<std::size_t>(d), rows_per_block);
    if (wq != nullptr) {
        matmul_batch_kernel<true><<<blocks, kBlock, 0, impl_->stream>>>(out, x, w, wq, scales, n, d, batch);
    } else {
        matmul_batch_kernel<false><<<blocks, kBlock, 0, impl_->stream>>>(out, x, w, wq, scales, n, d, batch);
    }
    LUMEN_CUDA_CHECK_LAUNCH();
}

void Device::swiglu(float* gate, const float* up, std::size_t n) {
    if (n == 0) return;
    swiglu_kernel<<<blocks_for(n, kBlock), kBlock, 0, impl_->stream>>>(gate, up, n);
    LUMEN_CUDA_CHECK_LAUNCH();
}

void Device::add(float* x, const float* y, std::size_t n) {
    if (n == 0) return;
    add_kernel<<<blocks_for(n, kBlock), kBlock, 0, impl_->stream>>>(x, y, n);
    LUMEN_CUDA_CHECK_LAUNCH();
}

}  // namespace lumen::cuda
