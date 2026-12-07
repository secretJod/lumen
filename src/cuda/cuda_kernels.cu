// CUDA kernels for the forward pass, and the Device that queues them. Everything runs on one stream
// owned by the Device; the only host wait in a forward pass is the download of the logits.

#include "cuda_kernels.hpp"

#include "lumen/config.hpp"

#include <cuda_runtime.h>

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
__global__ void rmsnorm_kernel(float* out, const float* x, const float* weight, int n, float eps) {
    __shared__ float shared[kWarp];
    float ss = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) ss += x[i] * x[i];
    ss = block_sum(ss, shared);
    const float scale = 1.0f / sqrtf(ss / static_cast<float>(n) + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) out[i] = weight[i] * (scale * x[i]);
}

// One warp per output row: lanes stride across the row, then a shuffle reduction. With Vec4 every
// lane loads 16 bytes at a time; that needs n % 4 == 0 and 16-byte aligned w and x.
template <bool Vec4>
__global__ void matmul_kernel(float* __restrict__ out, const float* __restrict__ x, const float* __restrict__ w,
                              int n, int d) {
    const int row = blockIdx.x * (blockDim.x / kWarp) + threadIdx.x / kWarp;
    const int lane = threadIdx.x % kWarp;
    if (row >= d) return;  // whole warps exit together, so the shuffles stay full
    const float* wr = w + static_cast<std::size_t>(row) * static_cast<std::size_t>(n);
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

// One block per query head. Scores for positions 0..pos live in dynamic shared memory. For the
// weighted sum of values the block is split into `slices` groups of head_dim threads: group s adds up
// positions s, s + slices, ..., each thread one output element, so loads of a value row are coalesced.
__global__ void attention_kernel(float* out, const float* __restrict__ q, const float* __restrict__ key_cache,
                                 const float* __restrict__ value_cache, int pos, int head_dim, int kv_dim,
                                 int kv_group) {
    extern __shared__ float scores[];
    __shared__ float shared[kWarp];
    __shared__ float partial[kBlock];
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
    const float inv_sum = 1.0f / block_sum(local_sum, shared);  // also syncs, so every score is written

    const float* vh = value_cache + kv_offset;
    if (head_dim <= static_cast<int>(blockDim.x)) {
        const int slices = static_cast<int>(blockDim.x) / head_dim;
        const int i = threadIdx.x % head_dim;
        const int slice = threadIdx.x / head_dim;
        float acc = 0.0f;
        if (slice < slices) {
            for (int t = slice; t < positions; t += slices) acc += scores[t] * vh[static_cast<std::size_t>(t) * kv_dim + i];
        }
        partial[threadIdx.x] = acc;
        __syncthreads();
        if (threadIdx.x < head_dim) {
            float sum = 0.0f;
            for (int s = 0; s < slices; ++s) sum += partial[s * head_dim + threadIdx.x];
            out[h * head_dim + threadIdx.x] = sum * inv_sum;
        }
    } else {
        for (int i = threadIdx.x; i < head_dim; i += blockDim.x) {
            float acc = 0.0f;
            for (int t = 0; t < positions; ++t) acc += scores[t] * vh[static_cast<std::size_t>(t) * kv_dim + i];
            out[h * head_dim + i] = acc * inv_sum;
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

bool graphs_enabled() {
    const char* env = std::getenv("LUMEN_CUDA_GRAPHS");
    return env == nullptr || std::strcmp(env, "0") != 0;
}

}  // namespace

struct Device::Impl {
    cudaStream_t stream = nullptr;
    float* staging = nullptr;  // pinned host memory for downloads
    std::size_t staging_count = 0;
    cudaGraphExec_t graph = nullptr;
    bool use_graphs = graphs_enabled();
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
    if (impl_->graph != nullptr) cudaGraphExecDestroy(impl_->graph);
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

void Device::record_and_run(const std::function<void()>& launches) {
    if (!impl_->use_graphs) {
        launches();
        return;
    }
    LUMEN_CUDA_CHECK(cudaStreamBeginCapture(impl_->stream, cudaStreamCaptureModeThreadLocal));
    cudaGraph_t graph = nullptr;
    try {
        launches();
    } catch (...) {
        cudaStreamEndCapture(impl_->stream, &graph);
        if (graph != nullptr) cudaGraphDestroy(graph);
        (void)cudaGetLastError();
        throw;
    }
    LUMEN_CUDA_CHECK(cudaStreamEndCapture(impl_->stream, &graph));
    // Same kernels as last time with new arguments (position, cache rows): update in place, which
    // is much cheaper than instantiating. If the shape of the graph changed, instantiate again.
    if (impl_->graph != nullptr) {
        cudaGraphExecUpdateResultInfo info{};
        if (cudaGraphExecUpdate(impl_->graph, graph, &info) != cudaSuccess) {
            (void)cudaGetLastError();
            cudaGraphExecDestroy(impl_->graph);
            impl_->graph = nullptr;
        }
    }
    cudaError_t status = cudaSuccess;
    if (impl_->graph == nullptr) status = cudaGraphInstantiate(&impl_->graph, graph, 0);
    cudaGraphDestroy(graph);
    LUMEN_CUDA_CHECK(status);
    LUMEN_CUDA_CHECK(cudaGraphLaunch(impl_->graph, impl_->stream));
}

void Device::rmsnorm(float* out, const float* x, const float* weight, int n, float eps) {
    rmsnorm_kernel<<<1, 1024, 0, impl_->stream>>>(out, x, weight, n, eps);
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

void Device::rope(float* q, float* k, int pos, int dim, int kv_dim, int head_dim, float theta) {
    rope_kernel<<<blocks_for(static_cast<std::size_t>(dim / 2), kBlock), kBlock, 0, impl_->stream>>>(
        q, k, pos, dim, kv_dim, head_dim, theta);
    LUMEN_CUDA_CHECK_LAUNCH();
}

void Device::attention(float* out, const float* q, const float* key_cache, const float* value_cache, int pos,
                       const AttentionShape& shape) {
    const std::size_t shared_bytes = (static_cast<std::size_t>(pos) + 1) * sizeof(float);
    if (shared_bytes > 44 * 1024) {  // 48 KiB per block, minus the kernel's static shared memory
        throw Error("cuda backend: attention over more than 11264 positions is not supported yet");
    }
    attention_kernel<<<static_cast<unsigned>(shape.n_heads), kBlock, shared_bytes, impl_->stream>>>(
        out, q, key_cache, value_cache, pos, shape.head_dim, shape.kv_dim, shape.kv_group);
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
