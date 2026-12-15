#pragma once

#include "lumen/config.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string_view>
#include <utility>

namespace lumen {

class Backend;

// Non-owning (pointer, length) view of float memory owned by some backend.
// It may point to GPU memory, so generic code never dereferences it on the host.
struct View {
    float* data = nullptr;
    std::size_t size = 0;

    // Throws Error if [offset, offset + count) is outside this view.
    [[nodiscard]] View sub(std::size_t offset, std::size_t count) const;
};

// Number of consecutive int8 weights that share one float scale. Rows of a quantized matrix must be a
// multiple of this long, so a group never spans two rows.
inline constexpr int kQ8Group = 32;

// Non-owning view of an int8 weight matrix: `values` holds the int8 weights packed four to a float
// slot (one byte each), `scales` one float per kQ8Group weights. Weight i is values[i] * scales[i / 32].
struct QView {
    View values;
    View scales;

    [[nodiscard]] const std::int8_t* data() const noexcept { return reinterpret_cast<const std::int8_t*>(values.data); }
    // The sub-matrix of weights [offset, offset + count); both must be multiples of kQ8Group.
    [[nodiscard]] QView sub(std::size_t offset, std::size_t count) const;
};

// Owning handle to memory from a backend. Move-only; gives the memory back when destroyed.
class Buffer {
public:
    Buffer() = default;
    Buffer(Backend* owner, float* data, std::size_t size) noexcept
        : owner_(owner), data_(data), size_(size) {}
    ~Buffer() { release(); }

    Buffer(Buffer&& other) noexcept
        : owner_(std::exchange(other.owner_, nullptr)),
          data_(std::exchange(other.data_, nullptr)),
          size_(std::exchange(other.size_, 0)) {}
    Buffer& operator=(Buffer&& other) noexcept;
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;

    [[nodiscard]] View view() const noexcept { return {data_, size_}; }
    [[nodiscard]] View sub(std::size_t offset, std::size_t count) const { return view().sub(offset, count); }
    [[nodiscard]] std::size_t size() const noexcept { return size_; }

private:
    void release() noexcept;

    Backend* owner_ = nullptr;
    float* data_ = nullptr;
    std::size_t size_ = 0;
};

// Every kernel a forward pass needs. A weight W of shape (d, n) is stored row-major,
// and matmul computes out = W @ x (the llama2.c convention).
class Backend {
public:
    virtual ~Backend() = default;

    [[nodiscard]] virtual std::string_view name() const noexcept = 0;

    // Memory
    [[nodiscard]] virtual Buffer allocate(std::size_t count) = 0;  // zero-filled
    [[nodiscard]] virtual Buffer upload(std::span<const float> host) = 0;
    virtual void download(View src, std::span<float> host) = 0;
    virtual void copy(View dst, View src) = 0;

    // Kernels
    virtual void rmsnorm(View out, View x, View weight, float eps) = 0;
    virtual void matmul(View out, View x, View w, int n, int d) = 0;
    virtual void rope(View q, View k, int pos, const Config& cfg) = 0;
    // Causal attention of one token at `pos` over one layer's cache rows [0, pos].
    virtual void attention(View out, View q, View key_cache, View value_cache, int pos,
                           const Config& cfg) = 0;
    virtual void swiglu(View gate, View up) = 0;  // gate = silu(gate) * up
    virtual void add(View x, View y) = 0;         // x += y

    // int8 weights (see QView). out = W @ x with W (d, n) dequantized on the fly; n % kQ8Group == 0.
    virtual void matmul_q8(View out, View x, QView w, int n, int d) = 0;
    // out = dequantized row `row` of W (d, n): the embedding lookup for an int8 table.
    virtual void dequantize_row(View out, QView w, int row, int n) = 0;

    // Fused steps of the forward pass. The defaults call the kernels above; a backend overrides them
    // when one launch is cheaper than several (CUDA). Results match the unfused sequence.
    // q = wq @ x, k = wk @ x, v = wv @ x, with wq (dq, n) and wk, wv (dkv, n).
    virtual void qkv(View q, View k, View v, View x, View wq, View wk, View wv, int n, int dq, int dkv);
    // gate = silu(w1 @ x) * (w3 @ x), with w1, w3 (d, n). `up` is scratch of size d (may go unused).
    virtual void gate_up(View gate, View up, View x, View w1, View w3, int n, int d);
    // x += y, then out = rmsnorm(x) * weight. out may alias x or y.
    virtual void add_rmsnorm(View x, View y, View out, View weight, float eps);

    // Batched versions for prompt processing: `batch` tokens at once, each one a row of a row-major
    // matrix (x is (batch, n), out is (batch, d)). The defaults loop over the single-token kernels; a
    // backend overrides them to reuse each weight row for every token.
    virtual void matmul_batch(View out, View x, View w, int n, int d, int batch);
    virtual void matmul_q8_batch(View out, View x, QView w, int n, int d, int batch);
    virtual void rmsnorm_batch(View out, View x, View weight, int n, int batch, float eps);
    // q is (batch, dim), k is (batch, kv_dim); row t is at position pos0 + t.
    virtual void rope_batch(View q, View k, int pos0, int batch, const Config& cfg);
    // Causal attention for tokens at positions pos0 .. pos0 + batch - 1: row t attends to cache rows
    // [0, pos0 + t]. The cache must already hold k and v for all of them.
    virtual void attention_batch(View out, View q, View key_cache, View value_cache, int pos0, int batch,
                                 const Config& cfg);

    // Copies raw bytes (e.g. int8 weights) into backend memory, padded to whole floats.
    [[nodiscard]] Buffer upload_bytes(std::span<const std::byte> bytes);

    // Wait for queued work to finish (a no-op on the CPU).
    virtual void synchronize() {}

protected:
    friend class Buffer;
    virtual void deallocate(float* data) noexcept = 0;
};

// name is "cpu" or "cuda". threads (CPU only) == 0 uses every hardware thread. Throws Error for an
// unknown name, for "cuda" in a build without LUMEN_CUDA, and when no CUDA device is present.
[[nodiscard]] std::unique_ptr<Backend> make_backend(std::string_view name, unsigned threads = 0);

}  // namespace lumen
