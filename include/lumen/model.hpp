#pragma once

#include "lumen/backend.hpp"
#include "lumen/config.hpp"
#include "lumen/mapped_file.hpp"

#include <filesystem>
#include <span>
#include <vector>

namespace lumen {

// Host-side views of every weight tensor, pointing into the mapped checkpoint.
struct HostWeights {
    std::span<const float> token_embedding;  // (vocab_size, dim)
    std::span<const float> rms_att;          // (n_layers, dim)
    std::span<const float> wq;               // (n_layers, dim, dim)
    std::span<const float> wk;               // (n_layers, kv_dim, dim)
    std::span<const float> wv;               // (n_layers, kv_dim, dim)
    std::span<const float> wo;               // (n_layers, dim, dim)
    std::span<const float> rms_ffn;          // (n_layers, dim)
    std::span<const float> w1;               // (n_layers, hidden_dim, dim)
    std::span<const float> w2;               // (n_layers, dim, hidden_dim)
    std::span<const float> w3;               // (n_layers, hidden_dim, dim)
    std::span<const float> rms_final;        // (dim)
    std::span<const float> classifier;       // (vocab_size, dim)
};

// A llama2.c checkpoint: 7 int32 header fields, then float32 weights.
class Checkpoint {
public:
    // Throws Error if the file is missing, truncated or has an invalid header.
    explicit Checkpoint(const std::filesystem::path& path);

    [[nodiscard]] const Config& config() const noexcept { return config_; }
    [[nodiscard]] const HostWeights& weights() const noexcept { return weights_; }

private:
    MappedFile file_;
    Config config_;
    HostWeights weights_;
};

enum class WeightFormat { f32, int8 };

struct TransformerOptions {
    // int8: every matrix (attention, feed-forward, embedding, classifier) is quantized at load time
    // with quantize_q8 and multiplied with matmul_q8. Needs dim and hidden_dim multiples of 32.
    WeightFormat weights = WeightFormat::f32;
    int prefill_chunk = 128;  // most prompt tokens processed in one batch by forward_prompt
};

// Weights and activation buffers on one backend, plus the KV cache.
class Transformer {
public:
    Transformer(const Checkpoint& checkpoint, Backend& backend, const TransformerOptions& options = {});

    // Runs one token at position pos and returns the logits (valid until the next call).
    std::span<const float> forward(int token, int pos);

    // Runs tokens at positions pos0, pos0 + 1, ... as batches (matrix-matrix products, causal attention
    // within the batch) and returns the logits of the last one. Fills the KV cache exactly like calling
    // forward() for each token; the logits agree with it to rounding (bit for bit on the CPU).
    std::span<const float> forward_prompt(std::span<const int> tokens, int pos0);

    [[nodiscard]] const Config& config() const noexcept { return config_; }
    [[nodiscard]] Backend& backend() noexcept { return backend_; }
    [[nodiscard]] WeightFormat weight_format() const noexcept { return options_.weights; }
    // Bytes of weight memory on the backend (excluding the KV cache and activations).
    [[nodiscard]] std::size_t weight_bytes() const noexcept { return weight_bytes_; }

private:
    // One weight matrix: float32 in f, or int8 in q (values + scales).
    struct Matrix {
        Buffer f, q, scales;
        [[nodiscard]] View fview() const { return f.view(); }
        [[nodiscard]] QView qview() const { return {q.view(), scales.view()}; }
    };
    struct Weights {
        Buffer rms_att, rms_ffn, rms_final;
        Matrix token_embedding, wq, wk, wv, wo, w1, w2, w3, classifier;
    };
    struct State {
        Buffer x, xb, xb2, hb, hb2, q, logits, key_cache, value_cache;
    };
    struct Batch {  // prefill activations, (rows, width)
        int rows = 0;
        Buffer x, xb, xb2, q, hb, hb2;
    };

    Matrix load(std::span<const float> host);
    void embed(View out, int token);
    // out = W[layer] @ x for `batch` rows, W[layer] being the layer-th (d, n) block of m.
    void mm(View out, View x, const Matrix& m, std::size_t layer, int n, int d, int batch = 1);
    std::span<const float> logits_from(View x_last);

    Config config_;
    Backend& backend_;
    TransformerOptions options_;
    std::size_t weight_bytes_ = 0;
    Weights w_;
    State s_;
    Batch batch_;
    std::vector<float> host_logits_;
};

}  // namespace lumen
