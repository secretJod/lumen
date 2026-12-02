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

// Weights and activation buffers on one backend, plus the KV cache.
class Transformer {
public:
    Transformer(const Checkpoint& checkpoint, Backend& backend);

    // Runs one token at position pos and returns the logits (valid until the next call).
    std::span<const float> forward(int token, int pos);

    [[nodiscard]] const Config& config() const noexcept { return config_; }
    [[nodiscard]] Backend& backend() noexcept { return backend_; }

private:
    struct Weights {
        Buffer token_embedding, rms_att, wq, wk, wv, wo, rms_ffn, w1, w2, w3, rms_final, classifier;
    };
    struct State {
        Buffer x, xb, xb2, hb, hb2, q, logits, key_cache, value_cache;
    };

    Config config_;
    Backend& backend_;
    Weights w_;
    State s_;
    std::vector<float> host_logits_;
};

}  // namespace lumen
