#pragma once

#include <stdexcept>
#include <string>

namespace lumen {

// Thrown for problems the caller can fix: a bad path, a corrupt file, an unknown backend.
class Error : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

// Hyperparameters of a Llama-style decoder-only transformer.
struct Config {
    int dim = 0;          // width of the residual stream
    int hidden_dim = 0;   // inner width of the feed-forward block
    int n_layers = 0;
    int n_heads = 0;      // query heads
    int n_kv_heads = 0;   // key/value heads; fewer than n_heads means grouped-query attention
    int vocab_size = 0;
    int seq_len = 0;      // maximum context length
    bool shared_classifier = true;  // output projection reuses the token embedding
    float norm_eps = 1e-5f;
    float rope_theta = 10000.0f;

    [[nodiscard]] constexpr int head_dim() const noexcept { return dim / n_heads; }
    [[nodiscard]] constexpr int kv_dim() const noexcept { return head_dim() * n_kv_heads; }
    [[nodiscard]] constexpr int kv_group() const noexcept { return n_heads / n_kv_heads; }

    // Throws Error if these numbers cannot describe a valid model.
    void validate() const;

    [[nodiscard]] std::string to_string() const;
};

}  // namespace lumen
