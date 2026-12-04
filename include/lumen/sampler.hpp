#pragma once

#include <cstdint>
#include <span>
#include <vector>

namespace lumen {

struct SamplerConfig {
    float temperature = 1.0f;  // 0 means greedy (always the most likely token)
    float top_p = 0.9f;        // nucleus sampling; <= 0 or >= 1 disables it
    std::uint64_t seed = 42;   // 0 is replaced by a fixed non-zero value (xorshift needs one)
};

// Chooses the next token from logits. Owns its random state, so a seed always gives the same tokens.
// The RNG and the top-p rule are the same as llama2.c's, so seeded runs can be compared with it.
class Sampler {
public:
    // Throws Error if temperature is negative or not finite.
    explicit Sampler(SamplerConfig config);

    // Modifies `logits` in place (temperature and softmax). Throws Error if `logits` is empty.
    [[nodiscard]] int sample(std::span<float> logits);

    [[nodiscard]] static int argmax(std::span<const float> values);
    static void softmax(std::span<float> values);

    // Uniform float in [0, 1) from the xorshift state.
    [[nodiscard]] float random_float() noexcept;

    [[nodiscard]] const SamplerConfig& config() const noexcept { return config_; }

private:
    [[nodiscard]] std::uint32_t random_u32() noexcept;
    [[nodiscard]] int sample_full(std::span<const float> probs, float coin) const;
    [[nodiscard]] int sample_top_p(std::span<const float> probs, float coin);

    SamplerConfig config_;
    std::uint64_t state_;
    std::vector<int> candidates_;
};

}  // namespace lumen
