#include "lumen/sampler.hpp"

#include "lumen/config.hpp"

#include <algorithm>
#include <cmath>

namespace lumen {

Sampler::Sampler(SamplerConfig config) : config_(config), state_(config.seed != 0 ? config.seed : 0x9E3779B97F4A7C15ULL) {
    if (!std::isfinite(config_.temperature) || config_.temperature < 0.0f) {
        throw Error("temperature must be a finite number >= 0");
    }
    if (!std::isfinite(config_.top_p)) {
        throw Error("top_p must be a finite number");
    }
}

// xorshift64*, as in llama2.c.
std::uint32_t Sampler::random_u32() noexcept {
    state_ ^= state_ >> 12;
    state_ ^= state_ << 25;
    state_ ^= state_ >> 27;
    return static_cast<std::uint32_t>((state_ * 0x2545F4914F6CDD1DULL) >> 32);
}

float Sampler::random_float() noexcept {
    return static_cast<float>(random_u32() >> 8) / 16777216.0f;
}

int Sampler::argmax(std::span<const float> values) {
    if (values.empty()) {
        throw Error("cannot take argmax of an empty span");
    }
    return static_cast<int>(std::max_element(values.begin(), values.end()) - values.begin());
}

void Sampler::softmax(std::span<float> values) {
    if (values.empty()) {
        return;
    }
    // Subtracting the max keeps exp() from overflowing.
    const float max = *std::max_element(values.begin(), values.end());
    float sum = 0.0f;
    for (float& v : values) {
        v = std::exp(v - max);
        sum += v;
    }
    for (float& v : values) {
        v /= sum;
    }
}

int Sampler::sample(std::span<float> logits) {
    if (logits.empty()) {
        throw Error("cannot sample from empty logits");
    }
    if (config_.temperature == 0.0f) {
        return argmax(logits);
    }
    for (float& v : logits) {
        v /= config_.temperature;
    }
    softmax(logits);
    const float coin = random_float();
    if (config_.top_p > 0.0f && config_.top_p < 1.0f) {
        return sample_top_p(logits, coin);
    }
    return sample_full(logits, coin);
}

int Sampler::sample_full(std::span<const float> probs, float coin) const {
    float cdf = 0.0f;
    for (std::size_t i = 0; i < probs.size(); ++i) {
        cdf += probs[i];
        if (coin < cdf) {
            return static_cast<int>(i);
        }
    }
    return static_cast<int>(probs.size()) - 1;  // rounding left the total just under coin
}

int Sampler::sample_top_p(std::span<const float> probs, float coin) {
    // A token below this probability can never be in the nucleus, so it is not sorted.
    // At least one token has p >= 1/n >= cutoff, so the candidate list is never empty.
    const std::size_t others = probs.size() > 1 ? probs.size() - 1 : 1;
    const float cutoff = (1.0f - config_.top_p) / static_cast<float>(others);
    candidates_.clear();
    for (std::size_t i = 0; i < probs.size(); ++i) {
        if (probs[i] >= cutoff) {
            candidates_.push_back(static_cast<int>(i));
        }
    }
    // Ties are broken by index so the order does not depend on the sort implementation.
    std::sort(candidates_.begin(), candidates_.end(), [&](int a, int b) {
        const float pa = probs[static_cast<std::size_t>(a)];
        const float pb = probs[static_cast<std::size_t>(b)];
        return pa > pb || (pa == pb && a < b);
    });

    // Keep the smallest prefix whose probability mass exceeds top_p.
    float mass = 0.0f;
    std::size_t keep = candidates_.size();
    for (std::size_t i = 0; i < candidates_.size(); ++i) {
        mass += probs[static_cast<std::size_t>(candidates_[i])];
        if (mass > config_.top_p) {
            keep = i + 1;
            break;
        }
    }

    const float r = coin * mass;
    float cdf = 0.0f;
    for (std::size_t i = 0; i < keep; ++i) {
        cdf += probs[static_cast<std::size_t>(candidates_[i])];
        if (r < cdf) {
            return candidates_[i];
        }
    }
    return candidates_[keep - 1];
}

}  // namespace lumen
