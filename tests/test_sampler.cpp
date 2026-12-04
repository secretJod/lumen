// Sampler: argmax, temperature, top-p nucleus, seeding and the sampled distribution.

#include "lumen/config.hpp"
#include "lumen/sampler.hpp"

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace {

using lumen::Sampler;
using lumen::SamplerConfig;

std::vector<float> log_probs(const std::vector<float>& probs) {
    std::vector<float> out;
    for (const float p : probs) out.push_back(std::log(p));
    return out;
}

TEST(Sampler, ArgmaxPicksLargestFirstOnTies) {
    const std::vector<float> v = {0.1f, 3.0f, -2.0f, 3.0f};
    EXPECT_EQ(Sampler::argmax(v), 1);
    EXPECT_THROW((void)Sampler::argmax(std::vector<float>{}), lumen::Error);
}

TEST(Sampler, SoftmaxSumsToOneWithoutOverflow) {
    std::vector<float> v = {1000.0f, 1001.0f, 999.0f};
    Sampler::softmax(v);
    EXPECT_NEAR(v[0] + v[1] + v[2], 1.0f, 1e-6f);
    EXPECT_GT(v[1], v[0]);
    EXPECT_GT(v[0], v[2]);
}

TEST(Sampler, TemperatureZeroIsGreedy) {
    Sampler s({.temperature = 0.0f, .top_p = 0.9f, .seed = 7});
    for (int i = 0; i < 20; ++i) {
        std::vector<float> logits = {0.5f, 2.0f, 1.9f, -1.0f};
        EXPECT_EQ(s.sample(logits), 1);
    }
}

TEST(Sampler, RejectsBadTemperature) {
    EXPECT_THROW(Sampler({.temperature = -0.1f, .top_p = 0.9f, .seed = 1}), lumen::Error);
    EXPECT_THROW(Sampler({.temperature = std::numeric_limits<float>::quiet_NaN(), .top_p = 0.9f, .seed = 1}), lumen::Error);
}

TEST(Sampler, TopPOnlyPicksFromNucleus) {
    // Sorted mass: 0.5, 0.8, 0.95, ... With top_p = 0.75 the nucleus is {2, 0}.
    const std::vector<float> probs = {0.3f, 0.02f, 0.5f, 0.15f, 0.03f};
    Sampler s({.temperature = 1.0f, .top_p = 0.75f, .seed = 3});
    std::array<int, 5> counts{};
    for (int i = 0; i < 2000; ++i) {
        std::vector<float> logits = log_probs(probs);
        ++counts[static_cast<std::size_t>(s.sample(logits))];
    }
    EXPECT_EQ(counts[1] + counts[3] + counts[4], 0);
    EXPECT_GT(counts[0], 0);
    // Renormalised: 0.5 / 0.8 = 0.625 for token 2.
    EXPECT_NEAR(counts[2] / 2000.0, 0.625, 0.05);
}

TEST(Sampler, SameSeedSameSequence) {
    const SamplerConfig cfg{.temperature = 1.0f, .top_p = 0.9f, .seed = 1234};
    Sampler a(cfg);
    Sampler b(cfg);
    Sampler c({.temperature = 1.0f, .top_p = 0.9f, .seed = 4321});
    std::vector<int> sa, sb, sc;
    for (int i = 0; i < 200; ++i) {
        std::vector<float> la(16), lb(16), lc(16);
        for (std::size_t k = 0; k < 16; ++k) la[k] = lb[k] = lc[k] = static_cast<float>(k % 5) * 0.3f;
        sa.push_back(a.sample(la));
        sb.push_back(b.sample(lb));
        sc.push_back(c.sample(lc));
    }
    EXPECT_EQ(sa, sb);
    EXPECT_NE(sa, sc);
}

TEST(Sampler, MatchesLlama2cXorshift) {
    // First values of llama2.c's random_f32 for seed 42, computed by hand from its xorshift64*.
    Sampler s({.temperature = 1.0f, .top_p = 0.9f, .seed = 42});
    std::uint64_t state = 42;
    for (int i = 0; i < 5; ++i) {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        const auto u = static_cast<std::uint32_t>((state * 0x2545F4914F6CDD1DULL) >> 32);
        EXPECT_EQ(s.random_float(), static_cast<float>(u >> 8) / 16777216.0f);
    }
    Sampler zero({.temperature = 1.0f, .top_p = 0.9f, .seed = 0});
    EXPECT_NE(zero.random_float(), zero.random_float());  // seed 0 must not get stuck at 0
}

TEST(Sampler, FullDistributionMatchesProbabilities) {
    const std::vector<float> probs = {0.1f, 0.2f, 0.3f, 0.4f};
    Sampler s({.temperature = 1.0f, .top_p = 1.0f, .seed = 99});
    std::array<int, 4> counts{};
    const int n = 20000;
    for (int i = 0; i < n; ++i) {
        std::vector<float> logits = log_probs(probs);
        ++counts[static_cast<std::size_t>(s.sample(logits))];
    }
    for (std::size_t k = 0; k < probs.size(); ++k) {
        EXPECT_NEAR(counts[k] / static_cast<double>(n), probs[k], 0.02) << "token " << k;
    }
}

TEST(Sampler, HighTemperatureFlattens) {
    const std::vector<float> logits0 = {0.0f, 2.0f};
    Sampler hot({.temperature = 100.0f, .top_p = 1.0f, .seed = 5});
    int ones = 0;
    const int n = 4000;
    for (int i = 0; i < n; ++i) {
        std::vector<float> l = logits0;
        ones += hot.sample(l);
    }
    EXPECT_NEAR(ones / static_cast<double>(n), 0.5, 0.05);  // e^(0.02)/(1+e^(0.02)) ~ 0.505
}

}  // namespace
