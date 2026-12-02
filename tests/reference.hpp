#pragma once

// Straightforward double-precision versions of each kernel. They favour obviousness over speed and
// share no code with the backends, so a test that compares the two checks the backend for real.

#include "lumen/config.hpp"

#include <cmath>
#include <cstddef>
#include <random>
#include <vector>

namespace ref {

using Vec = std::vector<double>;

inline std::vector<float> random_floats(std::size_t n, std::uint32_t seed, float scale = 1.0f) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-scale, scale);
    std::vector<float> v(n);
    for (auto& x : v) {
        x = dist(rng);
    }
    return v;
}

inline Vec to_double(const std::vector<float>& v) { return {v.begin(), v.end()}; }

// out[i] = sum_j W[i][j] * x[j], with W of shape (d, n) stored row-major.
inline Vec matmul(const Vec& x, const Vec& w, int n, int d) {
    Vec out(static_cast<std::size_t>(d), 0.0);
    for (int i = 0; i < d; ++i) {
        for (int j = 0; j < n; ++j) {
            out[static_cast<std::size_t>(i)] += w[static_cast<std::size_t>(i * n + j)] * x[static_cast<std::size_t>(j)];
        }
    }
    return out;
}

inline Vec rmsnorm(const Vec& x, const Vec& weight, double eps) {
    double ss = 0.0;
    for (const double v : x) {
        ss += v * v;
    }
    const double scale = 1.0 / std::sqrt(ss / static_cast<double>(x.size()) + eps);
    Vec out(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) {
        out[i] = weight[i] * x[i] * scale;
    }
    return out;
}

inline void softmax(Vec& x) {
    double max = x[0];
    for (const double v : x) {
        max = std::max(max, v);
    }
    double sum = 0.0;
    for (double& v : x) {
        v = std::exp(v - max);
        sum += v;
    }
    for (double& v : x) {
        v /= sum;
    }
}

// Rotates each (even, odd) pair inside every head by pos * theta^(-pair_index / head_dim).
inline void rope_inplace(Vec& v, int pos, int head_dim, double theta) {
    for (std::size_t base = 0; base < v.size(); base += static_cast<std::size_t>(head_dim)) {
        for (int i = 0; i < head_dim; i += 2) {
            const double angle = pos / std::pow(theta, static_cast<double>(i) / head_dim);
            const double a = v[base + static_cast<std::size_t>(i)];
            const double b = v[base + static_cast<std::size_t>(i) + 1];
            v[base + static_cast<std::size_t>(i)] = a * std::cos(angle) - b * std::sin(angle);
            v[base + static_cast<std::size_t>(i) + 1] = a * std::sin(angle) + b * std::cos(angle);
        }
    }
}

// Causal attention for one query over cache rows 0..pos (each row is kv_dim wide).
inline Vec attention(const Vec& q, const Vec& keys, const Vec& values, int pos, const lumen::Config& c) {
    const int hd = c.head_dim();
    const int kv_dim = c.kv_dim();
    Vec out(static_cast<std::size_t>(c.dim), 0.0);
    for (int h = 0; h < c.n_heads; ++h) {
        const int kv_head = h / c.kv_group();
        Vec scores(static_cast<std::size_t>(pos) + 1);
        for (int t = 0; t <= pos; ++t) {
            double s = 0.0;
            for (int i = 0; i < hd; ++i) {
                s += q[static_cast<std::size_t>(h * hd + i)] * keys[static_cast<std::size_t>(t * kv_dim + kv_head * hd + i)];
            }
            scores[static_cast<std::size_t>(t)] = s / std::sqrt(static_cast<double>(hd));
        }
        softmax(scores);
        for (int t = 0; t <= pos; ++t) {
            for (int i = 0; i < hd; ++i) {
                out[static_cast<std::size_t>(h * hd + i)] +=
                    scores[static_cast<std::size_t>(t)] * values[static_cast<std::size_t>(t * kv_dim + kv_head * hd + i)];
            }
        }
    }
    return out;
}

inline double silu(double x) { return x / (1.0 + std::exp(-x)); }

}  // namespace ref
