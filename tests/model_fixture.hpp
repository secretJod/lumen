#pragma once

// Builds small random models in the llama2.c checkpoint format and runs them through an independent
// double-precision forward pass (built from reference.hpp), so the real loader and forward pass can be
// checked without downloading anything.

#include "lumen/config.hpp"
#include "reference.hpp"

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace fixture {

namespace fs = std::filesystem;

struct RandomModel {
    lumen::Config c;
    std::vector<float> embedding, rms_att, wq, wk, wv, wo, rms_ffn, w1, w2, w3, rms_final, freq_cis, classifier;

    explicit RandomModel(const lumen::Config& config, std::uint32_t seed = 1234) : c(config) {
        const auto L = static_cast<std::size_t>(c.n_layers);
        const auto dim = static_cast<std::size_t>(c.dim);
        const auto hidden = static_cast<std::size_t>(c.hidden_dim);
        const auto kv = static_cast<std::size_t>(c.kv_dim());
        const auto vocab = static_cast<std::size_t>(c.vocab_size);
        // Small weights keep activations in a range where float32 and double agree closely.
        const float s = 0.2f;
        embedding = ref::random_floats(vocab * dim, seed + 1, 1.0f);
        rms_att = ref::random_floats(L * dim, seed + 2, 1.0f);
        wq = ref::random_floats(L * dim * dim, seed + 3, s);
        wk = ref::random_floats(L * kv * dim, seed + 4, s);
        wv = ref::random_floats(L * kv * dim, seed + 5, s);
        wo = ref::random_floats(L * dim * dim, seed + 6, s);
        rms_ffn = ref::random_floats(L * dim, seed + 7, 1.0f);
        w1 = ref::random_floats(L * hidden * dim, seed + 8, s);
        w2 = ref::random_floats(L * dim * hidden, seed + 9, s);
        w3 = ref::random_floats(L * hidden * dim, seed + 10, s);
        rms_final = ref::random_floats(dim, seed + 11, 1.0f);
        // Unused by lumen, but present in real files: seq_len * head_dim/2 values, twice.
        freq_cis = ref::random_floats(static_cast<std::size_t>(c.seq_len) * static_cast<std::size_t>(c.head_dim()), seed + 12);
        if (!c.shared_classifier) {
            classifier = ref::random_floats(vocab * dim, seed + 13, s);
        }
    }

    // Writes the checkpoint; `drop_bytes` cuts that many bytes off the end to fake a truncated file.
    void write(const fs::path& path, std::size_t drop_bytes = 0) const {
        std::string bytes;
        auto put = [&](const void* p, std::size_t n) { bytes.append(static_cast<const char*>(p), n); };
        const std::int32_t header[7] = {c.dim, c.hidden_dim, c.n_layers, c.n_heads, c.n_kv_heads,
                                        c.shared_classifier ? c.vocab_size : -c.vocab_size, c.seq_len};
        put(header, sizeof(header));
        for (const auto* t : {&embedding, &rms_att, &wq, &wk, &wv, &wo, &rms_ffn, &w1, &w2, &w3, &rms_final, &freq_cis}) {
            put(t->data(), t->size() * sizeof(float));
        }
        if (!c.shared_classifier) {
            put(classifier.data(), classifier.size() * sizeof(float));
        }
        bytes.resize(bytes.size() - drop_bytes);
        std::ofstream(path, std::ios::binary).write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    }
};

// Slice [offset, offset + count) of a float tensor as doubles.
inline ref::Vec slice(const std::vector<float>& v, std::size_t offset, std::size_t count) {
    return {v.begin() + static_cast<std::ptrdiff_t>(offset), v.begin() + static_cast<std::ptrdiff_t>(offset + count)};
}

// Llama forward pass in double precision with its own KV cache.
class ReferenceModel {
public:
    explicit ReferenceModel(const RandomModel& m)
        : m_(m),
          keys_(static_cast<std::size_t>(m.c.n_layers), ref::Vec(static_cast<std::size_t>(m.c.seq_len * m.c.kv_dim()))),
          values_(keys_) {}

    ref::Vec forward(int token, int pos) {
        const auto& c = m_.c;
        const auto dim = static_cast<std::size_t>(c.dim);
        const auto hidden = static_cast<std::size_t>(c.hidden_dim);
        const auto kv = static_cast<std::size_t>(c.kv_dim());

        ref::Vec x = slice(m_.embedding, static_cast<std::size_t>(token) * dim, dim);
        for (std::size_t l = 0; l < static_cast<std::size_t>(c.n_layers); ++l) {
            const ref::Vec xn = ref::rmsnorm(x, slice(m_.rms_att, l * dim, dim), c.norm_eps);
            ref::Vec q = ref::matmul(xn, slice(m_.wq, l * dim * dim, dim * dim), c.dim, c.dim);
            ref::Vec k = ref::matmul(xn, slice(m_.wk, l * kv * dim, kv * dim), c.dim, c.kv_dim());
            const ref::Vec v = ref::matmul(xn, slice(m_.wv, l * kv * dim, kv * dim), c.dim, c.kv_dim());
            ref::rope_inplace(q, pos, c.head_dim(), c.rope_theta);
            ref::rope_inplace(k, pos, c.head_dim(), c.rope_theta);
            std::copy(k.begin(), k.end(), keys_[l].begin() + static_cast<std::ptrdiff_t>(static_cast<std::size_t>(pos) * kv));
            std::copy(v.begin(), v.end(), values_[l].begin() + static_cast<std::ptrdiff_t>(static_cast<std::size_t>(pos) * kv));

            const ref::Vec att = ref::attention(q, keys_[l], values_[l], pos, c);
            const ref::Vec o = ref::matmul(att, slice(m_.wo, l * dim * dim, dim * dim), c.dim, c.dim);
            for (std::size_t i = 0; i < dim; ++i) x[i] += o[i];

            const ref::Vec xf = ref::rmsnorm(x, slice(m_.rms_ffn, l * dim, dim), c.norm_eps);
            ref::Vec h1 = ref::matmul(xf, slice(m_.w1, l * hidden * dim, hidden * dim), c.dim, c.hidden_dim);
            const ref::Vec h3 = ref::matmul(xf, slice(m_.w3, l * hidden * dim, hidden * dim), c.dim, c.hidden_dim);
            for (std::size_t i = 0; i < hidden; ++i) h1[i] = ref::silu(h1[i]) * h3[i];
            const ref::Vec f = ref::matmul(h1, slice(m_.w2, l * dim * hidden, dim * hidden), c.hidden_dim, c.dim);
            for (std::size_t i = 0; i < dim; ++i) x[i] += f[i];
        }
        x = ref::rmsnorm(x, slice(m_.rms_final, 0, dim), c.norm_eps);
        const auto& cls = c.shared_classifier ? m_.embedding : m_.classifier;
        return ref::matmul(x, slice(cls, 0, cls.size()), c.dim, c.vocab_size);
    }

private:
    const RandomModel& m_;
    std::vector<ref::Vec> keys_, values_;
};

}  // namespace fixture
