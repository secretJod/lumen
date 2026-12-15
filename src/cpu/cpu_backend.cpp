// Reference backend: plain C++ loops, parallelised with ThreadPool where the work is large.

#include "../backends.hpp"
#include "lumen/thread_pool.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace lumen::detail {

namespace {

constexpr auto kGroup = static_cast<std::size_t>(kQ8Group);

// Dot product with four independent accumulators so the compiler can vectorise it.
float dot(const float* a, const float* b, int n) noexcept {
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        s0 += a[i] * b[i];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
    }
    for (; i < n; ++i) {
        s0 += a[i] * b[i];
    }
    return (s0 + s1) + (s2 + s3);
}

void softmax(float* x, int n) noexcept {
    const float max = *std::max_element(x, x + n);
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) {
        x[i] = std::exp(x[i] - max);
        sum += x[i];
    }
    for (int i = 0; i < n; ++i) {
        x[i] /= sum;
    }
}

// Row `row` of an int8 matrix with rows of n weights, as floats. Every int8 kernel goes through this,
// so the single-token and batched paths compute exactly the same dot products.
void dequantize(float* out, QView w, std::size_t row, int n) noexcept {
    const auto un = static_cast<std::size_t>(n);
    const std::int8_t* q = w.data() + row * un;
    const float* scales = w.scales.data + row * (un / kGroup);
    for (std::size_t g = 0; g < un / kGroup; ++g) {
        const float s = scales[g];
        for (std::size_t i = 0; i < kGroup; ++i) {
            out[g * kGroup + i] = static_cast<float>(q[g * kGroup + i]) * s;
        }
    }
}

// Per-thread scratch for one dequantized row.
float* row_scratch(int n) {
    thread_local std::vector<float> scratch;
    if (scratch.size() < static_cast<std::size_t>(n)) scratch.resize(static_cast<std::size_t>(n));
    return scratch.data();
}

void require_size(View v, std::size_t n, const char* what) {
    if (v.size < n) {
        throw Error(std::string("cpu backend: ") + what + " is too small");
    }
}

class CpuBackend final : public Backend {
public:
    explicit CpuBackend(unsigned threads) : pool_(threads) {}

    [[nodiscard]] std::string_view name() const noexcept override { return "cpu"; }

    [[nodiscard]] Buffer allocate(std::size_t count) override {
        // Value-initialised, so the memory starts zeroed. deallocate() pairs with this new[].
        return {this, new float[count](), count};
    }

    [[nodiscard]] Buffer upload(std::span<const float> host) override {
        Buffer buffer = allocate(host.size());
        std::copy(host.begin(), host.end(), buffer.view().data);
        return buffer;
    }

    void download(View src, std::span<float> host) override {
        require_size(src, host.size(), "download source");
        std::copy_n(src.data, host.size(), host.begin());
    }

    void copy(View dst, View src) override {
        require_size(dst, src.size, "copy destination");
        std::memmove(dst.data, src.data, src.size * sizeof(float));
    }

    void rmsnorm(View out, View x, View weight, float eps) override {
        const auto n = static_cast<int>(x.size);
        require_size(out, x.size, "rmsnorm output");
        require_size(weight, x.size, "rmsnorm weight");
        const float scale = 1.0f / std::sqrt(dot(x.data, x.data, n) / static_cast<float>(n) + eps);
        for (int i = 0; i < n; ++i) {
            out.data[i] = weight.data[i] * (scale * x.data[i]);
        }
    }

    void matmul(View out, View x, View w, int n, int d) override {
        require_size(out, static_cast<std::size_t>(d), "matmul output");
        require_size(x, static_cast<std::size_t>(n), "matmul input");
        require_size(w, static_cast<std::size_t>(n) * static_cast<std::size_t>(d), "matmul weight");
        pool_.parallel_for(static_cast<std::size_t>(d), [&](std::size_t begin, std::size_t end) {
            for (std::size_t row = begin; row < end; ++row) {
                out.data[row] = dot(w.data + row * static_cast<std::size_t>(n), x.data, n);
            }
        });
    }

    void matmul_q8(View out, View x, QView w, int n, int d) override { matmul_q8_batch(out, x, w, n, d, 1); }

    void matmul_q8_batch(View out, View x, QView w, int n, int d, int batch) override {
        check_q8(w, n, d);
        const auto un = static_cast<std::size_t>(n);
        const auto ud = static_cast<std::size_t>(d);
        const auto ub = static_cast<std::size_t>(batch);
        require_size(out, ud * ub, "matmul output");
        require_size(x, un * ub, "matmul input");
        pool_.parallel_for(ud, [&](std::size_t begin, std::size_t end) {
            float* row = row_scratch(n);
            for (std::size_t r = begin; r < end; ++r) {
                dequantize(row, w, r, n);
                for (std::size_t t = 0; t < ub; ++t) out.data[t * ud + r] = dot(row, x.data + t * un, n);
            }
        });
    }

    void dequantize_row(View out, QView w, int row, int n) override {
        check_q8(w, n, row + 1);
        require_size(out, static_cast<std::size_t>(n), "dequantize output");
        dequantize(out.data, w, static_cast<std::size_t>(row), n);
    }

    // Each weight row is read once and used for every token while it is still in cache. The dot
    // products are the same as matmul's, so the results are bit for bit the same.
    void matmul_batch(View out, View x, View w, int n, int d, int batch) override {
        const auto un = static_cast<std::size_t>(n);
        const auto ud = static_cast<std::size_t>(d);
        const auto ub = static_cast<std::size_t>(batch);
        require_size(out, ud * ub, "matmul output");
        require_size(x, un * ub, "matmul input");
        require_size(w, un * ud, "matmul weight");
        pool_.parallel_for(ud, [&](std::size_t begin, std::size_t end) {
            for (std::size_t r = begin; r < end; ++r) {
                const float* row = w.data + r * un;
                for (std::size_t t = 0; t < ub; ++t) out.data[t * ud + r] = dot(row, x.data + t * un, n);
            }
        });
    }

    void rope(View q, View k, int pos, const Config& cfg) override {
        const int head_dim = cfg.head_dim();
        require_size(q, static_cast<std::size_t>(cfg.dim), "rope q");
        require_size(k, static_cast<std::size_t>(cfg.kv_dim()), "rope k");
        for (int i = 0; i < cfg.dim; i += 2) {
            const int pair = i % head_dim;
            const float freq = 1.0f / std::pow(cfg.rope_theta, static_cast<float>(pair) / static_cast<float>(head_dim));
            const float angle = static_cast<float>(pos) * freq;
            const float c = std::cos(angle);
            const float s = std::sin(angle);
            rotate(q.data + i, c, s);
            if (i < cfg.kv_dim()) {
                rotate(k.data + i, c, s);
            }
        }
    }

    void attention(View out, View q, View key_cache, View value_cache, int pos,
                   const Config& cfg) override {
        const int head_dim = cfg.head_dim();
        const int kv_dim = cfg.kv_dim();
        if (pos < 0 || pos >= cfg.seq_len) {
            throw Error("cpu backend: attention position is outside the context window");
        }
        const auto positions = static_cast<std::size_t>(pos) + 1;
        require_size(out, static_cast<std::size_t>(cfg.dim), "attention output");
        require_size(key_cache, positions * static_cast<std::size_t>(kv_dim), "key cache");
        require_size(value_cache, positions * static_cast<std::size_t>(kv_dim), "value cache");

        const auto heads = static_cast<std::size_t>(cfg.n_heads);
        scores_.resize(heads * static_cast<std::size_t>(cfg.seq_len));
        const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

        pool_.parallel_for(heads, [&](std::size_t begin, std::size_t end) {
            for (std::size_t h = begin; h < end; ++h) {
                const float* qh = q.data + h * static_cast<std::size_t>(head_dim);
                const std::size_t kv_offset = (h / static_cast<std::size_t>(cfg.kv_group())) * static_cast<std::size_t>(head_dim);
                float* att = scores_.data() + h * static_cast<std::size_t>(cfg.seq_len);

                for (std::size_t t = 0; t < positions; ++t) {
                    const float* kt = key_cache.data + t * static_cast<std::size_t>(kv_dim) + kv_offset;
                    att[t] = dot(qh, kt, head_dim) * scale;
                }
                softmax(att, static_cast<int>(positions));

                float* oh = out.data + h * static_cast<std::size_t>(head_dim);
                std::fill_n(oh, head_dim, 0.0f);
                for (std::size_t t = 0; t < positions; ++t) {
                    const float* vt = value_cache.data + t * static_cast<std::size_t>(kv_dim) + kv_offset;
                    for (int i = 0; i < head_dim; ++i) {
                        oh[i] += att[t] * vt[i];
                    }
                }
            }
        });
    }

    void swiglu(View gate, View up) override {
        require_size(up, gate.size, "swiglu up");
        for (std::size_t i = 0; i < gate.size; ++i) {
            const float g = gate.data[i];
            gate.data[i] = g / (1.0f + std::exp(-g)) * up.data[i];
        }
    }

    void add(View x, View y) override {
        require_size(y, x.size, "add operand");
        for (std::size_t i = 0; i < x.size; ++i) {
            x.data[i] += y.data[i];
        }
    }

protected:
    void deallocate(float* data) noexcept override { delete[] data; }

private:
    static void check_q8(QView w, int n, int d) {
        if (static_cast<std::size_t>(n) % kGroup != 0) throw Error("cpu backend: int8 rows must be a multiple of 32 long");
        const auto count = static_cast<std::size_t>(n) * static_cast<std::size_t>(d);
        require_size(w.values, count / 4, "int8 weight");
        require_size(w.scales, count / kGroup, "int8 scales");
    }

    static void rotate(float* v, float c, float s) noexcept {
        const float v0 = v[0];
        const float v1 = v[1];
        v[0] = v0 * c - v1 * s;
        v[1] = v0 * s + v1 * c;
    }

    ThreadPool pool_;
    std::vector<float> scores_;  // attention scratch: one row of seq_len per head
};

}  // namespace

std::unique_ptr<Backend> make_cpu_backend(unsigned threads) {
    return std::make_unique<CpuBackend>(threads);
}

}  // namespace lumen::detail
