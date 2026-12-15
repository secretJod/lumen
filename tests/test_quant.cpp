// int8 weights: the quantizer's error bound, the int8 kernels on every backend, and int8 models
// against float32 ones.

#include "backends_under_test.hpp"
#include "lumen/backend.hpp"
#include "lumen/generate.hpp"
#include "lumen/model.hpp"
#include "lumen/quant.hpp"
#include "model_fixture.hpp"
#include "temp_path.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace {

TEST(Quantize, ErrorIsAtMostHalfAStep) {
    auto w = ref::random_floats(32 * 40, 3, 2.0f);
    w[5] = 0.0f;
    w[40] = 1e-30f;
    const auto q = lumen::quantize_q8(w);
    ASSERT_EQ(q.values.size(), w.size());
    ASSERT_EQ(q.scales.size(), w.size() / 32);
    for (std::size_t g = 0; g < q.scales.size(); ++g) {
        float max_abs = 0.0f;
        for (std::size_t i = 0; i < 32; ++i) max_abs = std::max(max_abs, std::abs(w[g * 32 + i]));
        EXPECT_FLOAT_EQ(q.scales[g], max_abs / 127.0f);
    }
    for (std::size_t i = 0; i < w.size(); ++i) {
        const float step = q.scales[i / 32];
        ASSERT_LE(std::abs(w[i] - q.dequantize(i)), 0.5f * step * (1.0f + 1e-5f)) << "at " << i;
        ASSERT_GE(q.values[i], -127);
    }
}

TEST(Quantize, ZeroGroupAndExtremes) {
    std::vector<float> w(64, 0.0f);
    w[33] = -3.0f;
    w[34] = 3.0f;
    const auto q = lumen::quantize_q8(w);
    EXPECT_EQ(q.scales[0], 0.0f);
    for (int i = 0; i < 32; ++i) EXPECT_EQ(q.values[static_cast<std::size_t>(i)], 0);
    EXPECT_EQ(q.values[33], -127);
    EXPECT_EQ(q.values[34], 127);
    EXPECT_FLOAT_EQ(q.dequantize(34), 3.0f);
}

TEST(Quantize, SizeMustBeMultipleOfGroup) {
    const std::vector<float> w(33, 1.0f);
    EXPECT_THROW((void)lumen::quantize_q8(w), lumen::Error);
}

class Q8Kernels : public ::testing::TestWithParam<std::string> {
protected:
    std::unique_ptr<lumen::Backend> backend = lumen::make_backend(GetParam(), 4);

    struct Weights {
        lumen::QuantizedTensor host;
        lumen::Buffer values, scales;
        [[nodiscard]] lumen::QView view() const { return {values.view(), scales.view()}; }
    };
    Weights upload(const std::vector<float>& w) {
        Weights out{lumen::quantize_q8(w), {}, {}};
        out.values = backend->upload_bytes(std::as_bytes(std::span(out.host.values)));
        out.scales = backend->upload(out.host.scales);
        return out;
    }
    std::vector<float> down(const lumen::Buffer& b) {
        std::vector<float> out(b.size());
        backend->download(b.view(), out);
        return out;
    }
};

// The reference multiplies by the dequantized weights in double precision.
ref::Vec q8_reference(const lumen::QuantizedTensor& q, const std::vector<float>& x, int n, int d) {
    ref::Vec w(q.values.size());
    for (std::size_t i = 0; i < w.size(); ++i) w[i] = q.dequantize(i);
    return ref::matmul(ref::to_double(x), w, n, d);
}

TEST_P(Q8Kernels, MatmulMatchesDequantizedReference) {
    for (const auto& [n, d] : {std::pair{32, 1}, std::pair{64, 13}, std::pair{288, 768}, std::pair{1376, 40}}) {
        const auto x = ref::random_floats(static_cast<std::size_t>(n), 1);
        const auto w = ref::random_floats(static_cast<std::size_t>(n * d), 2);
        const auto bw = upload(w);
        auto bx = backend->upload(x);
        auto out = backend->allocate(static_cast<std::size_t>(d));
        backend->matmul_q8(out.view(), bx.view(), bw.view(), n, d);
        const auto got = down(out);
        const auto want = q8_reference(bw.host, x, n, d);
        for (std::size_t i = 0; i < got.size(); ++i) {
            ASSERT_NEAR(got[i], want[i], 1e-4 * (1.0 + std::abs(want[i]))) << n << "x" << d << " row " << i;
        }
    }
}

TEST_P(Q8Kernels, MatmulOfMisalignedInput) {
    const int n = 64, d = 9;
    const auto x = ref::random_floats(static_cast<std::size_t>(n) + 1, 4);
    const auto w = ref::random_floats(static_cast<std::size_t>(n * d), 5);
    const auto bw = upload(w);
    auto bx = backend->upload(x);
    auto out = backend->allocate(static_cast<std::size_t>(d));
    backend->matmul_q8(out.view(), bx.sub(1, static_cast<std::size_t>(n)), bw.view(), n, d);
    const auto got = down(out);
    const auto want = q8_reference(bw.host, std::vector<float>(x.begin() + 1, x.end()), n, d);
    for (std::size_t i = 0; i < got.size(); ++i) ASSERT_NEAR(got[i], want[i], 1e-4 * (1.0 + std::abs(want[i])));
}

TEST_P(Q8Kernels, DequantizeRow) {
    const int n = 96, d = 7;
    const auto w = ref::random_floats(static_cast<std::size_t>(n * d), 6);
    const auto bw = upload(w);
    auto out = backend->allocate(static_cast<std::size_t>(n));
    backend->dequantize_row(out.view(), bw.view(), 5, n);
    const auto got = down(out);
    for (std::size_t i = 0; i < got.size(); ++i) {
        ASSERT_EQ(got[i], bw.host.dequantize(5 * static_cast<std::size_t>(n) + i));
    }
}

TEST_P(Q8Kernels, RejectsRowsNotMultipleOf32) {
    const auto w = upload(std::vector<float>(64, 1.0f));
    auto x = backend->allocate(16);
    auto out = backend->allocate(4);
    EXPECT_THROW(backend->matmul_q8(out.view(), x.view(), w.view(), 16, 4), lumen::Error);
}

INSTANTIATE_TEST_SUITE_P(AllBackends, Q8Kernels, ::testing::ValuesIn(fixture::backends_under_test()),
                         [](const auto& param_info) { return param_info.param; });

#ifdef LUMEN_HAS_CUDA
TEST(Q8Parity, CudaMatchesCpu) {
    const int n = 288, d = 32000;
    const auto x = ref::random_floats(static_cast<std::size_t>(n), 8);
    const auto q = lumen::quantize_q8(ref::random_floats(static_cast<std::size_t>(n) * d, 9));
    std::vector<std::vector<float>> results;
    for (const char* name : {"cpu", "cuda"}) {
        auto b = lumen::make_backend(name, 4);
        auto values = b->upload_bytes(std::as_bytes(std::span(q.values)));
        auto scales = b->upload(q.scales);
        auto bx = b->upload(x);
        auto out = b->allocate(static_cast<std::size_t>(d));
        b->matmul_q8(out.view(), bx.view(), {values.view(), scales.view()}, n, d);
        std::vector<float> host(static_cast<std::size_t>(d));
        b->download(out.view(), host);
        results.push_back(host);
    }
    for (std::size_t i = 0; i < results[0].size(); ++i) {
        ASSERT_NEAR(results[1][i], results[0][i], 1e-5 * (1.0 + std::abs(results[0][i]))) << "row " << i;
    }
}
#endif

lumen::Config tiny() {
    lumen::Config c;
    c.dim = 64;
    c.hidden_dim = 160;
    c.n_layers = 3;
    c.n_heads = 8;
    c.n_kv_heads = 2;
    c.vocab_size = 50;
    c.seq_len = 24;
    c.shared_classifier = false;
    return c;
}

// Largest |int8 - f32| logit difference, relative to the largest |f32| logit, over a run of tokens.
double max_relative_logit_error(const lumen::Checkpoint& ckpt, const std::string& backend_name, int steps,
                                double* max_abs_out = nullptr) {
    auto b = lumen::make_backend(backend_name, 4);
    lumen::Transformer f32(ckpt, *b);
    lumen::Transformer q8(ckpt, *b, {.weights = lumen::WeightFormat::int8});
    double worst_rel = 0.0, worst_abs = 0.0;
    int token = 1;
    for (int pos = 0; pos < steps; ++pos) {
        const auto f32_logits = f32.forward(token, pos);
        const std::vector<float> want(f32_logits.begin(), f32_logits.end());
        const auto got = q8.forward(token, pos);
        double max_logit = 0.0, max_err = 0.0;
        for (std::size_t i = 0; i < want.size(); ++i) {
            max_logit = std::max(max_logit, std::abs(static_cast<double>(want[i])));
            max_err = std::max(max_err, std::abs(static_cast<double>(got[i]) - want[i]));
        }
        worst_abs = std::max(worst_abs, max_err);
        worst_rel = std::max(worst_rel, max_err / max_logit);
        token = static_cast<int>(std::max_element(want.begin(), want.end()) - want.begin());
    }
    if (max_abs_out != nullptr) *max_abs_out = worst_abs;
    return worst_rel;
}

TEST(Int8Model, LogitsCloseToFloat32) {
    const fixture::RandomModel m(tiny());
    const fixture::TempPath file;
    m.write(file.get());
    const lumen::Checkpoint ckpt(file.get());
    for (const auto& name : fixture::backends_under_test()) {
        EXPECT_LT(max_relative_logit_error(ckpt, name, 24), 0.03) << name;
    }
}

TEST(Int8Model, UsesLessMemory) {
    const fixture::RandomModel m(tiny());
    const fixture::TempPath file;
    m.write(file.get());
    const lumen::Checkpoint ckpt(file.get());
    auto b = lumen::make_backend("cpu", 1);
    const lumen::Transformer f32(ckpt, *b);
    const lumen::Transformer q8(ckpt, *b, {.weights = lumen::WeightFormat::int8});
    EXPECT_LT(q8.weight_bytes() * 3, f32.weight_bytes());
}

TEST(Int8Model, RejectsDimNotMultipleOf32) {
    auto c = tiny();
    c.dim = 48;
    c.n_heads = 6;
    c.n_kv_heads = 2;
    const fixture::RandomModel m(c);
    const fixture::TempPath file;
    m.write(file.get());
    const lumen::Checkpoint ckpt(file.get());
    auto b = lumen::make_backend("cpu", 1);
    EXPECT_THROW(lumen::Transformer(ckpt, *b, {.weights = lumen::WeightFormat::int8}), lumen::Error);
}

#ifdef LUMEN_HAS_CUDA
TEST(Int8Model, CudaLogitsMatchCpu) {
    const fixture::RandomModel m(tiny());
    const fixture::TempPath file;
    m.write(file.get());
    const lumen::Checkpoint ckpt(file.get());
    auto cpu = lumen::make_backend("cpu", 4);
    auto gpu = lumen::make_backend("cuda");
    lumen::Transformer a(ckpt, *cpu, {.weights = lumen::WeightFormat::int8});
    lumen::Transformer b(ckpt, *gpu, {.weights = lumen::WeightFormat::int8});
    for (int pos = 0; pos < ckpt.config().seq_len; ++pos) {
        const int token = (pos * 7 + 1) % ckpt.config().vocab_size;
        const auto cpu_logits = a.forward(token, pos);
        const std::vector<float> want(cpu_logits.begin(), cpu_logits.end());
        const auto got = b.forward(token, pos);
        for (std::size_t i = 0; i < got.size(); ++i) {
            ASSERT_NEAR(got[i], want[i], 1e-4 * (1.0 + std::abs(want[i]))) << "pos " << pos << ", logit " << i;
        }
    }
}
#endif

// With a real checkpoint (LUMEN_MODEL, LUMEN_TOKENIZER): int8 logits stay close to float32, and the
// greedy text is reported next to the float32 text (it is allowed to diverge, so only printed).
TEST(Int8Model, RealCheckpoint) {
    const char* model_path = std::getenv("LUMEN_MODEL");
    const char* tok_path = std::getenv("LUMEN_TOKENIZER");
    if (model_path == nullptr || tok_path == nullptr) {
        GTEST_SKIP() << "set LUMEN_MODEL and LUMEN_TOKENIZER to run this test";
    }
    const lumen::Checkpoint ckpt(model_path);
    const lumen::Tokenizer tok(tok_path, ckpt.config().vocab_size);
    for (const auto& name : fixture::backends_under_test()) {
        double max_abs = 0.0;
        const double rel = max_relative_logit_error(ckpt, name, 64, &max_abs);
        std::printf("[%s] int8 vs f32 over 64 positions: max abs logit error %.4f, relative to max |logit| %.4f\n",
                    name.c_str(), max_abs, rel);
        EXPECT_LT(rel, 0.05) << name;

        auto b = lumen::make_backend(name, 4);
        std::string texts[2];
        for (int i = 0; i < 2; ++i) {
            lumen::Transformer model(ckpt, *b, {.weights = i == 0 ? lumen::WeightFormat::f32 : lumen::WeightFormat::int8});
            lumen::Sampler sampler({.temperature = 0.0f, .top_p = 0.9f, .seed = 1});
            (void)lumen::generate(model, tok, sampler, "Once upon a time", 128, [&](std::string_view p) { texts[i] += p; });
        }
        std::printf("[%s] greedy text identical: %s\n", name.c_str(), texts[0] == texts[1] ? "yes" : "no");
        EXPECT_FALSE(texts[1].empty());
    }
}

}  // namespace
