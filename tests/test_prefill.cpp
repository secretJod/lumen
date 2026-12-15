// Batched prompt processing: the batched kernels against the single-token ones, and
// Transformer::forward_prompt against feeding the prompt one token at a time.

#include "backends_under_test.hpp"
#include "lumen/backend.hpp"
#include "lumen/generate.hpp"
#include "lumen/model.hpp"
#include "lumen/quant.hpp"
#include "model_fixture.hpp"
#include "temp_path.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <cstdlib>
#include <string>
#include <vector>

namespace {

class BatchKernels : public ::testing::TestWithParam<std::string> {
protected:
    std::unique_ptr<lumen::Backend> backend = lumen::make_backend(GetParam(), 4);
    std::vector<float> down(const lumen::Buffer& b) {
        std::vector<float> out(b.size());
        backend->download(b.view(), out);
        return out;
    }
};

void expect_near(const std::vector<float>& got, const std::vector<float>& want, double tol) {
    ASSERT_EQ(got.size(), want.size());
    for (std::size_t i = 0; i < got.size(); ++i) {
        ASSERT_NEAR(got[i], want[i], tol * (1.0 + std::abs(want[i]))) << "at " << i;
    }
}

TEST_P(BatchKernels, MatmulBatchMatchesSingle) {
    for (const auto& [n, d, batch] : {std::tuple{37, 13, 3}, std::tuple{64, 96, 17}, std::tuple{288, 768, 9}}) {
        const auto x = ref::random_floats(static_cast<std::size_t>(n * batch), 1);
        const auto w = ref::random_floats(static_cast<std::size_t>(n * d), 2);
        auto bx = backend->upload(x), bw = backend->upload(w);
        auto batched = backend->allocate(static_cast<std::size_t>(d * batch));
        auto single = backend->allocate(static_cast<std::size_t>(d * batch));
        backend->matmul_batch(batched.view(), bx.view(), bw.view(), n, d, batch);
        backend->Backend::matmul_batch(single.view(), bx.view(), bw.view(), n, d, batch);  // the plain loop
        expect_near(down(batched), down(single), 1e-5);
    }
}

TEST_P(BatchKernels, MatmulQ8BatchMatchesSingle) {
    const int n = 96, d = 40, batch = 11;
    const auto x = ref::random_floats(static_cast<std::size_t>(n * batch), 3);
    const auto q = lumen::quantize_q8(ref::random_floats(static_cast<std::size_t>(n * d), 4));
    auto values = backend->upload_bytes(std::as_bytes(std::span(q.values)));
    auto scales = backend->upload(q.scales);
    const lumen::QView w{values.view(), scales.view()};
    auto bx = backend->upload(x);
    auto batched = backend->allocate(static_cast<std::size_t>(d * batch));
    auto single = backend->allocate(static_cast<std::size_t>(d * batch));
    backend->matmul_q8_batch(batched.view(), bx.view(), w, n, d, batch);
    backend->Backend::matmul_q8_batch(single.view(), bx.view(), w, n, d, batch);
    expect_near(down(batched), down(single), 1e-5);
}

TEST_P(BatchKernels, RmsnormRopeAttentionBatchMatchSingle) {
    lumen::Config c;
    c.dim = 64;
    c.hidden_dim = 96;
    c.n_layers = 1;
    c.n_heads = 8;
    c.n_kv_heads = 2;
    c.vocab_size = 32;
    c.seq_len = 80;
    const int batch = 37, pos0 = 40;  // spans more than one attention chunk
    const auto dim = static_cast<std::size_t>(c.dim), kv = static_cast<std::size_t>(c.kv_dim());
    const auto ub = static_cast<std::size_t>(batch);

    const auto x = ref::random_floats(dim * ub, 5);
    const auto weight = ref::random_floats(dim, 6);
    auto bx = backend->upload(x), bwt = backend->upload(weight);
    auto o1 = backend->allocate(dim * ub), o2 = backend->allocate(dim * ub);
    backend->rmsnorm_batch(o1.view(), bx.view(), bwt.view(), c.dim, batch, 1e-5f);
    backend->Backend::rmsnorm_batch(o2.view(), bx.view(), bwt.view(), c.dim, batch, 1e-5f);
    expect_near(down(o1), down(o2), 1e-6);

    const auto keys = ref::random_floats(static_cast<std::size_t>(c.seq_len) * kv, 7);
    const auto values = ref::random_floats(static_cast<std::size_t>(c.seq_len) * kv, 8);
    auto q1 = backend->upload(x), q2 = backend->upload(x);
    auto k1 = backend->upload(keys), k2 = backend->upload(keys);
    auto v = backend->upload(values);
    backend->rope_batch(q1.view(), k1.sub(static_cast<std::size_t>(pos0) * kv, ub * kv), pos0, batch, c);
    backend->Backend::rope_batch(q2.view(), k2.sub(static_cast<std::size_t>(pos0) * kv, ub * kv), pos0, batch, c);
    expect_near(down(q1), down(q2), 1e-6);
    expect_near(down(k1), down(k2), 1e-6);

    backend->attention_batch(o1.view(), q1.view(), k1.view(), v.view(), pos0, batch, c);
    backend->Backend::attention_batch(o2.view(), q1.view(), k1.view(), v.view(), pos0, batch, c);
    expect_near(down(o1), down(o2), 1e-5);
}

INSTANTIATE_TEST_SUITE_P(AllBackends, BatchKernels, ::testing::ValuesIn(fixture::backends_under_test()),
                         [](const auto& param_info) { return param_info.param; });

lumen::Config tiny() {
    lumen::Config c;
    c.dim = 64;
    c.hidden_dim = 160;
    c.n_layers = 3;
    c.n_heads = 8;
    c.n_kv_heads = 2;
    c.vocab_size = 50;
    c.seq_len = 40;
    c.shared_classifier = false;
    return c;
}

// forward_prompt for the first `split` tokens, then forward() for the rest, against forward() for
// every token. chunk < split makes forward_prompt run more than one batch.
void check_prompt(const std::string& backend_name, lumen::WeightFormat format, int chunk, double tol) {
    const fixture::RandomModel m(tiny());
    const fixture::TempPath file;
    m.write(file.get());
    const lumen::Checkpoint ckpt(file.get());
    auto b = lumen::make_backend(backend_name, 4);
    lumen::Transformer seq(ckpt, *b, {.weights = format});
    lumen::Transformer bat(ckpt, *b, {.weights = format, .prefill_chunk = chunk});

    std::vector<int> tokens;
    for (int i = 0; i < 30; ++i) tokens.push_back((i * 13 + 1) % 50);
    const int split = 23;
    std::vector<float> want;
    for (int pos = 0; pos < split; ++pos) {
        const auto l = seq.forward(tokens[static_cast<std::size_t>(pos)], pos);
        want.assign(l.begin(), l.end());
    }
    const auto got = bat.forward_prompt(std::span(tokens).first(static_cast<std::size_t>(split)), 0);
    expect_near(std::vector<float>(got.begin(), got.end()), want, tol);
    // The KV cache must be the same too: the following tokens see it.
    for (int pos = split; pos < 30; ++pos) {
        const auto w = seq.forward(tokens[static_cast<std::size_t>(pos)], pos);
        want.assign(w.begin(), w.end());
        const auto g = bat.forward(tokens[static_cast<std::size_t>(pos)], pos);
        expect_near(std::vector<float>(g.begin(), g.end()), want, tol);
    }
}

TEST(Prefill, MatchesTokenByToken) {
    for (const auto& name : fixture::backends_under_test()) {
        const double tol = name == "cpu" ? 0.0 : 1e-4;  // the CPU computes the same dot products
        for (const int chunk : {128, 5, 1}) {
            SCOPED_TRACE(name + " chunk " + std::to_string(chunk));
            check_prompt(name, lumen::WeightFormat::f32, chunk, tol);
            check_prompt(name, lumen::WeightFormat::int8, chunk, tol);
        }
    }
}

TEST(Prefill, RejectsPromptBeyondContext) {
    const fixture::RandomModel m(tiny());
    const fixture::TempPath file;
    m.write(file.get());
    const lumen::Checkpoint ckpt(file.get());
    auto b = lumen::make_backend("cpu", 1);
    lumen::Transformer model(ckpt, *b);
    const std::vector<int> tokens(10, 1);
    EXPECT_THROW((void)model.forward_prompt(tokens, 35), lumen::Error);
    EXPECT_THROW((void)model.forward_prompt({}, 0), lumen::Error);
    const std::vector<int> bad{1, 50};
    EXPECT_THROW((void)model.forward_prompt(bad, 0), lumen::Error);
}

// Real checkpoint: a long prompt gives the same greedy text batched and token by token.
TEST(Prefill, RealCheckpointSameGreedyText) {
    const char* model_path = std::getenv("LUMEN_MODEL");
    const char* tok_path = std::getenv("LUMEN_TOKENIZER");
    if (model_path == nullptr || tok_path == nullptr) {
        GTEST_SKIP() << "set LUMEN_MODEL and LUMEN_TOKENIZER to run this test";
    }
    const lumen::Checkpoint ckpt(model_path);
    const lumen::Tokenizer tok(tok_path, ckpt.config().vocab_size);
    const std::string prompt =
        "Once upon a time, there was a little girl named Lily. She loved to play outside in the park with her "
        "friends. One day, she saw a big red ball under a tree. She ran to get it, but a small dog got there first.";
    for (const auto& name : fixture::backends_under_test()) {
        for (const auto format : {lumen::WeightFormat::f32, lumen::WeightFormat::int8}) {
            auto b = lumen::make_backend(name, 4);
            std::string texts[2];
            for (int i = 0; i < 2; ++i) {
                lumen::Transformer model(ckpt, *b, {.weights = format});
                lumen::Sampler sampler({.temperature = 0.0f, .top_p = 0.9f, .seed = 1});
                (void)lumen::generate(model, tok, sampler, prompt, 160, [&](std::string_view p) { texts[i] += p; },
                                      /*batch_prompt=*/i == 1);
            }
            EXPECT_FALSE(texts[0].empty());
            EXPECT_EQ(texts[0], texts[1]) << name;
        }
    }
}

}  // namespace
