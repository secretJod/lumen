// Checkpoint loading and the full forward pass, against the double-precision reference model.

#include "lumen/model.hpp"
#include "model_fixture.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>

namespace {

namespace fs = std::filesystem;

lumen::Config tiny(int n_kv_heads, bool shared) {
    lumen::Config c;
    c.dim = 64;
    c.hidden_dim = 160;
    c.n_layers = 3;
    c.n_heads = 8;
    c.n_kv_heads = n_kv_heads;
    c.vocab_size = 50;
    c.seq_len = 24;
    c.shared_classifier = shared;
    return c;
}

class TempPath {
public:
    TempPath() : path_(fs::temp_directory_path() / ("lumen-model-" + std::to_string(counter_++) + ".bin")) {}
    ~TempPath() { fs::remove(path_); }
    TempPath(const TempPath&) = delete;
    TempPath& operator=(const TempPath&) = delete;
    [[nodiscard]] const fs::path& get() const { return path_; }

private:
    static inline int counter_ = 0;
    fs::path path_;
};

TEST(Checkpoint, ReadsHeaderAndWeights) {
    const fixture::RandomModel m(tiny(2, false));
    const TempPath file;
    m.write(file.get());

    const lumen::Checkpoint ckpt(file.get());
    const auto& c = ckpt.config();
    EXPECT_EQ(c.dim, 64);
    EXPECT_EQ(c.n_kv_heads, 2);
    EXPECT_EQ(c.vocab_size, 50);  // stored as -50 to flag the separate classifier
    EXPECT_FALSE(c.shared_classifier);

    const auto& w = ckpt.weights();
    EXPECT_EQ(w.wk.size(), m.wk.size());
    EXPECT_EQ(w.w2.back(), m.w2.back());
    EXPECT_EQ(w.classifier.front(), m.classifier.front());  // read after the skipped RoPE tables
}

TEST(Checkpoint, SharedClassifierAliasesEmbedding) {
    const fixture::RandomModel m(tiny(8, true));
    const TempPath file;
    m.write(file.get());
    const lumen::Checkpoint ckpt(file.get());
    EXPECT_EQ(ckpt.weights().classifier.data(), ckpt.weights().token_embedding.data());
}

TEST(Checkpoint, TruncatedFileThrows) {
    const fixture::RandomModel m(tiny(8, false));
    const TempPath file;
    m.write(file.get(), /*drop_bytes=*/4);  // one float short
    EXPECT_THROW(lumen::Checkpoint{file.get()}, lumen::Error);
}

TEST(Checkpoint, InvalidHeaderThrows) {
    auto c = tiny(8, true);
    c.n_kv_heads = 3;  // 8 heads cannot be split into 3 groups
    const fixture::RandomModel m(tiny(8, true));
    fixture::RandomModel bad = m;
    bad.c = c;
    const TempPath file;
    bad.write(file.get());
    EXPECT_THROW(lumen::Checkpoint{file.get()}, lumen::Error);
}

TEST(Checkpoint, TooSmallFileThrows) {
    const TempPath file;
    std::ofstream(file.get(), std::ios::binary) << "abc";
    EXPECT_THROW(lumen::Checkpoint{file.get()}, lumen::Error);
}

// Runs a sequence of tokens through lumen and the reference and compares every logit at every step.
void check_forward_matches_reference(const lumen::Config& config) {
    const fixture::RandomModel m(config);
    const TempPath file;
    m.write(file.get());

    const lumen::Checkpoint ckpt(file.get());
    auto backend = lumen::make_backend("cpu", 4);
    lumen::Transformer model(ckpt, *backend);
    fixture::ReferenceModel reference(m);

    const int tokens[] = {1, 7, 42, 3, 3, 19, 0, 49, 25, 11};
    for (int pos = 0; pos < static_cast<int>(std::size(tokens)); ++pos) {
        const auto got = model.forward(tokens[pos], pos);
        const auto want = reference.forward(tokens[pos], pos);
        ASSERT_EQ(got.size(), want.size());
        for (std::size_t i = 0; i < got.size(); ++i) {
            ASSERT_NEAR(got[i], want[i], 1e-3 * (1.0 + std::abs(want[i])))
                << "pos " << pos << ", logit " << i;
        }
    }
}

TEST(Transformer, ForwardMatchesReferenceMultiHead) { check_forward_matches_reference(tiny(8, true)); }
TEST(Transformer, ForwardMatchesReferenceGroupedQuery) { check_forward_matches_reference(tiny(2, false)); }
TEST(Transformer, ForwardMatchesReferenceMultiQuery) { check_forward_matches_reference(tiny(1, true)); }

TEST(Transformer, RejectsBadTokenAndPosition) {
    const fixture::RandomModel m(tiny(8, true));
    const TempPath file;
    m.write(file.get());
    const lumen::Checkpoint ckpt(file.get());
    auto backend = lumen::make_backend("cpu", 1);
    lumen::Transformer model(ckpt, *backend);
    EXPECT_THROW((void)model.forward(-1, 0), lumen::Error);
    EXPECT_THROW((void)model.forward(50, 0), lumen::Error);
    EXPECT_THROW((void)model.forward(1, 24), lumen::Error);  // seq_len is 24
}

// Loads a real checkpoint when LUMEN_MODEL points at one (e.g. stories15M.bin); skipped otherwise.
TEST(Transformer, RealCheckpointProducesFiniteLogits) {
    const char* path = std::getenv("LUMEN_MODEL");
    if (path == nullptr) {
        GTEST_SKIP() << "set LUMEN_MODEL to a llama2.c checkpoint to run this test";
    }
    const lumen::Checkpoint ckpt(path);
    auto backend = lumen::make_backend("cpu");
    lumen::Transformer model(ckpt, *backend);
    int token = 1;  // <s>
    for (int pos = 0; pos < 8; ++pos) {
        const auto logits = model.forward(token, pos);
        for (const float v : logits) {
            ASSERT_TRUE(std::isfinite(v));
        }
        token = static_cast<int>(std::max_element(logits.begin(), logits.end()) - logits.begin());
    }
}

}  // namespace
