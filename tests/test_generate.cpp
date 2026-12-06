// generate(): the prompt/sampling loop on a random model, and greedy determinism on a real one.

#include "lumen/backend.hpp"
#include "lumen/generate.hpp"
#include "model_fixture.hpp"

#include <gtest/gtest.h>

#include <cstdlib>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

namespace fs = std::filesystem;
using lumen::Tokenizer;

constexpr int kVocab = 300;

lumen::Config small_config() {
    lumen::Config c;
    c.dim = 32;
    c.hidden_dim = 64;
    c.n_layers = 2;
    c.n_heads = 4;
    c.n_kv_heads = 2;
    c.vocab_size = kVocab;
    c.seq_len = 32;
    return c;
}

// <unk>, <s>, </s>, 256 byte tokens, then single letters and a few made-up pieces.
Tokenizer small_tokenizer() {
    std::vector<std::string> pieces = {"<unk>", "<s>", "</s>"};
    for (int b = 0; b < 256; ++b) {
        static const char* hex = "0123456789ABCDEF";
        pieces.push_back(std::string("<0x") + hex[b / 16] + hex[b % 16] + ">");
    }
    int i = 0;
    while (static_cast<int>(pieces.size()) < kVocab) {
        pieces.push_back(std::string(1, static_cast<char>('a' + i % 26)) + std::to_string(i / 26));
        ++i;
    }
    pieces[259] = " ";
    pieces[260] = "a";
    pieces[261] = "b";
    std::vector<float> scores(pieces.size(), 0.0f);
    return Tokenizer(std::move(pieces), std::move(scores));
}

class TempPath {
public:
    TempPath() : path_(fs::temp_directory_path() / ("lumen-gen-" + std::to_string(counter_++) + ".bin")) {}
    ~TempPath() { fs::remove(path_); }
    TempPath(const TempPath&) = delete;
    TempPath& operator=(const TempPath&) = delete;
    [[nodiscard]] const fs::path& get() const { return path_; }

private:
    static inline int counter_ = 0;
    fs::path path_;
};

struct Fixture {
    TempPath file;
    std::unique_ptr<lumen::Checkpoint> ckpt;
    std::unique_ptr<lumen::Backend> backend;
    std::unique_ptr<lumen::Transformer> model;

    explicit Fixture(const std::string& backend_name = "cpu") {
        fixture::RandomModel(small_config(), 77).write(file.get());
        ckpt = std::make_unique<lumen::Checkpoint>(file.get());
        backend = lumen::make_backend(backend_name, 1);
        model = std::make_unique<lumen::Transformer>(*ckpt, *backend);
    }
};

TEST(Generate, GreedyMatchesManualArgmaxLoop) {
    const Tokenizer tok = small_tokenizer();
    const std::vector<int> prompt = tok.encode("ab", true, false);
    ASSERT_EQ(prompt.size(), 4u);  // <s> " " "a" "b"

    // Expected: feed the prompt, then argmax until </s>, <s> or the step limit.
    Fixture ref;
    std::vector<int> expected;
    const int steps = 20;
    int token = prompt[0];
    for (int pos = 0; pos < steps; ++pos) {
        const auto logits = ref.model->forward(token, pos);
        if (pos + 1 < static_cast<int>(prompt.size())) {
            token = prompt[static_cast<std::size_t>(pos) + 1];
            continue;
        }
        token = lumen::Sampler::argmax(logits);
        if (token == Tokenizer::kBos || token == Tokenizer::kEos) break;
        expected.push_back(token);
    }

    Fixture f;
    lumen::Sampler sampler({.temperature = 0.0f, .top_p = 0.9f, .seed = 1});
    std::string text;
    int pieces = 0;
    const auto stats = lumen::generate(*f.model, tok, sampler, "ab", steps, [&](std::string_view piece) {
        text += piece;
        ++pieces;
    });

    std::string expected_text;
    int prev = prompt.back();
    for (const int t : expected) {
        expected_text += tok.decode(prev, t);
        prev = t;
    }
    EXPECT_EQ(stats.prompt_tokens, 4);
    EXPECT_EQ(stats.generated_tokens, static_cast<int>(expected.size()));
    EXPECT_EQ(pieces, stats.generated_tokens);
    EXPECT_EQ(text, expected_text);
    EXPECT_LE(stats.generated_tokens, steps - 4 + 1);
    EXPECT_GE(stats.tokens_per_second(), 0.0);
}

TEST(Generate, StepsCountThePromptAndAreCappedBySeqLen) {
    const Tokenizer tok = small_tokenizer();
    Fixture f;
    // A sampler that never stops early would generate steps - prompt + 1 tokens; with random weights
    // it may stop at </s>, so only the upper bounds are exact.
    lumen::Sampler sampler({.temperature = 1.0f, .top_p = 1.0f, .seed = 3});
    const auto a = lumen::generate(*f.model, tok, sampler, "ab", 6, nullptr);
    EXPECT_LE(a.generated_tokens, 3);
    Fixture g;
    const auto b = lumen::generate(*g.model, tok, sampler, "ab", 1000, nullptr);
    EXPECT_LE(b.generated_tokens, 32 - 4 + 1);
}

TEST(Generate, SameSeedSameText) {
    const Tokenizer tok = small_tokenizer();
    auto run = [&](std::uint64_t seed) {
        Fixture f;
        lumen::Sampler sampler({.temperature = 1.0f, .top_p = 0.9f, .seed = seed});
        std::string text;
        (void)lumen::generate(*f.model, tok, sampler, "a", 24, [&](std::string_view p) { text += p; });
        return text;
    };
    EXPECT_EQ(run(11), run(11));
}

TEST(Generate, PromptLongerThanStepsThrows) {
    const Tokenizer tok = small_tokenizer();
    Fixture f;
    lumen::Sampler sampler({.temperature = 0.0f, .top_p = 0.9f, .seed = 1});
    EXPECT_THROW((void)lumen::generate(*f.model, tok, sampler, "abab", 3, nullptr), lumen::Error);
}

#ifdef LUMEN_HAS_CUDA
// Greedy text from the CUDA backend is the same as from the CPU backend.
TEST(Generate, GreedyCudaMatchesCpu) {
    const Tokenizer tok = small_tokenizer();
    auto run = [&](const std::string& backend_name) {
        Fixture f(backend_name);
        lumen::Sampler sampler({.temperature = 0.0f, .top_p = 0.9f, .seed = 1});
        std::string text;
        const auto stats =
            lumen::generate(*f.model, tok, sampler, "ab", 32, [&](std::string_view p) { text += p; });
        return std::pair{text, stats.generated_tokens};
    };
    const auto cpu = run("cpu");
    const auto gpu = run("cuda");
    EXPECT_GT(cpu.second, 0);
    EXPECT_EQ(gpu.second, cpu.second);
    EXPECT_EQ(gpu.first, cpu.first);
}
#endif

// With LUMEN_MODEL and LUMEN_TOKENIZER set (stories15M), greedy generation is deterministic.
TEST(Generate, RealModelGreedyIsDeterministic) {
    const char* model_path = std::getenv("LUMEN_MODEL");
    const char* tok_path = std::getenv("LUMEN_TOKENIZER");
    if (model_path == nullptr || tok_path == nullptr) {
        GTEST_SKIP() << "set LUMEN_MODEL and LUMEN_TOKENIZER to run this test";
    }
    const lumen::Checkpoint ckpt(model_path);
    const Tokenizer tok(tok_path, ckpt.config().vocab_size);
    auto run = [&](const char* backend_name) {
        auto backend = lumen::make_backend(backend_name);
        lumen::Transformer model(ckpt, *backend);
        lumen::Sampler sampler({.temperature = 0.0f, .top_p = 0.9f, .seed = 1});
        std::string text;
        const auto stats =
            lumen::generate(model, tok, sampler, "Once upon a time", 40, [&](std::string_view p) { text += p; });
        EXPECT_GT(stats.generated_tokens, 0);
        return text;
    };
    const std::string first = run("cpu");
    EXPECT_FALSE(first.empty());
    EXPECT_EQ(first, run("cpu"));
#ifdef LUMEN_HAS_CUDA
    EXPECT_EQ(first, run("cuda"));  // and the GPU writes the same story
#endif
}

}  // namespace
