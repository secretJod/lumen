// BPE tokenizer: file loading, merges, byte fallback, decode, and malformed files.

#include "lumen/config.hpp"
#include "lumen/tokenizer.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

namespace fs = std::filesystem;
using lumen::Tokenizer;

// A small vocabulary laid out like llama2.c's: <unk>, <s>, </s>, 256 byte tokens, then pieces.
struct Vocab {
    std::vector<std::string> pieces;
    std::vector<float> scores;
};

Vocab small_vocab() {
    Vocab v;
    v.pieces = {"<unk>", "<s>", "</s>"};
    for (int b = 0; b < 256; ++b) {
        static const char* hex = "0123456789ABCDEF";
        v.pieces.push_back(std::string("<0x") + hex[b / 16] + hex[b % 16] + ">");
    }
    v.scores.assign(v.pieces.size(), 0.0F);
    // Single characters, then merges. Higher score merges first.
    const std::vector<std::pair<std::string, float>> extra = {
        {" ", -10.0F}, {"h", -10.0F}, {"e", -10.0F}, {"l", -10.0F}, {"o", -10.0F}, {"w", -10.0F},
        {"r", -10.0F}, {"d", -10.0F}, {"ll", -1.0F}, {"he", -2.0F}, {"hell", -0.5F},
        {"hello", -0.1F}, {" hello", -0.05F}, {"or", -3.0F}, {"ld", -3.5F}, {" w", -4.0F}, {" wor", -2.5F},
        {" world", -2.0F}, {"\xC3\xA9", -10.0F}};  // é
    for (const auto& [piece, score] : extra) {
        v.pieces.push_back(piece);
        v.scores.push_back(score);
    }
    return v;
}

int id_of(const Vocab& v, const std::string& piece) {
    for (std::size_t i = 0; i < v.pieces.size(); ++i) {
        if (v.pieces[i] == piece) return static_cast<int>(i);
    }
    return -1;
}

class TempPath {
public:
    TempPath() : path_(fs::temp_directory_path() / ("lumen-tok-" + std::to_string(counter_++) + ".bin")) {}
    ~TempPath() { fs::remove(path_); }
    TempPath(const TempPath&) = delete;
    TempPath& operator=(const TempPath&) = delete;
    [[nodiscard]] const fs::path& get() const { return path_; }

private:
    static inline int counter_ = 0;
    fs::path path_;
};

template <typename T>
void put(std::string& out, T value) {
    out.append(reinterpret_cast<const char*>(&value), sizeof(T));
}

std::string serialize(const Vocab& v) {
    std::string out;
    put<std::int32_t>(out, 8);
    for (std::size_t i = 0; i < v.pieces.size(); ++i) {
        put<float>(out, v.scores[i]);
        put<std::int32_t>(out, static_cast<std::int32_t>(v.pieces[i].size()));
        out += v.pieces[i];
    }
    return out;
}

void write(const fs::path& path, const std::string& bytes) {
    std::ofstream f(path, std::ios::binary);
    f.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
}

std::string decode_all(const Tokenizer& t, const std::vector<int>& ids) {
    std::string text;
    int prev = -1;
    for (const int id : ids) {
        if (id != Tokenizer::kBos && id != Tokenizer::kEos) text += t.decode(prev, id);
        prev = id;
    }
    return text;
}

TEST(Tokenizer, LoadsFileFormat) {
    const Vocab v = small_vocab();
    TempPath p;
    write(p.get(), serialize(v));
    const Tokenizer t(p.get(), static_cast<int>(v.pieces.size()));
    EXPECT_EQ(t.vocab_size(), static_cast<int>(v.pieces.size()));
    EXPECT_EQ(t.piece(id_of(v, " hello")), " hello");
}

TEST(Tokenizer, MergesByBestScore) {
    const Vocab v = small_vocab();
    const Tokenizer t(v.pieces, v.scores);
    // " hello world": dummy prefix space, then merges down to two pieces.
    EXPECT_EQ(t.encode("hello world", false, false),
              (std::vector<int>{id_of(v, " hello"), id_of(v, " world")}));
    // No merge available: single characters.
    EXPECT_EQ(t.encode("dr", false, false),
              (std::vector<int>{id_of(v, " "), id_of(v, "d"), id_of(v, "r")}));
}

TEST(Tokenizer, BosEosFlags) {
    const Vocab v = small_vocab();
    const Tokenizer t(v.pieces, v.scores);
    const int hello = id_of(v, " hello");
    EXPECT_EQ(t.encode("hello", true, false), (std::vector<int>{1, hello}));
    EXPECT_EQ(t.encode("hello", false, true), (std::vector<int>{hello, 2}));
    EXPECT_EQ(t.encode("hello", true, true), (std::vector<int>{1, hello, 2}));
    EXPECT_EQ(t.encode("", true, true), (std::vector<int>{1, 2}));
    EXPECT_TRUE(t.encode("", false, false).empty());
}

TEST(Tokenizer, ByteFallbackForUnknownCharacters) {
    const Vocab v = small_vocab();
    const Tokenizer t(v.pieces, v.scores);
    // "ß" (C3 9F) is not in the vocab: two byte tokens. "é" is: one token.
    EXPECT_EQ(t.encode("\xC3\x9F\xC3\xA9", false, false),
              (std::vector<int>{id_of(v, " "), 0xC3 + 3, 0x9F + 3, id_of(v, "\xC3\xA9")}));
    // Invalid UTF-8 (lone continuation byte) still round-trips through byte tokens.
    EXPECT_EQ(t.encode("\x80", false, false), (std::vector<int>{id_of(v, " "), 0x80 + 3}));
}

TEST(Tokenizer, RoundTrip) {
    const Vocab v = small_vocab();
    const Tokenizer t(v.pieces, v.scores);
    for (const std::string_view text : {"hello world", "world hello", "h\xC3\xA9llo \xE2\x82\xAC!", "\x01\xFF"}) {
        const auto ids = t.encode(text, true, false);
        EXPECT_EQ(decode_all(t, ids), text);
    }
}

TEST(Tokenizer, DecodeStripsSpaceOnlyAfterBos) {
    const Vocab v = small_vocab();
    const Tokenizer t(v.pieces, v.scores);
    const int hello = id_of(v, " hello");
    EXPECT_EQ(t.decode(1, hello), "hello");
    EXPECT_EQ(t.decode(hello, hello), " hello");
    EXPECT_EQ(t.decode(1, 'A' + 3), "A");
    EXPECT_EQ(t.decode(1, 0x0A + 3), "\n");
    EXPECT_THROW((void)t.decode(1, -1), lumen::Error);
    EXPECT_THROW((void)t.decode(1, t.vocab_size()), lumen::Error);
}

TEST(Tokenizer, IsMovable) {
    const Vocab v = small_vocab();
    Tokenizer a(v.pieces, v.scores);
    const Tokenizer b(std::move(a));
    EXPECT_EQ(b.encode("hello", false, false), (std::vector<int>{id_of(v, " hello")}));
}

TEST(Tokenizer, RejectsMalformedFiles) {
    const Vocab v = small_vocab();
    const int n = static_cast<int>(v.pieces.size());
    const std::string good = serialize(v);
    TempPath p;

    write(p.get(), good.substr(0, good.size() - 1));  // last piece cut short
    EXPECT_THROW(Tokenizer(p.get(), n), lumen::Error);
    write(p.get(), good.substr(0, 2));  // header cut short
    EXPECT_THROW(Tokenizer(p.get(), n), lumen::Error);

    write(p.get(), good);
    EXPECT_THROW(Tokenizer(p.get(), n + 1), lumen::Error);  // more tokens than the file holds
    EXPECT_THROW(Tokenizer(p.get(), 0), lumen::Error);

    std::string bad_len = good;
    const std::int32_t negative = -5;
    bad_len.replace(4 + 4, 4, reinterpret_cast<const char*>(&negative), 4);  // first token's length
    write(p.get(), bad_len);
    EXPECT_THROW(Tokenizer(p.get(), n), lumen::Error);

    std::string bad_max = good;
    const std::int32_t zero = 0;
    bad_max.replace(0, 4, reinterpret_cast<const char*>(&zero), 4);
    write(p.get(), bad_max);
    EXPECT_THROW(Tokenizer(p.get(), n), lumen::Error);

    EXPECT_THROW(Tokenizer(p.get().string() + ".missing", n), lumen::Error);
    EXPECT_THROW(Tokenizer({"a"}, {}), lumen::Error);
}

TEST(Tokenizer, NoByteFallbackTokensIsAnError) {
    const Tokenizer t({"<unk>", "<s>", "</s>", " "}, {0.0F, 0.0F, 0.0F, 0.0F});
    EXPECT_THROW((void)t.encode("x", false, false), lumen::Error);
}

// Optional: LUMEN_TOKENIZER=/path/tokenizer.bin (llama2.c's 32000-token vocabulary).
TEST(Tokenizer, RealVocabularyMatchesLlama2c) {
    const char* path = std::getenv("LUMEN_TOKENIZER");
    if (path == nullptr) GTEST_SKIP() << "set LUMEN_TOKENIZER to run";
    const Tokenizer t(path, 32000);
    const auto ids = t.encode("Once upon a time", true, false);
    EXPECT_EQ(ids, (std::vector<int>{1, 9038, 2501, 263, 931}));
    EXPECT_EQ(decode_all(t, ids), "Once upon a time");
}

}  // namespace
