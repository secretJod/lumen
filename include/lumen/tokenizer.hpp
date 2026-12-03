#pragma once

#include <filesystem>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace lumen {

// SentencePiece-style BPE tokenizer in the llama2.c tokenizer.bin format.
// Token 1 is <s> (BOS), token 2 is </s> (EOS), tokens 3..258 are the raw bytes <0x00>..<0xFF>.
class Tokenizer {
public:
    static constexpr int kBos = 1;
    static constexpr int kEos = 2;
    static constexpr int kByteOffset = 3;

    // Throws Error if the file is missing or malformed.
    Tokenizer(const std::filesystem::path& path, int vocab_size);
    // For tests and custom vocabularies.
    Tokenizer(std::vector<std::string> pieces, std::vector<float> scores);

    // index_ holds views into pieces_, so a copy would point into the original. Moving is safe:
    // the strings stay where they are when the vector's storage changes hands.
    Tokenizer(const Tokenizer&) = delete;
    Tokenizer& operator=(const Tokenizer&) = delete;
    Tokenizer(Tokenizer&&) noexcept = default;
    Tokenizer& operator=(Tokenizer&&) noexcept = default;

    [[nodiscard]] std::vector<int> encode(std::string_view text, bool bos, bool eos) const;

    // Text for `token` when it follows `prev`. Byte tokens decode to their raw byte.
    // Throws Error if `token` is out of range.
    [[nodiscard]] std::string decode(int prev, int token) const;

    [[nodiscard]] int vocab_size() const noexcept { return static_cast<int>(pieces_.size()); }
    [[nodiscard]] const std::string& piece(int token) const { return pieces_.at(token); }

private:
    [[nodiscard]] int byte_token(unsigned char byte) const;
    [[nodiscard]] int lookup(std::string_view piece) const;
    void build_index();

    std::vector<std::string> pieces_;
    std::vector<float> scores_;
    std::unordered_map<std::string_view, int> index_;  // views into pieces_
};

}  // namespace lumen
