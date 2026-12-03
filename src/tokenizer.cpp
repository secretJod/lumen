#include "lumen/tokenizer.hpp"

#include "lumen/config.hpp"
#include "lumen/mapped_file.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <string>
#include <utility>

namespace lumen {

namespace {

// Sequential reader over a byte span that throws on short reads.
class ByteReader {
public:
    explicit ByteReader(std::span<const std::byte> data) : data_(data) {}

    template <typename T>
    T read() {
        T value{};
        std::memcpy(&value, need(sizeof(T)), sizeof(T));
        return value;
    }

    std::string read_string(std::size_t length) {
        const auto* p = reinterpret_cast<const char*>(need(length));
        return {p, length};
    }

private:
    const std::byte* need(std::size_t n) {
        if (n > data_.size() - offset_) {
            throw Error("tokenizer file is truncated");
        }
        const std::byte* p = data_.data() + offset_;
        offset_ += n;
        return p;
    }

    std::span<const std::byte> data_;
    std::size_t offset_ = 0;
};

// Length of the UTF-8 character starting at text[i]: the lead byte plus up to three following
// continuation bytes (10xxxxxx). Like llama2.c, malformed input never groups unrelated bytes.
std::size_t utf8_length(std::string_view text, std::size_t i) noexcept {
    std::size_t len = 1;
    while (len < 4 && i + len < text.size() &&
           (static_cast<unsigned char>(text[i + len]) & 0xC0U) == 0x80U) {
        ++len;
    }
    return len;
}

// Parses "<0xAB>" into 0xAB; returns -1 if `piece` is not a byte token.
int parse_byte_token(std::string_view piece) noexcept {
    if (piece.size() != 6 || piece.substr(0, 3) != "<0x" || piece[5] != '>') {
        return -1;
    }
    auto hex = [](char ch) -> int {
        if (ch >= '0' && ch <= '9') return ch - '0';
        if (ch >= 'A' && ch <= 'F') return ch - 'A' + 10;
        if (ch >= 'a' && ch <= 'f') return ch - 'a' + 10;
        return -1;
    };
    const int hi = hex(piece[3]);
    const int lo = hex(piece[4]);
    return (hi < 0 || lo < 0) ? -1 : hi * 16 + lo;
}

}  // namespace

Tokenizer::Tokenizer(const std::filesystem::path& path, int vocab_size) {
    if (vocab_size <= 0) {
        throw Error("tokenizer vocab size must be positive");
    }
    const MappedFile file(path);
    ByteReader reader(file.bytes());
    if (reader.read<std::int32_t>() <= 0) {  // max token length; only validated
        throw Error("tokenizer file has an invalid max token length");
    }

    pieces_.reserve(static_cast<std::size_t>(vocab_size));
    scores_.reserve(static_cast<std::size_t>(vocab_size));
    for (int i = 0; i < vocab_size; ++i) {
        scores_.push_back(reader.read<float>());
        const auto length = reader.read<std::int32_t>();
        if (length < 0) {
            throw Error("tokenizer file has a negative token length");
        }
        pieces_.push_back(reader.read_string(static_cast<std::size_t>(length)));
    }
    build_index();
}

Tokenizer::Tokenizer(std::vector<std::string> pieces, std::vector<float> scores)
    : pieces_(std::move(pieces)), scores_(std::move(scores)) {
    if (pieces_.size() != scores_.size()) {
        throw Error("tokenizer needs one score per piece");
    }
    build_index();
}

void Tokenizer::build_index() {
    index_.clear();
    index_.reserve(pieces_.size());
    for (std::size_t i = 0; i < pieces_.size(); ++i) {
        // Keep the first id if a piece appears twice, like a sorted-vocabulary lookup would.
        index_.try_emplace(pieces_[i], static_cast<int>(i));
    }
}

int Tokenizer::byte_token(unsigned char byte) const {
    const int id = static_cast<int>(byte) + kByteOffset;
    if (id >= vocab_size()) {
        throw Error("tokenizer vocabulary has no byte fallback tokens");
    }
    return id;
}

int Tokenizer::lookup(std::string_view piece) const {
    const auto it = index_.find(piece);
    return it == index_.end() ? -1 : it->second;
}

std::vector<int> Tokenizer::encode(std::string_view text, bool bos, bool eos) const {
    std::vector<int> tokens;
    if (bos) {
        tokens.push_back(kBos);
    }
    const std::size_t first = tokens.size();

    // SentencePiece adds a leading space ("dummy prefix") to non-empty input.
    if (!text.empty()) {
        if (const int space = lookup(" "); space >= 0) {
            tokens.push_back(space);
        }
    }

    // Start from one token per UTF-8 character, falling back to raw byte tokens.
    for (std::size_t i = 0; i < text.size();) {
        const std::size_t len = utf8_length(text, i);
        const std::string_view ch = text.substr(i, len);
        if (const int id = lookup(ch); id >= 0) {
            tokens.push_back(id);
        } else {
            for (const char byte : ch) {
                tokens.push_back(byte_token(static_cast<unsigned char>(byte)));
            }
        }
        i += len;
    }

    // Repeatedly merge the adjacent pair whose merged piece has the highest score.
    std::string merged;
    while (true) {
        float best_score = -std::numeric_limits<float>::infinity();
        int best_id = -1;
        std::size_t best_at = 0;
        for (std::size_t i = first; i + 1 < tokens.size(); ++i) {
            merged.assign(pieces_[static_cast<std::size_t>(tokens[i])]);
            merged.append(pieces_[static_cast<std::size_t>(tokens[i + 1])]);
            const int id = lookup(merged);
            if (id >= 0 && scores_[static_cast<std::size_t>(id)] > best_score) {
                best_score = scores_[static_cast<std::size_t>(id)];
                best_id = id;
                best_at = i;
            }
        }
        if (best_id < 0) {
            break;
        }
        tokens[best_at] = best_id;
        tokens.erase(tokens.begin() + static_cast<std::ptrdiff_t>(best_at) + 1);
    }

    if (eos) {
        tokens.push_back(kEos);
    }
    return tokens;
}

std::string Tokenizer::decode(int prev, int token) const {
    if (token < 0 || token >= vocab_size()) {
        throw Error("token id " + std::to_string(token) + " is out of range");
    }
    std::string_view piece = pieces_[static_cast<std::size_t>(token)];
    // The dummy-prefix space after <s> is not part of the text.
    if (prev == kBos && !piece.empty() && piece.front() == ' ') {
        piece.remove_prefix(1);
    }
    if (const int byte = parse_byte_token(piece); byte >= 0) {
        return std::string(1, static_cast<char>(byte));
    }
    return std::string(piece);
}

}  // namespace lumen
