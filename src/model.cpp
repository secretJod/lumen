#include "lumen/model.hpp"

#include <array>
#include <cstdint>
#include <cstring>

namespace lumen {

namespace {

constexpr std::size_t kHeaderInts = 7;

// Hands out consecutive float spans from the weight section and checks the file is long enough.
class WeightReader {
public:
    explicit WeightReader(std::span<const float> data) : data_(data) {}

    std::span<const float> take(std::size_t count, const char* name) {
        if (count > data_.size() - offset_) {
            throw Error(std::string("checkpoint is truncated (while reading ") + name + ")");
        }
        auto out = data_.subspan(offset_, count);
        offset_ += count;
        return out;
    }

    void skip(std::size_t count, const char* name) { (void)take(count, name); }

private:
    std::span<const float> data_;
    std::size_t offset_ = 0;
};

}  // namespace

Checkpoint::Checkpoint(const std::filesystem::path& path) : file_(path) {
    const auto bytes = file_.bytes();
    if (bytes.size() < kHeaderInts * sizeof(std::int32_t)) {
        throw Error(path.string() + " is too small to be a checkpoint");
    }
    std::array<std::int32_t, kHeaderInts> header{};
    std::memcpy(header.data(), bytes.data(), sizeof(header));

    config_.dim = header[0];
    config_.hidden_dim = header[1];
    config_.n_layers = header[2];
    config_.n_heads = header[3];
    config_.n_kv_heads = header[4];
    // A negative vocab size marks a separate classifier matrix at the end of the file.
    config_.shared_classifier = header[5] > 0;
    config_.vocab_size = header[5] < 0 ? -header[5] : header[5];
    config_.seq_len = header[6];
    config_.validate();

    // mmap returns page-aligned memory and the header is 28 bytes, so the floats are 4-byte aligned.
    const auto float_bytes = bytes.subspan(sizeof(header));
    const std::span<const float> floats(reinterpret_cast<const float*>(float_bytes.data()),
                                        float_bytes.size() / sizeof(float));

    const auto& c = config_;
    const auto L = static_cast<std::size_t>(c.n_layers);
    const auto dim = static_cast<std::size_t>(c.dim);
    const auto hidden = static_cast<std::size_t>(c.hidden_dim);
    const auto kv_dim = static_cast<std::size_t>(c.kv_dim());
    const auto vocab = static_cast<std::size_t>(c.vocab_size);
    const auto head_dim = static_cast<std::size_t>(c.head_dim());

    WeightReader r(floats);
    weights_.token_embedding = r.take(vocab * dim, "token_embedding");
    weights_.rms_att = r.take(L * dim, "rms_att");
    weights_.wq = r.take(L * dim * dim, "wq");
    weights_.wk = r.take(L * kv_dim * dim, "wk");
    weights_.wv = r.take(L * kv_dim * dim, "wv");
    weights_.wo = r.take(L * dim * dim, "wo");
    weights_.rms_ffn = r.take(L * dim, "rms_ffn");
    weights_.w1 = r.take(L * hidden * dim, "w1");
    weights_.w2 = r.take(L * dim * hidden, "w2");
    weights_.w3 = r.take(L * hidden * dim, "w3");
    weights_.rms_final = r.take(dim, "rms_final");
    // Legacy precomputed RoPE tables (real and imaginary). lumen computes RoPE on the fly.
    r.skip(static_cast<std::size_t>(c.seq_len) * head_dim, "freq_cis");
    weights_.classifier = c.shared_classifier ? weights_.token_embedding : r.take(vocab * dim, "classifier");
}

Transformer::Transformer(const Checkpoint& checkpoint, Backend& backend)
    : config_(checkpoint.config()), backend_(backend) {
    const auto& hw = checkpoint.weights();
    auto& b = backend_;

    w_.token_embedding = b.upload(hw.token_embedding);
    w_.rms_att = b.upload(hw.rms_att);
    w_.wq = b.upload(hw.wq);
    w_.wk = b.upload(hw.wk);
    w_.wv = b.upload(hw.wv);
    w_.wo = b.upload(hw.wo);
    w_.rms_ffn = b.upload(hw.rms_ffn);
    w_.w1 = b.upload(hw.w1);
    w_.w2 = b.upload(hw.w2);
    w_.w3 = b.upload(hw.w3);
    w_.rms_final = b.upload(hw.rms_final);
    if (!config_.shared_classifier) {
        w_.classifier = b.upload(hw.classifier);
    }

    const auto& c = config_;
    const auto dim = static_cast<std::size_t>(c.dim);
    const auto hidden = static_cast<std::size_t>(c.hidden_dim);
    const auto cache = static_cast<std::size_t>(c.n_layers) * static_cast<std::size_t>(c.seq_len) *
                       static_cast<std::size_t>(c.kv_dim());
    s_.x = b.allocate(dim);
    s_.xb = b.allocate(dim);
    s_.xb2 = b.allocate(dim);
    s_.hb = b.allocate(hidden);
    s_.hb2 = b.allocate(hidden);
    s_.q = b.allocate(dim);
    s_.logits = b.allocate(static_cast<std::size_t>(c.vocab_size));
    s_.key_cache = b.allocate(cache);
    s_.value_cache = b.allocate(cache);
    host_logits_.resize(static_cast<std::size_t>(c.vocab_size));
}

std::span<const float> Transformer::forward(int token, int pos) {
    const auto& c = config_;
    if (token < 0 || token >= c.vocab_size) {
        throw Error("token id " + std::to_string(token) + " is out of range");
    }
    if (pos < 0 || pos >= c.seq_len) {
        throw Error("position " + std::to_string(pos) + " is outside the context window");
    }

    auto& b = backend_;
    const auto dim = static_cast<std::size_t>(c.dim);
    const auto hidden = static_cast<std::size_t>(c.hidden_dim);
    const auto kv_dim = static_cast<std::size_t>(c.kv_dim());
    const auto layer_cache = static_cast<std::size_t>(c.seq_len) * kv_dim;

    // Every kernel of the pass, queued as one step; only the logits come back to the host.
    b.run_step([&] {
        b.copy(s_.x.view(), w_.token_embedding.sub(static_cast<std::size_t>(token) * dim, dim));

        for (std::size_t l = 0; l < static_cast<std::size_t>(c.n_layers); ++l) {
            // Attention block: x += wo @ attention(rope(wq @ norm(x)), cache)
            b.rmsnorm(s_.xb.view(), s_.x.view(), w_.rms_att.sub(l * dim, dim), c.norm_eps);

            const View key_layer = s_.key_cache.sub(l * layer_cache, layer_cache);
            const View value_layer = s_.value_cache.sub(l * layer_cache, layer_cache);
            const View k = key_layer.sub(static_cast<std::size_t>(pos) * kv_dim, kv_dim);
            const View v = value_layer.sub(static_cast<std::size_t>(pos) * kv_dim, kv_dim);

            b.matmul(s_.q.view(), s_.xb.view(), w_.wq.sub(l * dim * dim, dim * dim), c.dim, c.dim);
            b.matmul(k, s_.xb.view(), w_.wk.sub(l * kv_dim * dim, kv_dim * dim), c.dim, c.kv_dim());
            b.matmul(v, s_.xb.view(), w_.wv.sub(l * kv_dim * dim, kv_dim * dim), c.dim, c.kv_dim());
            b.rope(s_.q.view(), k, pos, c);
            b.attention(s_.xb.view(), s_.q.view(), key_layer, value_layer, pos, c);
            b.matmul(s_.xb2.view(), s_.xb.view(), w_.wo.sub(l * dim * dim, dim * dim), c.dim, c.dim);
            b.add(s_.x.view(), s_.xb2.view());

            // Feed-forward block: x += w2 @ (silu(w1 @ norm(x)) * (w3 @ norm(x)))
            b.rmsnorm(s_.xb.view(), s_.x.view(), w_.rms_ffn.sub(l * dim, dim), c.norm_eps);
            b.matmul(s_.hb.view(), s_.xb.view(), w_.w1.sub(l * hidden * dim, hidden * dim), c.dim, c.hidden_dim);
            b.matmul(s_.hb2.view(), s_.xb.view(), w_.w3.sub(l * hidden * dim, hidden * dim), c.dim, c.hidden_dim);
            b.swiglu(s_.hb.view(), s_.hb2.view());
            b.matmul(s_.xb.view(), s_.hb.view(), w_.w2.sub(l * dim * hidden, dim * hidden), c.hidden_dim, c.dim);
            b.add(s_.x.view(), s_.xb.view());
        }

        b.rmsnorm(s_.x.view(), s_.x.view(), w_.rms_final.view(), c.norm_eps);
        const View classifier = c.shared_classifier ? w_.token_embedding.view() : w_.classifier.view();
        b.matmul(s_.logits.view(), s_.x.view(), classifier, c.dim, c.vocab_size);
    });
    b.download(s_.logits.view(), host_logits_);
    return host_logits_;
}

}  // namespace lumen
