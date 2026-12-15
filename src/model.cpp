#include "lumen/model.hpp"

#include "lumen/quant.hpp"

#include <algorithm>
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

Transformer::Matrix Transformer::load(std::span<const float> host) {
    Matrix m;
    if (options_.weights == WeightFormat::int8) {
        const QuantizedTensor qt = quantize_q8(host);
        m.q = backend_.upload_bytes(std::as_bytes(std::span(qt.values)));
        m.scales = backend_.upload(qt.scales);
        weight_bytes_ += qt.values.size() + qt.scales.size() * sizeof(float);
    } else {
        m.f = backend_.upload(host);
        weight_bytes_ += host.size() * sizeof(float);
    }
    return m;
}

Transformer::Transformer(const Checkpoint& checkpoint, Backend& backend, const TransformerOptions& options)
    : config_(checkpoint.config()), backend_(backend), options_(options) {
    const auto& c = config_;
    if (options_.prefill_chunk < 1) throw Error("prefill_chunk must be at least 1");
    if (options_.weights == WeightFormat::int8 && (c.dim % kQ8Group != 0 || c.hidden_dim % kQ8Group != 0)) {
        throw Error("int8 weights need dim and hidden_dim to be multiples of " + std::to_string(kQ8Group));
    }
    const auto& hw = checkpoint.weights();
    auto& b = backend_;
    auto upload_f32 = [&](std::span<const float> host) {
        weight_bytes_ += host.size() * sizeof(float);
        return b.upload(host);
    };

    w_.token_embedding = load(hw.token_embedding);
    w_.rms_att = upload_f32(hw.rms_att);
    w_.wq = load(hw.wq);
    w_.wk = load(hw.wk);
    w_.wv = load(hw.wv);
    w_.wo = load(hw.wo);
    w_.rms_ffn = upload_f32(hw.rms_ffn);
    w_.w1 = load(hw.w1);
    w_.w2 = load(hw.w2);
    w_.w3 = load(hw.w3);
    w_.rms_final = upload_f32(hw.rms_final);
    if (!c.shared_classifier) {
        w_.classifier = load(hw.classifier);
    }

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

void Transformer::embed(View out, int token) {
    const auto dim = static_cast<std::size_t>(config_.dim);
    if (options_.weights == WeightFormat::int8) {
        backend_.dequantize_row(out, w_.token_embedding.qview(), token, config_.dim);
    } else {
        backend_.copy(out, w_.token_embedding.f.sub(static_cast<std::size_t>(token) * dim, dim));
    }
}

void Transformer::mm(View out, View x, const Matrix& m, std::size_t layer, int n, int d, int batch) {
    const auto size = static_cast<std::size_t>(n) * static_cast<std::size_t>(d);
    if (options_.weights == WeightFormat::int8) {
        const QView w = m.qview().sub(layer * size, size);
        if (batch == 1) {
            backend_.matmul_q8(out, x, w, n, d);
        } else {
            backend_.matmul_q8_batch(out, x, w, n, d, batch);
        }
    } else {
        const View w = m.f.sub(layer * size, size);
        if (batch == 1) {
            backend_.matmul(out, x, w, n, d);
        } else {
            backend_.matmul_batch(out, x, w, n, d, batch);
        }
    }
}

std::span<const float> Transformer::logits_from(View x) {
    const auto& c = config_;
    const Matrix& cls = c.shared_classifier ? w_.token_embedding : w_.classifier;
    mm(s_.logits.view(), x, cls, 0, c.dim, c.vocab_size);
    backend_.download(s_.logits.view(), host_logits_);
    return host_logits_;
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
    const bool q8 = options_.weights == WeightFormat::int8;
    const auto dim = static_cast<std::size_t>(c.dim);
    const auto hidden = static_cast<std::size_t>(c.hidden_dim);
    const auto kv_dim = static_cast<std::size_t>(c.kv_dim());
    const auto layer_cache = static_cast<std::size_t>(c.seq_len) * kv_dim;

    embed(s_.x.view(), token);
    b.rmsnorm(s_.xb.view(), s_.x.view(), w_.rms_att.sub(0, dim), c.norm_eps);

    const auto layers = static_cast<std::size_t>(c.n_layers);
    for (std::size_t l = 0; l < layers; ++l) {
        // Attention block: x += wo @ attention(rope(wq @ xb), cache), where xb = norm(x) on entry.
        const View key_layer = s_.key_cache.sub(l * layer_cache, layer_cache);
        const View value_layer = s_.value_cache.sub(l * layer_cache, layer_cache);
        const View k = key_layer.sub(static_cast<std::size_t>(pos) * kv_dim, kv_dim);
        const View v = value_layer.sub(static_cast<std::size_t>(pos) * kv_dim, kv_dim);

        if (q8) {
            mm(s_.q.view(), s_.xb.view(), w_.wq, l, c.dim, c.dim);
            mm(k, s_.xb.view(), w_.wk, l, c.dim, c.kv_dim());
            mm(v, s_.xb.view(), w_.wv, l, c.dim, c.kv_dim());
        } else {
            b.qkv(s_.q.view(), k, v, s_.xb.view(), w_.wq.f.sub(l * dim * dim, dim * dim),
                  w_.wk.f.sub(l * kv_dim * dim, kv_dim * dim), w_.wv.f.sub(l * kv_dim * dim, kv_dim * dim), c.dim,
                  c.dim, c.kv_dim());
        }
        b.rope(s_.q.view(), k, pos, c);
        b.attention(s_.xb.view(), s_.q.view(), key_layer, value_layer, pos, c);
        mm(s_.xb2.view(), s_.xb.view(), w_.wo, l, c.dim, c.dim);
        b.add_rmsnorm(s_.x.view(), s_.xb2.view(), s_.xb.view(), w_.rms_ffn.sub(l * dim, dim), c.norm_eps);

        // Feed-forward block: x += w2 @ (silu(w1 @ xb) * (w3 @ xb)), then the norm for what comes next:
        // the next layer's attention, or the final norm (in place) before the classifier.
        if (q8) {
            mm(s_.hb.view(), s_.xb.view(), w_.w1, l, c.dim, c.hidden_dim);
            mm(s_.hb2.view(), s_.xb.view(), w_.w3, l, c.dim, c.hidden_dim);
            b.swiglu(s_.hb.view(), s_.hb2.view());
        } else {
            b.gate_up(s_.hb.view(), s_.hb2.view(), s_.xb.view(), w_.w1.f.sub(l * hidden * dim, hidden * dim),
                      w_.w3.f.sub(l * hidden * dim, hidden * dim), c.dim, c.hidden_dim);
        }
        mm(s_.xb.view(), s_.hb.view(), w_.w2, l, c.hidden_dim, c.dim);
        if (l + 1 < layers) {
            b.add_rmsnorm(s_.x.view(), s_.xb.view(), s_.xb.view(), w_.rms_att.sub((l + 1) * dim, dim), c.norm_eps);
        } else {
            b.add_rmsnorm(s_.x.view(), s_.xb.view(), s_.x.view(), w_.rms_final.view(), c.norm_eps);
        }
    }
    return logits_from(s_.x.view());
}

std::span<const float> Transformer::forward_prompt(std::span<const int> tokens, int pos0) {
    const auto& c = config_;
    if (tokens.empty()) throw Error("forward_prompt needs at least one token");
    if (pos0 < 0 || static_cast<std::size_t>(pos0) + tokens.size() > static_cast<std::size_t>(c.seq_len)) {
        throw Error("prompt of " + std::to_string(tokens.size()) + " tokens at position " + std::to_string(pos0) +
                    " does not fit in the context window");
    }
    for (const int t : tokens) {
        if (t < 0 || t >= c.vocab_size) throw Error("token id " + std::to_string(t) + " is out of range");
    }

    auto& b = backend_;
    const auto dim = static_cast<std::size_t>(c.dim);
    const auto hidden = static_cast<std::size_t>(c.hidden_dim);
    const auto kv_dim = static_cast<std::size_t>(c.kv_dim());
    const auto layer_cache = static_cast<std::size_t>(c.seq_len) * kv_dim;
    const auto layers = static_cast<std::size_t>(c.n_layers);

    const int chunk = std::min(options_.prefill_chunk, static_cast<int>(tokens.size()));
    if (batch_.rows < chunk) {
        const auto r = static_cast<std::size_t>(chunk);
        batch_ = {};
        batch_.x = b.allocate(r * dim);
        batch_.xb = b.allocate(r * dim);
        batch_.xb2 = b.allocate(r * dim);
        batch_.q = b.allocate(r * dim);
        batch_.hb = b.allocate(r * hidden);
        batch_.hb2 = b.allocate(r * hidden);
        batch_.rows = chunk;
    }

    std::size_t done = 0;
    View last;
    while (done < tokens.size()) {
        const int T = static_cast<int>(std::min(tokens.size() - done, static_cast<std::size_t>(chunk)));
        const auto uT = static_cast<std::size_t>(T);
        const int p0 = pos0 + static_cast<int>(done);
        const View x = batch_.x.sub(0, uT * dim);
        const View xb = batch_.xb.sub(0, uT * dim);
        const View xb2 = batch_.xb2.sub(0, uT * dim);
        const View q = batch_.q.sub(0, uT * dim);
        const View hb = batch_.hb.sub(0, uT * hidden);
        const View hb2 = batch_.hb2.sub(0, uT * hidden);

        for (std::size_t t = 0; t < uT; ++t) embed(x.sub(t * dim, dim), tokens[done + t]);
        b.rmsnorm_batch(xb, x, w_.rms_att.sub(0, dim), c.dim, T, c.norm_eps);
        for (std::size_t l = 0; l < layers; ++l) {
            const View key_layer = s_.key_cache.sub(l * layer_cache, layer_cache);
            const View value_layer = s_.value_cache.sub(l * layer_cache, layer_cache);
            // The cache rows of this batch are contiguous, so k and v are written straight into them.
            const View k = key_layer.sub(static_cast<std::size_t>(p0) * kv_dim, uT * kv_dim);
            const View v = value_layer.sub(static_cast<std::size_t>(p0) * kv_dim, uT * kv_dim);
            mm(q, xb, w_.wq, l, c.dim, c.dim, T);
            mm(k, xb, w_.wk, l, c.dim, c.kv_dim(), T);
            mm(v, xb, w_.wv, l, c.dim, c.kv_dim(), T);
            b.rope_batch(q, k, p0, T, c);
            b.attention_batch(xb, q, key_layer, value_layer, p0, T, c);
            mm(xb2, xb, w_.wo, l, c.dim, c.dim, T);
            b.add(x, xb2);
            b.rmsnorm_batch(xb, x, w_.rms_ffn.sub(l * dim, dim), c.dim, T, c.norm_eps);
            mm(hb, xb, w_.w1, l, c.dim, c.hidden_dim, T);
            mm(hb2, xb, w_.w3, l, c.dim, c.hidden_dim, T);
            b.swiglu(hb, hb2);
            mm(xb, hb, w_.w2, l, c.hidden_dim, c.dim, T);
            b.add(x, xb);
            if (l + 1 < layers) {
                b.rmsnorm_batch(xb, x, w_.rms_att.sub((l + 1) * dim, dim), c.dim, T, c.norm_eps);
            }
        }
        last = x.sub((uT - 1) * dim, dim);
        done += uT;
    }
    // Only the last token's logits are needed.
    b.rmsnorm(s_.x.view(), last, w_.rms_final.view(), c.norm_eps);
    return logits_from(s_.x.view());
}

}  // namespace lumen
