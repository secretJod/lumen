#include "lumen/backend.hpp"

#include "backends.hpp"

#include <cstring>
#include <string>
#include <vector>

namespace lumen {

View View::sub(std::size_t offset, std::size_t count) const {
    if (offset > size || count > size - offset) {
        throw Error("view range [" + std::to_string(offset) + ", " + std::to_string(offset + count) +
                    ") is outside a view of size " + std::to_string(size));
    }
    return {data + offset, count};
}

QView QView::sub(std::size_t offset, std::size_t count) const {
    constexpr auto g = static_cast<std::size_t>(kQ8Group);
    if (offset % g != 0 || count % g != 0) {
        throw Error("int8 view range must be a multiple of " + std::to_string(kQ8Group));
    }
    // Four int8 values per float slot; offset and count are multiples of 32, so both divide by 4.
    return {values.sub(offset / 4, count / 4), scales.sub(offset / g, count / g)};
}

Buffer& Buffer::operator=(Buffer&& other) noexcept {
    if (this != &other) {
        release();
        owner_ = std::exchange(other.owner_, nullptr);
        data_ = std::exchange(other.data_, nullptr);
        size_ = std::exchange(other.size_, 0);
    }
    return *this;
}

void Buffer::release() noexcept {
    if (owner_ != nullptr && data_ != nullptr) {
        owner_->deallocate(data_);
    }
    owner_ = nullptr;
    data_ = nullptr;
    size_ = 0;
}

void Backend::qkv(View q, View k, View v, View x, View wq, View wk, View wv, int n, int dq, int dkv) {
    matmul(q, x, wq, n, dq);
    matmul(k, x, wk, n, dkv);
    matmul(v, x, wv, n, dkv);
}

void Backend::gate_up(View gate, View up, View x, View w1, View w3, int n, int d) {
    matmul(gate, x, w1, n, d);
    matmul(up, x, w3, n, d);
    swiglu(gate, up);
}

void Backend::add_rmsnorm(View x, View y, View out, View weight, float eps) {
    add(x, y);
    rmsnorm(out, x, weight, eps);
}

void Backend::matmul_batch(View out, View x, View w, int n, int d, int batch) {
    const auto un = static_cast<std::size_t>(n);
    const auto ud = static_cast<std::size_t>(d);
    for (std::size_t t = 0; t < static_cast<std::size_t>(batch); ++t) {
        matmul(out.sub(t * ud, ud), x.sub(t * un, un), w, n, d);
    }
}

void Backend::matmul_q8_batch(View out, View x, QView w, int n, int d, int batch) {
    const auto un = static_cast<std::size_t>(n);
    const auto ud = static_cast<std::size_t>(d);
    for (std::size_t t = 0; t < static_cast<std::size_t>(batch); ++t) {
        matmul_q8(out.sub(t * ud, ud), x.sub(t * un, un), w, n, d);
    }
}

void Backend::rmsnorm_batch(View out, View x, View weight, int n, int batch, float eps) {
    const auto un = static_cast<std::size_t>(n);
    for (std::size_t t = 0; t < static_cast<std::size_t>(batch); ++t) {
        rmsnorm(out.sub(t * un, un), x.sub(t * un, un), weight, eps);
    }
}

void Backend::rope_batch(View q, View k, int pos0, int batch, const Config& cfg) {
    const auto dim = static_cast<std::size_t>(cfg.dim);
    const auto kv = static_cast<std::size_t>(cfg.kv_dim());
    for (int t = 0; t < batch; ++t) {
        const auto ut = static_cast<std::size_t>(t);
        rope(q.sub(ut * dim, dim), k.sub(ut * kv, kv), pos0 + t, cfg);
    }
}

void Backend::attention_batch(View out, View q, View key_cache, View value_cache, int pos0, int batch,
                              const Config& cfg) {
    const auto dim = static_cast<std::size_t>(cfg.dim);
    for (int t = 0; t < batch; ++t) {
        const auto ut = static_cast<std::size_t>(t);
        attention(out.sub(ut * dim, dim), q.sub(ut * dim, dim), key_cache, value_cache, pos0 + t, cfg);
    }
}

Buffer Backend::upload_bytes(std::span<const std::byte> bytes) {
    std::vector<float> packed((bytes.size() + sizeof(float) - 1) / sizeof(float), 0.0f);
    if (!bytes.empty()) {
        std::memcpy(packed.data(), bytes.data(), bytes.size());
    }
    return upload(packed);
}

std::unique_ptr<Backend> make_backend(std::string_view name, unsigned threads) {
    if (name == "cpu") {
        return detail::make_cpu_backend(threads);
    }
    if (name == "cuda") {
#ifdef LUMEN_HAS_CUDA
        return detail::make_cuda_backend();
#else
        throw Error("backend 'cuda' is not available: lumen was built without CUDA (configure with -DLUMEN_CUDA=ON)");
#endif
    }
    throw Error("unknown backend '" + std::string(name) + "' (expected cpu or cuda)");
}

}  // namespace lumen
