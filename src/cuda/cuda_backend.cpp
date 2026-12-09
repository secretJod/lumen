// CUDA backend: the Backend interface on top of the kernels in cuda_kernels.cu. This file holds the
// size checks (the same ones as the CPU backend) and leaves every CUDA call to cuda_kernels.cu.

#include "../backends.hpp"
#include "cuda_kernels.hpp"

#include <string>

namespace lumen::detail {

namespace {

void require_size(View v, std::size_t n, const char* what) {
    if (v.size < n) {
        throw Error(std::string("cuda backend: ") + what + " is too small");
    }
}

class CudaBackend final : public Backend {
public:
    CudaBackend() = default;

    [[nodiscard]] std::string_view name() const noexcept override { return "cuda"; }

    [[nodiscard]] Buffer allocate(std::size_t count) override { return {this, device_.alloc_zeroed(count), count}; }

    [[nodiscard]] Buffer upload(std::span<const float> host) override {
        Buffer buffer = allocate(host.size());
        device_.to_device(buffer.view().data, host.data(), host.size());
        return buffer;
    }

    void download(View src, std::span<float> host) override {
        require_size(src, host.size(), "download source");
        device_.to_host(host.data(), src.data, host.size());
    }

    void copy(View dst, View src) override {
        require_size(dst, src.size, "copy destination");
        device_.device_copy(dst.data, src.data, src.size);
    }

    void rmsnorm(View out, View x, View weight, float eps) override {
        require_size(out, x.size, "rmsnorm output");
        require_size(weight, x.size, "rmsnorm weight");
        device_.rmsnorm(out.data, x.data, weight.data, static_cast<int>(x.size), eps);
    }

    void matmul(View out, View x, View w, int n, int d) override {
        require_size(out, static_cast<std::size_t>(d), "matmul output");
        require_size(x, static_cast<std::size_t>(n), "matmul input");
        require_size(w, static_cast<std::size_t>(n) * static_cast<std::size_t>(d), "matmul weight");
        device_.matmul(out.data, x.data, w.data, n, d);
    }

    void qkv(View q, View k, View v, View x, View wq, View wk, View wv, int n, int dq, int dkv) override {
        const auto un = static_cast<std::size_t>(n);
        require_size(x, un, "qkv input");
        require_size(q, static_cast<std::size_t>(dq), "q output");
        require_size(k, static_cast<std::size_t>(dkv), "k output");
        require_size(v, static_cast<std::size_t>(dkv), "v output");
        require_size(wq, un * static_cast<std::size_t>(dq), "wq");
        require_size(wk, un * static_cast<std::size_t>(dkv), "wk");
        require_size(wv, un * static_cast<std::size_t>(dkv), "wv");
        device_.qkv(q.data, k.data, v.data, x.data, wq.data, wk.data, wv.data, n, dq, dkv);
    }

    void gate_up(View gate, View up, View x, View w1, View w3, int n, int d) override {
        const auto un = static_cast<std::size_t>(n);
        const auto ud = static_cast<std::size_t>(d);
        require_size(x, un, "gate_up input");
        require_size(gate, ud, "gate_up output");
        require_size(up, ud, "gate_up scratch");  // unused here; checked so both backends agree
        require_size(w1, un * ud, "w1");
        require_size(w3, un * ud, "w3");
        device_.gate_up(gate.data, x.data, w1.data, w3.data, n, d);
    }

    void add_rmsnorm(View x, View y, View out, View weight, float eps) override {
        require_size(y, x.size, "add operand");
        require_size(out, x.size, "rmsnorm output");
        require_size(weight, x.size, "rmsnorm weight");
        device_.add_rmsnorm(x.data, y.data, out.data, weight.data, static_cast<int>(x.size), eps);
    }

    void rope(View q, View k, int pos, const Config& cfg) override {
        require_size(q, static_cast<std::size_t>(cfg.dim), "rope q");
        require_size(k, static_cast<std::size_t>(cfg.kv_dim()), "rope k");
        device_.rope(q.data, k.data, pos, cfg.dim, cfg.kv_dim(), cfg.head_dim(), cfg.rope_theta);
    }

    void attention(View out, View q, View key_cache, View value_cache, int pos, const Config& cfg) override {
        if (pos < 0 || pos >= cfg.seq_len) {
            throw Error("cuda backend: attention position is outside the context window");
        }
        const auto positions = static_cast<std::size_t>(pos) + 1;
        const auto kv_dim = static_cast<std::size_t>(cfg.kv_dim());
        require_size(out, static_cast<std::size_t>(cfg.dim), "attention output");
        require_size(q, static_cast<std::size_t>(cfg.dim), "attention query");
        require_size(key_cache, positions * kv_dim, "key cache");
        require_size(value_cache, positions * kv_dim, "value cache");
        const cuda::AttentionShape shape{cfg.n_heads, cfg.head_dim(), cfg.kv_dim(), cfg.kv_group()};
        device_.attention(out.data, q.data, key_cache.data, value_cache.data, pos, shape);
    }

    void swiglu(View gate, View up) override {
        require_size(up, gate.size, "swiglu up");
        device_.swiglu(gate.data, up.data, gate.size);
    }

    void add(View x, View y) override {
        require_size(y, x.size, "add operand");
        device_.add(x.data, y.data, x.size);
    }

    void synchronize() override { device_.synchronize(); }

protected:
    void deallocate(float* data) noexcept override { device_.release(data); }

private:
    cuda::Device device_;
};

}  // namespace

std::unique_ptr<Backend> make_cuda_backend() { return std::make_unique<CudaBackend>(); }

}  // namespace lumen::detail
