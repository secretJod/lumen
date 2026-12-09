#include "lumen/backend.hpp"

#include "backends.hpp"

#include <string>

namespace lumen {

View View::sub(std::size_t offset, std::size_t count) const {
    if (offset > size || count > size - offset) {
        throw Error("view range [" + std::to_string(offset) + ", " + std::to_string(offset + count) +
                    ") is outside a view of size " + std::to_string(size));
    }
    return {data + offset, count};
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
