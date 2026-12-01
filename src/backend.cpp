#include "lumen/backend.hpp"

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

}  // namespace lumen
