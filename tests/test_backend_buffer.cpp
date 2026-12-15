// Tests for View and Buffer, using a small fake backend that counts allocations.

#include "lumen/backend.hpp"

#include <gtest/gtest.h>

#include <utility>

namespace {

class CountingBackend final : public lumen::Backend {
public:
    int live = 0;

    std::string_view name() const noexcept override { return "counting"; }
    lumen::Buffer allocate(std::size_t count) override {
        ++live;
        return {this, new float[count](), count};
    }
    lumen::Buffer upload(std::span<const float> host) override {
        auto b = allocate(host.size());
        std::copy(host.begin(), host.end(), b.view().data);
        return b;
    }
    void download(lumen::View, std::span<float>) override {}
    void copy(lumen::View, lumen::View) override {}
    void rmsnorm(lumen::View, lumen::View, lumen::View, float) override {}
    void matmul(lumen::View, lumen::View, lumen::View, int, int) override {}
    void rope(lumen::View, lumen::View, int, const lumen::Config&) override {}
    void attention(lumen::View, lumen::View, lumen::View, lumen::View, int, const lumen::Config&) override {}
    void swiglu(lumen::View, lumen::View) override {}
    void add(lumen::View, lumen::View) override {}
    void matmul_q8(lumen::View, lumen::View, lumen::QView, int, int) override {}
    void dequantize_row(lumen::View, lumen::QView, int, int) override {}

protected:
    void deallocate(float* data) noexcept override {
        --live;
        delete[] data;
    }
};

TEST(View, SubSelectsRange) {
    float data[10] = {};
    const lumen::View v{data, 10};
    const auto s = v.sub(3, 4);
    EXPECT_EQ(s.data, data + 3);
    EXPECT_EQ(s.size, 4u);
    EXPECT_EQ(v.sub(10, 0).size, 0u);  // empty view at the end is allowed
}

TEST(View, SubOutOfRangeThrows) {
    float data[10] = {};
    const lumen::View v{data, 10};
    EXPECT_THROW((void)v.sub(8, 3), lumen::Error);
    EXPECT_THROW((void)v.sub(11, 0), lumen::Error);
    // offset + count would wrap around size_t
    EXPECT_THROW((void)v.sub(2, static_cast<std::size_t>(-1)), lumen::Error);
}

TEST(Buffer, ReleasesMemoryOnDestruction) {
    CountingBackend backend;
    {
        auto b = backend.allocate(16);
        EXPECT_EQ(backend.live, 1);
        EXPECT_EQ(b.size(), 16u);
        EXPECT_EQ(b.view().data[15], 0.0f);  // allocate() zero-fills
    }
    EXPECT_EQ(backend.live, 0);
}

TEST(Buffer, MoveTransfersOwnership) {
    CountingBackend backend;
    auto a = backend.allocate(4);
    lumen::Buffer b(std::move(a));
    EXPECT_EQ(a.size(), 0u);  // NOLINT(bugprone-use-after-move)
    EXPECT_EQ(b.size(), 4u);
    EXPECT_EQ(backend.live, 1);

    auto c = backend.allocate(8);
    c = std::move(b);  // c's old memory is released, b's is taken over
    EXPECT_EQ(backend.live, 1);
    EXPECT_EQ(c.size(), 4u);
}

TEST(Buffer, UploadCopiesHostData) {
    CountingBackend backend;
    const float host[] = {1.0f, 2.0f, 3.0f};
    const auto b = backend.upload(host);
    EXPECT_EQ(b.view().data[0], 1.0f);
    EXPECT_EQ(b.view().data[2], 3.0f);
}

}  // namespace
