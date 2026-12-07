// Each kernel of every backend in this build against the double-precision reference in reference.hpp.

#include "lumen/backend.hpp"
#include "backends_under_test.hpp"
#include "reference.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <string>
#include <tuple>
#include <vector>

namespace {

using ref::random_floats;
using ref::to_double;

// Uploads host data, runs a kernel, downloads the result. Parameterised by backend name.
class Kernels : public ::testing::TestWithParam<std::string> {
protected:
    std::unique_ptr<lumen::Backend> backend = lumen::make_backend(GetParam(), 4);

    lumen::Buffer up(const std::vector<float>& v) { return backend->upload(v); }

    std::vector<float> down(const lumen::Buffer& b) {
        std::vector<float> out(b.size());
        backend->download(b.view(), out);
        return out;
    }
};

void expect_close(const std::vector<float>& got, const ref::Vec& want, double tol) {
    ASSERT_EQ(got.size(), want.size());
    for (std::size_t i = 0; i < got.size(); ++i) {
        ASSERT_NEAR(got[i], want[i], tol * (1.0 + std::abs(want[i]))) << "at index " << i;
    }
}

lumen::Config small_config(int n_kv_heads) {
    lumen::Config c;
    c.dim = 64;
    c.hidden_dim = 96;
    c.n_layers = 1;
    c.n_heads = 8;
    c.n_kv_heads = n_kv_heads;
    c.vocab_size = 32;
    c.seq_len = 16;
    return c;
}

TEST(Backend, UnknownNameThrows) {
    EXPECT_THROW((void)lumen::make_backend("tpu"), lumen::Error);
}

#ifndef LUMEN_HAS_CUDA
TEST(Backend, CudaWithoutCudaBuildThrows) {
    EXPECT_THROW((void)lumen::make_backend("cuda"), lumen::Error);
}
#endif

TEST_P(Kernels, Name) { EXPECT_EQ(backend->name(), GetParam()); }

TEST_P(Kernels, AllocateIsZeroedAndUploadRoundTrips) {
    auto zeros = backend->allocate(1000);
    for (const float v : down(zeros)) {
        ASSERT_EQ(v, 0.0f);
    }
    const auto x = random_floats(1000, 20);
    EXPECT_EQ(down(up(x)), x);
}

TEST_P(Kernels, MatmulMatchesReference) {
    // Sizes that are not multiples of 4 exercise the dot-product tail loop.
    for (const auto& [n, d] : {std::pair{16, 8}, std::pair{37, 13}, std::pair{288, 768}}) {
        const auto x = random_floats(static_cast<std::size_t>(n), 1);
        const auto w = random_floats(static_cast<std::size_t>(n * d), 2);
        auto bx = up(x);
        auto bw = up(w);
        auto out = backend->allocate(static_cast<std::size_t>(d));
        backend->matmul(out.view(), bx.view(), bw.view(), n, d);
        expect_close(down(out), ref::matmul(to_double(x), to_double(w), n, d), 1e-4);
    }
}

TEST_P(Kernels, MatmulVectorAndScalarPaths) {
    // The CUDA matmul loads 4 floats at a time when n % 4 == 0 and x and w are 16-byte aligned,
    // and falls back to scalar loads otherwise. Views that start one float in are misaligned.
    for (const auto& [n, d, offset] : {std::tuple{36, 33, 0}, std::tuple{36, 33, 1}, std::tuple{4, 1, 0},
                                       std::tuple{3, 5, 0}, std::tuple{2052, 7, 1}}) {
        const auto x = random_floats(static_cast<std::size_t>(n + offset), 24);
        const auto w = random_floats(static_cast<std::size_t>(n * d + offset), 25);
        auto bx = up(x);
        auto bw = up(w);
        auto out = backend->allocate(static_cast<std::size_t>(d));
        const auto off = static_cast<std::size_t>(offset);
        backend->matmul(out.view(), bx.sub(off, static_cast<std::size_t>(n)),
                        bw.sub(off, static_cast<std::size_t>(n * d)), n, d);
        const std::vector<float> xs(x.begin() + offset, x.end());
        const std::vector<float> ws(w.begin() + offset, w.end());
        expect_close(down(out), ref::matmul(to_double(xs), to_double(ws), n, d), 1e-4);
    }
}

TEST_P(Kernels, MatmulRejectsTooSmallWeight) {
    auto x = backend->allocate(8);
    auto w = backend->allocate(8 * 4 - 1);
    auto out = backend->allocate(4);
    EXPECT_THROW(backend->matmul(out.view(), x.view(), w.view(), 8, 4), lumen::Error);
}

TEST_P(Kernels, RmsnormMatchesReference) {
    const auto x = random_floats(288, 3, 4.0f);
    const auto w = random_floats(288, 4);
    auto bx = up(x);
    auto bw = up(w);
    auto out = backend->allocate(288);
    backend->rmsnorm(out.view(), bx.view(), bw.view(), 1e-5f);
    expect_close(down(out), ref::rmsnorm(to_double(x), to_double(w), 1e-5), 1e-5);
}

TEST_P(Kernels, RmsnormInPlace) {
    // The forward pass normalises the residual stream in place for the final norm.
    const auto x = random_floats(64, 5);
    const std::vector<float> ones(64, 1.0f);
    auto bx = up(x);
    auto bw = up(ones);
    backend->rmsnorm(bx.view(), bx.view(), bw.view(), 1e-5f);
    expect_close(down(bx), ref::rmsnorm(to_double(x), to_double(ones), 1e-5), 1e-5);
}

TEST_P(Kernels, RopeMatchesReference) {
    for (const int n_kv_heads : {8, 2}) {
        const auto c = small_config(n_kv_heads);
        const auto q = random_floats(static_cast<std::size_t>(c.dim), 6);
        const auto k = random_floats(static_cast<std::size_t>(c.kv_dim()), 7);
        auto bq = up(q);
        auto bk = up(k);
        const int pos = 11;
        backend->rope(bq.view(), bk.view(), pos, c);

        auto want_q = to_double(q);
        auto want_k = to_double(k);
        ref::rope_inplace(want_q, pos, c.head_dim(), c.rope_theta);
        ref::rope_inplace(want_k, pos, c.head_dim(), c.rope_theta);
        expect_close(down(bq), want_q, 1e-4);
        expect_close(down(bk), want_k, 1e-4);
    }
}

TEST_P(Kernels, RopeAtPositionZeroIsIdentity) {
    const auto c = small_config(8);
    const auto q = random_floats(static_cast<std::size_t>(c.dim), 8);
    auto bq = up(q);
    auto bk = up(q);
    backend->rope(bq.view(), bk.view(), 0, c);
    expect_close(down(bq), to_double(q), 1e-7);
}

TEST_P(Kernels, AttentionMatchesReference) {
    // 8 query heads with 8, 2 and 1 kv heads: plain multi-head, grouped-query and multi-query.
    for (const int n_kv_heads : {8, 2, 1}) {
        const auto c = small_config(n_kv_heads);
        const int pos = 9;
        const auto rows = static_cast<std::size_t>(c.seq_len) * static_cast<std::size_t>(c.kv_dim());
        const auto q = random_floats(static_cast<std::size_t>(c.dim), 10);
        const auto keys = random_floats(rows, 11);
        const auto values = random_floats(rows, 12);
        auto bq = up(q);
        auto bk = up(keys);
        auto bv = up(values);
        auto out = backend->allocate(static_cast<std::size_t>(c.dim));
        backend->attention(out.view(), bq.view(), bk.view(), bv.view(), pos, c);
        expect_close(down(out), ref::attention(to_double(q), to_double(keys), to_double(values), pos, c), 1e-4);
    }
}

TEST_P(Kernels, AttentionOverLongContext) {
    // More positions than threads per block on the GPU, so each thread handles several.
    auto c = small_config(2);
    c.seq_len = 600;
    const int pos = 599;
    const auto rows = static_cast<std::size_t>(c.seq_len) * static_cast<std::size_t>(c.kv_dim());
    const auto q = random_floats(static_cast<std::size_t>(c.dim), 21, 2.0f);
    const auto keys = random_floats(rows, 22);
    const auto values = random_floats(rows, 23);
    auto bq = up(q);
    auto bk = up(keys);
    auto bv = up(values);
    auto out = backend->allocate(static_cast<std::size_t>(c.dim));
    backend->attention(out.view(), bq.view(), bk.view(), bv.view(), pos, c);
    expect_close(down(out), ref::attention(to_double(q), to_double(keys), to_double(values), pos, c), 1e-4);
}

TEST_P(Kernels, AttentionWithUnevenAndWideHeads) {
    // head_dim 48 does not divide the GPU block (256 threads, 5 slices of 48, 16 idle threads);
    // head_dim 320 is wider than the block, so each thread produces more than one output.
    for (const auto& [dim, n_heads, n_kv_heads] : {std::tuple{96, 2, 1}, std::tuple{640, 2, 2}}) {
        auto c = small_config(n_kv_heads);
        c.dim = dim;
        c.n_heads = n_heads;
        c.seq_len = 300;
        const int pos = 299;
        const auto rows = static_cast<std::size_t>(c.seq_len) * static_cast<std::size_t>(c.kv_dim());
        const auto q = random_floats(static_cast<std::size_t>(c.dim), 26, 0.5f);
        const auto keys = random_floats(rows, 27);
        const auto values = random_floats(rows, 28);
        auto bq = up(q);
        auto bk = up(keys);
        auto bv = up(values);
        auto out = backend->allocate(static_cast<std::size_t>(c.dim));
        backend->attention(out.view(), bq.view(), bk.view(), bv.view(), pos, c);
        expect_close(down(out), ref::attention(to_double(q), to_double(keys), to_double(values), pos, c), 1e-4);
    }
}

TEST_P(Kernels, AttentionAtFirstPositionReturnsFirstValue) {
    // With one cached position the softmax weight is 1, so each head outputs its value row.
    const auto c = small_config(2);
    const auto rows = static_cast<std::size_t>(c.seq_len) * static_cast<std::size_t>(c.kv_dim());
    auto bq = up(random_floats(static_cast<std::size_t>(c.dim), 13));
    auto bk = up(random_floats(rows, 14));
    const auto values = random_floats(rows, 15);
    auto bv = up(values);
    auto out = backend->allocate(static_cast<std::size_t>(c.dim));
    backend->attention(out.view(), bq.view(), bk.view(), bv.view(), 0, c);

    const auto got = down(out);
    for (int h = 0; h < c.n_heads; ++h) {
        const int kv_head = h / c.kv_group();
        for (int i = 0; i < c.head_dim(); ++i) {
            EXPECT_FLOAT_EQ(got[static_cast<std::size_t>(h * c.head_dim() + i)],
                            values[static_cast<std::size_t>(kv_head * c.head_dim() + i)]);
        }
    }
}

TEST_P(Kernels, AttentionRejectsPositionBeyondCache) {
    const auto c = small_config(8);
    auto q = backend->allocate(static_cast<std::size_t>(c.dim));
    auto cache = backend->allocate(static_cast<std::size_t>(c.kv_dim()) * 4);  // room for 4 positions
    auto out = backend->allocate(static_cast<std::size_t>(c.dim));
    EXPECT_THROW(backend->attention(out.view(), q.view(), cache.view(), cache.view(), 4, c), lumen::Error);
}

TEST_P(Kernels, SwigluMatchesReference) {
    const auto gate = random_floats(96, 16, 3.0f);
    const auto upv = random_floats(96, 17);
    auto bg = up(gate);
    auto bu = up(upv);
    backend->swiglu(bg.view(), bu.view());
    ref::Vec want(96);
    for (std::size_t i = 0; i < want.size(); ++i) {
        want[i] = ref::silu(gate[i]) * upv[i];
    }
    expect_close(down(bg), want, 1e-5);
}

TEST_P(Kernels, AddAndCopy) {
    const auto x = random_floats(50, 18);
    const auto y = random_floats(50, 19);
    auto bx = up(x);
    auto by = up(y);
    backend->add(bx.view(), by.view());
    ref::Vec want(50);
    for (std::size_t i = 0; i < want.size(); ++i) {
        want[i] = static_cast<double>(x[i]) + y[i];
    }
    expect_close(down(bx), want, 1e-6);

    auto dst = backend->allocate(50);
    backend->copy(dst.view(), by.view());
    expect_close(down(dst), to_double(y), 0.0);
}

TEST_P(Kernels, RunStepReplaysWithNewArguments) {
    // On CUDA run_step records a graph and later calls update it in place; results must follow
    // the arguments of each call, not the first recording. The call with 32 rows queues one more
    // kernel, so the recording changes shape and is rebuilt.
    const auto x = random_floats(64, 29);
    const auto w = random_floats(64 * 64, 30);
    auto bx = up(x);
    auto bw = up(w);
    auto out = backend->allocate(64);
    auto zeros = backend->allocate(64);
    for (const int rows : {16, 32, 64, 16}) {
        backend->run_step([&] {
            backend->matmul(out.view(), bx.view(), bw.view(), 64, rows);
            if (rows == 32) backend->add(out.view(), zeros.view());
        });
        const auto got = down(out);
        const auto want = ref::matmul(to_double(x), to_double(w), 64, rows);
        expect_close(std::vector<float>(got.begin(), got.begin() + rows), want, 1e-4);
    }
}

TEST_P(Kernels, RunStepPropagatesErrorsAndRecovers) {
    auto x = backend->allocate(8);
    auto w = backend->allocate(8 * 4 - 1);
    auto out = backend->allocate(4);
    EXPECT_THROW(backend->run_step([&] { backend->matmul(out.view(), x.view(), w.view(), 8, 4); }), lumen::Error);
    const auto y = random_floats(4, 31);
    auto by = up(y);
    backend->run_step([&] { backend->add(out.view(), by.view()); });
    expect_close(down(out), to_double(y), 0.0);
}

INSTANTIATE_TEST_SUITE_P(Backends, Kernels, ::testing::ValuesIn(fixture::backends_under_test()),
                         [](const ::testing::TestParamInfo<std::string>& param_info) { return param_info.param; });

}  // namespace
