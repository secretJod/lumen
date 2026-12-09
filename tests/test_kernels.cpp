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

TEST_P(Kernels, QkvMatchesThreeMatmuls) {
    // n = 36 takes the 4-wide path; n = 37 and a view one float in take the scalar path.
    for (const auto& [n, dq, dkv, offset] : {std::tuple{36, 12, 4, 0}, std::tuple{37, 9, 5, 0},
                                             std::tuple{36, 12, 4, 1}}) {
        const auto un = static_cast<std::size_t>(n);
        const auto off = static_cast<std::size_t>(offset);
        const auto x = random_floats(un + off, 35);
        const auto wq = random_floats(un * static_cast<std::size_t>(dq), 36);
        const auto wk = random_floats(un * static_cast<std::size_t>(dkv), 37);
        const auto wv = random_floats(un * static_cast<std::size_t>(dkv), 38);
        auto bx = up(x);
        auto bq = backend->allocate(static_cast<std::size_t>(dq));
        auto bk = backend->allocate(static_cast<std::size_t>(dkv));
        auto bv = backend->allocate(static_cast<std::size_t>(dkv));
        auto bwq = up(wq), bwk = up(wk), bwv = up(wv);
        backend->qkv(bq.view(), bk.view(), bv.view(), bx.sub(off, un), bwq.view(), bwk.view(), bwv.view(), n, dq,
                     dkv);
        const auto xd = to_double(std::vector<float>(x.begin() + offset, x.end()));
        expect_close(down(bq), ref::matmul(xd, to_double(wq), n, dq), 1e-4);
        expect_close(down(bk), ref::matmul(xd, to_double(wk), n, dkv), 1e-4);
        expect_close(down(bv), ref::matmul(xd, to_double(wv), n, dkv), 1e-4);
    }
}

TEST_P(Kernels, GateUpMatchesReference) {
    for (const auto& [n, d] : {std::pair{288, 768}, std::pair{37, 11}}) {
        const auto un = static_cast<std::size_t>(n);
        const auto ud = static_cast<std::size_t>(d);
        const auto x = random_floats(un, 39);
        const auto w1 = random_floats(un * ud, 40);
        const auto w3 = random_floats(un * ud, 41);
        auto bx = up(x), bw1 = up(w1), bw3 = up(w3);
        auto gate = backend->allocate(ud);
        auto scratch = backend->allocate(ud);
        backend->gate_up(gate.view(), scratch.view(), bx.view(), bw1.view(), bw3.view(), n, d);
        const auto a = ref::matmul(to_double(x), to_double(w1), n, d);
        const auto b = ref::matmul(to_double(x), to_double(w3), n, d);
        ref::Vec want(ud);
        for (std::size_t i = 0; i < ud; ++i) {
            want[i] = ref::silu(a[i]) * b[i];
        }
        expect_close(down(gate), want, 1e-4);
    }
}

TEST_P(Kernels, AddRmsnormMatchesReference) {
    // out separate, out aliasing y (between layers) and out aliasing x (final norm).
    const auto x = random_floats(288, 42, 2.0f);
    const auto y = random_floats(288, 43, 2.0f);
    const auto w = random_floats(288, 44);
    ref::Vec sum(288);
    for (std::size_t i = 0; i < sum.size(); ++i) {
        sum[i] = static_cast<double>(x[i]) + y[i];
    }
    const auto want = ref::rmsnorm(sum, to_double(w), 1e-5);
    for (const int alias : {0, 1, 2}) {
        auto bx = up(x), by = up(y), bw = up(w);
        auto bout = backend->allocate(288);
        const lumen::View out = alias == 0 ? bout.view() : (alias == 1 ? by.view() : bx.view());
        backend->add_rmsnorm(bx.view(), by.view(), out, bw.view(), 1e-5f);
        expect_close(alias == 0 ? down(bout) : (alias == 1 ? down(by) : down(bx)), want, 1e-5);
        if (alias != 2) {
            expect_close(down(bx), sum, 1e-6);
        }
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
    // head_dim 48 is not a multiple of the 32 lanes that share a dot product; head_dim 320 is wider
    // than the 128-thread GPU block, so each thread produces more than one output. 300 positions
    // end in a partial chunk.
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

TEST_P(Kernels, AttentionBeyondOldSharedMemoryLimit) {
    // Day 6 kept every score of a head in one block's shared memory (at most 12288 positions);
    // the split kernel has no such limit.
    auto c = small_config(2);
    c.seq_len = 13000;
    const int pos = c.seq_len - 1;
    const auto rows = static_cast<std::size_t>(c.seq_len) * static_cast<std::size_t>(c.kv_dim());
    const auto q = random_floats(static_cast<std::size_t>(c.dim), 32, 2.0f);
    const auto keys = random_floats(rows, 33);
    const auto values = random_floats(rows, 34);
    auto bq = up(q);
    auto bk = up(keys);
    auto bv = up(values);
    auto out = backend->allocate(static_cast<std::size_t>(c.dim));
    backend->attention(out.view(), bq.view(), bk.view(), bv.view(), pos, c);
    expect_close(down(out), ref::attention(to_double(q), to_double(keys), to_double(values), pos, c), 1e-4);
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

INSTANTIATE_TEST_SUITE_P(Backends, Kernels, ::testing::ValuesIn(fixture::backends_under_test()),
                         [](const ::testing::TestParamInfo<std::string>& param_info) { return param_info.param; });

}  // namespace
