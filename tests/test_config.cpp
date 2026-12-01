#include "lumen/config.hpp"

#include <gtest/gtest.h>

namespace {

lumen::Config stories15m() {
    lumen::Config c;
    c.dim = 288;
    c.hidden_dim = 768;
    c.n_layers = 6;
    c.n_heads = 6;
    c.n_kv_heads = 6;
    c.vocab_size = 32000;
    c.seq_len = 256;
    return c;
}

TEST(Config, DerivedSizes) {
    auto c = stories15m();
    EXPECT_EQ(c.head_dim(), 48);
    EXPECT_EQ(c.kv_dim(), 288);
    EXPECT_EQ(c.kv_group(), 1);

    c.n_kv_heads = 2;  // grouped-query attention: 3 query heads share each kv head
    EXPECT_EQ(c.kv_dim(), 96);
    EXPECT_EQ(c.kv_group(), 3);
}

TEST(Config, ValidAcceptsRealModel) {
    EXPECT_NO_THROW(stories15m().validate());
}

TEST(Config, RejectsNonPositiveSizes) {
    auto c = stories15m();
    c.n_layers = 0;
    EXPECT_THROW(c.validate(), lumen::Error);
}

TEST(Config, RejectsDimNotDivisibleByHeads) {
    auto c = stories15m();
    c.n_heads = 5;
    c.n_kv_heads = 5;
    EXPECT_THROW(c.validate(), lumen::Error);
}

TEST(Config, RejectsKvHeadsThatDoNotDivideHeads) {
    auto c = stories15m();
    c.n_kv_heads = 4;
    EXPECT_THROW(c.validate(), lumen::Error);
}

TEST(Config, RejectsOddHeadDim) {
    auto c = stories15m();
    c.dim = 18;
    c.n_heads = 6;  // head_dim 3 cannot be split into RoPE pairs
    c.n_kv_heads = 6;
    EXPECT_THROW(c.validate(), lumen::Error);
}

}  // namespace
