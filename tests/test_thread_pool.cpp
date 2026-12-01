#include "lumen/thread_pool.hpp"

#include <gtest/gtest.h>

#include <atomic>
#include <vector>

namespace {

// Runs parallel_for and records how many times each index was visited.
std::vector<int> visit_counts(lumen::ThreadPool& pool, std::size_t count) {
    std::vector<std::atomic<int>> hits(count);
    pool.parallel_for(count, [&](std::size_t begin, std::size_t end) {
        for (std::size_t i = begin; i < end; ++i) {
            hits[i].fetch_add(1, std::memory_order_relaxed);
        }
    });
    std::vector<int> out;
    out.reserve(count);
    for (const auto& h : hits) {
        out.push_back(h.load());
    }
    return out;
}

TEST(ThreadPool, VisitsEveryIndexExactlyOnce) {
    lumen::ThreadPool pool(4);
    for (const std::size_t count : {1u, 3u, 4u, 5u, 1000u, 1001u}) {
        const auto counts = visit_counts(pool, count);
        for (std::size_t i = 0; i < count; ++i) {
            ASSERT_EQ(counts[i], 1) << "count=" << count << " index=" << i;
        }
    }
}

TEST(ThreadPool, ZeroCountDoesNothing) {
    lumen::ThreadPool pool(4);
    bool called = false;
    pool.parallel_for(0, [&](std::size_t, std::size_t) { called = true; });
    EXPECT_FALSE(called);
}

TEST(ThreadPool, SingleThreadRunsInline) {
    lumen::ThreadPool pool(1);
    EXPECT_EQ(pool.size(), 1u);
    const auto counts = visit_counts(pool, 10);
    for (const int c : counts) {
        EXPECT_EQ(c, 1);
    }
}

TEST(ThreadPool, ManyJobsInARow) {
    // Catches lost wake-ups: each job must finish before the next one starts.
    lumen::ThreadPool pool(8);
    std::atomic<long> total{0};
    for (int job = 0; job < 2000; ++job) {
        pool.parallel_for(64, [&](std::size_t begin, std::size_t end) {
            total.fetch_add(static_cast<long>(end - begin), std::memory_order_relaxed);
        });
    }
    EXPECT_EQ(total.load(), 2000L * 64L);
}

TEST(ThreadPool, ZeroMeansHardwareConcurrency) {
    lumen::ThreadPool pool(0);
    EXPECT_GE(pool.size(), 1u);
}

}  // namespace
