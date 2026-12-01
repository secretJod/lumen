#include "lumen/thread_pool.hpp"

#include <algorithm>

namespace lumen {

namespace {

// Chunk `index` of `parts` equal-as-possible chunks of [0, count).
std::pair<std::size_t, std::size_t> chunk(std::size_t count, unsigned parts, unsigned index) {
    return {count * index / parts, count * (index + 1) / parts};
}

}  // namespace

ThreadPool::ThreadPool(unsigned threads) {
    if (threads == 0) {
        threads = std::max(1u, std::thread::hardware_concurrency());
    }
    workers_.reserve(threads - 1);
    for (unsigned i = 1; i < threads; ++i) {
        workers_.emplace_back([this, i](std::stop_token stop) { worker_loop(stop, i); });
    }
}

ThreadPool::~ThreadPool() {
    // Stop and join the workers before the mutex and condition variables they use are destroyed.
    for (auto& worker : workers_) {
        worker.request_stop();
    }
    workers_.clear();
}

void ThreadPool::parallel_for(std::size_t count,
                              const std::function<void(std::size_t, std::size_t)>& fn) {
    if (count == 0) {
        return;
    }
    if (workers_.empty() || count == 1) {
        fn(0, count);
        return;
    }
    {
        std::scoped_lock lock(mutex_);
        job_ = &fn;
        job_count_ = count;
        pending_ = static_cast<unsigned>(workers_.size());
        ++generation_;
    }
    work_ready_.notify_all();

    const auto [begin, end] = chunk(count, size(), 0);
    if (begin < end) {
        fn(begin, end);
    }

    std::unique_lock lock(mutex_);
    work_done_.wait(lock, [this] { return pending_ == 0; });
    job_ = nullptr;
}

void ThreadPool::worker_loop(std::stop_token stop, unsigned index) {
    std::size_t seen = 0;
    while (true) {
        const std::function<void(std::size_t, std::size_t)>* job = nullptr;
        std::size_t count = 0;
        {
            std::unique_lock lock(mutex_);
            if (!work_ready_.wait(lock, stop, [&] { return generation_ != seen; })) {
                return;  // stop requested
            }
            seen = generation_;
            job = job_;
            count = job_count_;
        }

        const auto [begin, end] = chunk(count, size(), index);
        if (begin < end) {
            (*job)(begin, end);
        }

        {
            std::scoped_lock lock(mutex_);
            --pending_;
        }
        work_done_.notify_one();
    }
}

}  // namespace lumen
