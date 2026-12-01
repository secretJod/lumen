#pragma once

#include <condition_variable>
#include <cstddef>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace lumen {

// Fixed set of worker threads that run one parallel_for at a time.
// The calling thread also takes a share of the work.
class ThreadPool {
public:
    explicit ThreadPool(unsigned threads);  // 0 means std::thread::hardware_concurrency()
    ~ThreadPool();

    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    // Calls fn(begin, end) on disjoint chunks that cover [0, count), then waits for all of them.
    void parallel_for(std::size_t count, const std::function<void(std::size_t, std::size_t)>& fn);

    [[nodiscard]] unsigned size() const noexcept { return static_cast<unsigned>(workers_.size()) + 1; }

private:
    void worker_loop(std::stop_token stop, unsigned index);

    std::vector<std::jthread> workers_;
    std::mutex mutex_;
    std::condition_variable_any work_ready_;
    std::condition_variable work_done_;

    // State of the current job, guarded by mutex_.
    const std::function<void(std::size_t, std::size_t)>* job_ = nullptr;
    std::size_t job_count_ = 0;
    std::size_t generation_ = 0;
    unsigned pending_ = 0;
};

}  // namespace lumen
