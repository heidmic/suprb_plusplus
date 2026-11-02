// SupRB C++ — minimal parallel-for (internal).
#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <exception>
#include <mutex>
#include <thread>
#include <vector>

namespace suprb::detail {

inline unsigned resolve_n_jobs(int n_jobs) {
    if (n_jobs > 0) return static_cast<unsigned>(n_jobs);
    const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
    // joblib semantics: -1 = all CPUs, -2 = all but one, ...
    const long n = static_cast<long>(hw) + 1 + n_jobs;
    return static_cast<unsigned>(std::max(1L, n));
}

/// Calls f(i) for i in [0, n) on up to n_jobs threads (dynamic scheduling).
/// The first exception thrown by any task is rethrown on the calling thread.
template <class F>
void parallel_for(size_t n, int n_jobs, F&& f) {
    const unsigned threads = std::min<size_t>(resolve_n_jobs(n_jobs), n);
    if (threads <= 1) {
        for (size_t i = 0; i < n; ++i) f(i);
        return;
    }
    std::atomic<size_t> next{0};
    std::exception_ptr error;
    std::mutex error_mutex;
    auto worker = [&] {
        while (true) {
            const size_t i = next.fetch_add(1);
            if (i >= n) return;
            try {
                f(i);
            } catch (...) {
                std::lock_guard<std::mutex> lock(error_mutex);
                if (!error) error = std::current_exception();
                next.store(n);
                return;
            }
        }
    };
    std::vector<std::thread> pool;
    pool.reserve(threads);
    for (unsigned t = 0; t < threads; ++t) pool.emplace_back(worker);
    for (auto& t : pool) t.join();
    if (error) std::rethrow_exception(error);
}

}  // namespace suprb::detail
