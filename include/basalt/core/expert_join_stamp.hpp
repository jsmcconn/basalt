// include/basalt/core/expert_join_stamp.hpp - Optional timestamps for a split CPU batch.
#pragma once
#include <atomic>
#include <chrono>
#include <cstdint>

namespace basalt::core {
struct ExpertJoinStamp {
    static int64_t now() {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
    }

    // Stable storage for a single layer, even if the last worker is preempted after publishing completion.
    std::atomic<int64_t> last{0};   // negative if the calling thread finished the final job
    int64_t drained = 0;
    int batches = 0;
    static inline thread_local ExpertJoinStamp* active = nullptr;
    struct Scope {
        ExpertJoinStamp* saved = active;
        explicit Scope(ExpertJoinStamp* stamp) { active = stamp; }
        ~Scope() { active = saved; }
    };
};
}  // namespace basalt::core
