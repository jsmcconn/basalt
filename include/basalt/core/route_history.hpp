// include/basalt/core/route_history.hpp - near-term demand estimates for a pooled expert cache.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <utility>
#include <vector>

namespace basalt::core::policy {

// Owned by one tier. Only the cache planner records and consumes these sets.
// No predicted expert is fetched or evaluated on the strength of a vote.
class RouteHistory {
    static constexpr int kLimit = 4096, kNeighbors = 8;
    std::vector<std::vector<int>> rows_;
    std::vector<std::vector<uint16_t>> index_;
    std::vector<int> pending_;
    std::vector<uint8_t> seen_, next_, later_;

public:
    void init(size_t keys) {
        rows_.clear();
        pending_.clear();
        index_.assign(keys, {});
        seen_.assign(keys, 0);
        next_.assign(keys, 0);
        later_.assign(keys, 0);
    }

    void observe(int key) {
        if (!seen_[key]) pending_.push_back(key);
        seen_[key] = 1;
    }

    // Match the just-completed set against earlier sets with two known successors.
    // Its norm is common to all cosine scores. Break ties by earlier row.
    void advance() {
        if (rows_.size() == kLimit) {
            rows_.clear();
            for (auto& list : index_) list.clear();
        }
        std::fill(next_.begin(), next_.end(), 0);
        std::fill(later_.begin(), later_.end(), 0);
        if (pending_.empty()) return;
        const int t = (int) rows_.size();
        int overlap[kLimit] = {};
        for (int key : pending_) {
            for (int row : index_[key]) ++overlap[row];
            index_[key].push_back((uint16_t) t);
            seen_[key] = 0;
        }
        rows_.emplace_back(std::move(pending_));
        pending_.clear();
        if (t < kNeighbors + 2) return;
        std::pair<float, int> ranks[kLimit];
        for (int j = 0; j < t - 1; ++j)
            ranks[j] = {-float(overlap[j]) / std::sqrt(float(rows_[j].size())), j};
        std::partial_sort(ranks, ranks + kNeighbors, ranks + t - 1);
        for (int i = 0; i < kNeighbors; ++i) {
            int j = ranks[i].second;
            for (int key : rows_[j + 1]) ++next_[key];
            for (int key : rows_[j + 2]) ++later_[key];
        }
    }

    float protection(int key) const { return .05f * next_[key]; }
    float admission(int key) const { return .05f * later_[key]; }
};

}  // namespace basalt::core::policy
