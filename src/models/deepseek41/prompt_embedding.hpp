// Token table reads have independent file offsets and disjoint destination rows.
#pragma once

#include <algorithm>
#include <array>
#include <exception>
#include <string>
#include <system_error>
#include <thread>

namespace basalt::models::deepseek41::prefillp {

// Split a host staging block, keeping small tails on the caller. Report errors in
// token order after all readers release their rows, even when a read throws.
template<class Read>
bool read_embeddings(int rows, Read read, std::string& err) {
    constexpr int limit = 8;
    const int count = std::clamp(rows / 32, 1, limit);
    struct Result {
        std::string reason;
        std::exception_ptr exception;
        bool failed = false;
    };
    std::array<Result, limit> results;
    auto fill = [&](int w) {
        auto& result = results[w];
        try {
            for (int i = rows * w / count; i < rows * (w + 1) / count; ++i) {
                if (!read(i, result.reason)) {
                    result.failed = true;
                    return;
                }
            }
        } catch (...) {
            result.exception = std::current_exception();
        }
    };
    {
        std::array<std::jthread, limit - 1> workers;
        int w = 1;
        try {
            for (; w < count; ++w) workers[w - 1] = std::jthread(fill, w);
        } catch (const std::system_error&) {
            for (; w < count; ++w) fill(w);
        }
        fill(0);
    }
    for (int w = 0; w < count; ++w) {
        if (results[w].exception) std::rethrow_exception(results[w].exception);
        if (results[w].failed) {
            err = results[w].reason;
            return false;
        }
    }
    return true;
}

}  // namespace basalt::models::deepseek41::prefillp
