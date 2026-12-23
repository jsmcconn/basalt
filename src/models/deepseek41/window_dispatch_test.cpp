// src/models/deepseek41/window_dispatch_test.cpp - Submission order, including a failed peer plan.
#include "models/deepseek41/window_dispatch.hpp"

#include <cstdio>
#include <string>

int main() {
    using basalt::models::deepseek41::WindowShares;
    int checked = 0;
    for (int rows = 1; rows <= 8; ++rows) {
        for (int bits = 0; bits < 64; ++bits) {
            WindowShares s;
            s.cpu = bits & 1;
            s.peer = bits & 2;
            s.reading = bits & 4;
            s.peer_fetch = bits & 8;
            s.stq_cpu = bits & 16;
            const bool fail = bits & 32;
            std::string order;
            const bool ok = s.dispatch(rows, [&] { order += 'C'; }, [&] { order += 'P'; return !fail; });
            // The peer must be released even for a plan with zero peer rows.
            const bool early = (bits & 31) == 19 && (rows == 2 || rows == 3);
            const char* want = early ? "CP" : s.cpu && !fail ? "PC" : "P";
            if (ok == fail || order != want) {
                std::printf("rows=%d flags=%d got %s, expected %s\n", rows, bits, order.c_str(), want);
                return 1;
            }
            ++checked;
        }
    }
    std::printf("checked %d window dispatch cases\n", checked);
}
