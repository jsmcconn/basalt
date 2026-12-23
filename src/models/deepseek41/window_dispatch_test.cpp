// src/models/deepseek41/window_dispatch_test.cpp - Submission order, including a failed peer plan.
#include "models/deepseek41/window_dispatch.hpp"

#include <cstdio>
#include <string>

int main() {
    using basalt::models::deepseek41::WindowShares;
    using basalt::models::deepseek41::prefer_cpu_pair;
    struct Lookup {
        int k = 5;
        bool dev[5] = {true}, peer[5] = {false, false, true}, dropped[5] = {}, reading[5] = {};
        bool host[5] = {false, true, false, true, true};
        int experts[5] = {4, 2, 1, 3, 0};
    };
    for (int rows = 1; rows <= 8; ++rows) {
        Lookup pair;
        const int one_each[] = {0, 1, 2, 3, 4, 5};
        const auto all_stq = [](int) { return true; };
        if (prefer_cpu_pair(rows, pair, one_each, all_stq)) return 1;
        pair.k = 4;
        if (prefer_cpu_pair(rows, pair, one_each, all_stq) != (rows == 2 || rows == 3)) return 1;
        for (int bits = 0; bits < 128; ++bits) {
            Lookup lk;
            lk.dropped[4] = bits & 1;
            lk.dev[1] = bits & 2;
            lk.reading[3] = bits & 4;
            lk.host[3] = !(bits & 8);
            const int extra = (bits & 16) ? 1 : 0;
            const int start[] = {0, 1, 2 + extra, 3 + extra, 4 + extra, 4 + extra + !lk.dropped[4]};
            const auto supports = [bits](int e) { return (e == 2 && !(bits & 32)) || (e == 3 && !(bits & 64)); };
            const bool expect = (rows == 2 || rows == 3) && bits == 1;
            if (prefer_cpu_pair(rows, lk, start, supports) != expect) {
                std::printf("CPU pair selection failed for rows=%d flags=%d\n", rows, bits);
                return 1;
            }
        }
    }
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
