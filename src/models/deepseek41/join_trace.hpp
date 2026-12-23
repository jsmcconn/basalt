// src/models/deepseek41/join_trace.hpp - Bounded host timeline for correlation with GPU activities.
#pragma once

#include "basalt/core/diag.hpp"
#include "basalt/core/expert_join_stamp.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/log.hpp"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <memory>

namespace basalt::models::deepseek41 {

struct JoinSample : core::ExpertJoinStamp {
    int layer = 0, width = 0, waited = 0, reading = 0;
    int64_t ids = 0, lookup = 0, fetched = 0, peer_sent = 0, cpu_sent = 0, peer_tail = 0;
    int64_t queued = 0, enter = 0, joined = 0, promoted = 0, peer_done = 0, released = 0;
    // Distinct experts, routed rows and logical weight bytes in each share.
    struct Work { int experts = 0, rows = 0; uint64_t bytes = 0; };
    Work main, peer, host, main_bus, peer_bus;
    int64_t cpu_begin = 0;
    struct Route { int id, group, rows; uint64_t bytes; };
    Route routes[64]{};
    int used = 0;

    void finish(const core::ExpertTier::Lookup& lk, const ExpertLayer& el, const int* start) {
        released = now();
        for (int i = 0; i < lk.k; ++i) {
            if (lk.dropped[i]) continue;
            Work& w = lk.dev[i] ? (lk.fetched[i] ? main_bus : main) :
                      lk.peer[i] ? (lk.fetched[i] ? peer_bus : peer) : host;
            ++w.experts;
            w.rows += start ? start[i+1] - start[i] : 1;
            const auto bytes = el.blob_size(lk.experts[i]);
            w.bytes += bytes;
            const int group = &w == &main ? 0 : &w == &peer ? 1 : &w == &host ? 2 : &w == &main_bus ? 3 : 4;
            if (used < 64) routes[used++] = {lk.experts[i], group, start ? start[i+1] - start[i] : 1, bytes};
        }
    }

    void write(std::FILE* f) const {
        std::fprintf(f, "%d,%d,%d,%d,%d", layer, width, waited, reading, batches);
        for (auto x : {ids, lookup, fetched, peer_sent, cpu_sent, peer_tail, queued, enter,
                       last.load(std::memory_order_relaxed), drained, joined, promoted, peer_done, released})
            std::fprintf(f, ",%lld", (long long) x);
        for (const Work& w : {main, peer, host, main_bus, peer_bus})
            std::fprintf(f, ",%d,%d,%llu", w.experts, w.rows, (unsigned long long) w.bytes);
        std::fprintf(f, ",%lld,", (long long) cpu_begin);
        for (int i = 0; i < used; ++i) {
            const auto& r = routes[i];
            std::fprintf(f, "%s%d:%d:%d:%llu", i ? " " : "", r.id, r.group, r.rows, (unsigned long long) r.bytes);
        }
        std::fputc('\n', f);
    }
};

class JoinTrace {
    static constexpr unsigned capacity = 131072;
    std::unique_ptr<JoinSample[]> data;
    std::atomic<unsigned> count{0};
    std::FILE* file = nullptr;

    JoinTrace() {
        const auto& path = core::diagnostics().draft_log;
        if (path.empty()) return;
        file = platform::open_file_utf8(path + ".joins.csv", "wx");
        if (!file) {
            log::warn("deepseek41", "cannot create expert join trace");
            return;
        }
        data = std::make_unique<JoinSample[]>(capacity);
    }
    ~JoinTrace() {
        if (!file) return;
        std::fputs("layer,width,waited,reading,batches,ids,lookup,fetched,peer_sent,cpu_sent,peer_tail,queued,enter,"
                   "last,drained,joined,promoted,peer_done,released,main,main_rows,main_bytes,peer,peer_rows,peer_bytes,"
                   "host,host_rows,host_bytes,main_bus,main_bus_rows,main_bus_bytes,peer_bus,peer_bus_rows,peer_bus_bytes,cpu_begin,routes\n", file);
        const unsigned n = count.load();
        for (unsigned i = 0; i < std::min(n, capacity); ++i) data[i].write(file);
        if (n > capacity) log::warn("deepseek41", "expert join trace truncated by %u layers", n - capacity);
        std::fclose(file);
    }
public:
    static JoinSample* begin(int layer, int width) {
        static JoinTrace trace;
        if (!trace.data) return nullptr;
        const unsigned i = trace.count.fetch_add(1, std::memory_order_relaxed);
        if (i >= capacity) return nullptr;
        auto* r = &trace.data[i];
        r->layer = layer;
        r->width = width;
        r->ids = JoinSample::now();
        return r;
    }
};
}  // namespace basalt::models::deepseek41
