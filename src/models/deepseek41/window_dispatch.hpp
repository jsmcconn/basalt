// src/models/deepseek41/window_dispatch.hpp - Order the CPU and peer submissions after fetching a routed window.
#pragma once

namespace basalt::models::deepseek41 {

// Only single-row misses can use the streaming STQ pool schedule. Resident rows stay on their card.
template<class Lookup, class Supports>
bool prefer_cpu_pair(int rows, const Lookup& lk, const int* start, Supports supports) {
    if (rows != 2 && rows != 3) return false;
    int misses = 0;
    for (int i = 0; i < lk.k; ++i) {
        if (lk.dev[i] || lk.peer[i] || lk.dropped[i]) continue;
        if (++misses > 2 || lk.reading[i] || !lk.host[i] || start[i + 1] - start[i] != 1 ||
            !supports(lk.experts[i])) return false;
    }
    return misses == 2;
}

struct WindowShares {
    bool cpu = false, peer = false, reading = false, peer_fetch = false, stq_cpu = true;

    // Short STQ windows often wait for the CPU. Overlap it with submission of the resident peer plan.
    // A peer fetch keeps the original order, as its second plan already waits behind a copy.
    template<class StartCpu, class SubmitPeer>
    bool dispatch(int rows, StartCpu start_cpu, SubmitPeer submit_peer) const {
        const bool early = (rows == 2 || rows == 3) && cpu && stq_cpu && peer && !peer_fetch && !reading;
        if (early) start_cpu();
        if (!submit_peer()) return false;
        if (cpu && !early) start_cpu();
        return true;
    }
};

}  // namespace basalt::models::deepseek41
