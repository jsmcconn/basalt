// src/models/deepseek41/window_dispatch.hpp - Order the CPU and peer submissions after fetching a routed window.
#pragma once

namespace basalt::models::deepseek41 {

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
