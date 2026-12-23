// tests/core/expert_tier_rotation.hpp - check every host and device place after repeated same-width peer exchanges.
#pragma once

#include "basalt/core/expert_tier.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/kernels/iq_kernels.hpp"

#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

void check_rotation(basalt::core::ExpertTierSpec sp, float* h_rows, const std::vector<uint8_t>& data, int64_t f1_mib, bool mixed) {
    using namespace basalt;
    constexpr int kQ8_0 = 8, kQ6K = 14, kQ4K = 12;
    const int layers = sp.n_layers, experts = sp.n_expert;
    const auto L_xl = kernels::native_expert_layout(kQ8_0, kQ8_0, sp.n_embd, sp.n_ff);
    const auto L_md = kernels::native_expert_layout(kQ6K, kQ6K, sp.n_embd, sp.n_ff);
    const auto L_sm = kernels::native_expert_layout(kQ4K, kQ4K, sp.n_embd, sp.n_ff);
    std::string err;
    sp.name = mixed ? "test-v8-peer-mixed" : "test-v8-peer-rotation";
    sp.diag_tier_vram = 8;
    sp.layer_weights.clear();
    sp.lend_segment = 0;
    sp.admit_margin = 12;
    sp.peer_rotation = {64, 3, 18};
    sp.peer_reserve_mib = (int) (f1_mib - (mixed ? 25 : 15));
    sp.gpus.mode = program::GpuMode::Peer;
    sp.gpus.cards.resize(2);
    sp.gpus.cards[0].device = 0;
    sp.gpus.cards[1].device = 1;
    uint64_t offset = 0;
    for (auto& layer : sp.layers) {
        layer.gu_type = layer.d_type = mixed ? kQ8_0 : kQ4K;
        layer.offset = offset;
        layer.blob_bytes = mixed ? L_xl.bytes : L_sm.bytes;
        for (int e = 0; e < experts; ++e) {
            const int ty = !mixed ? kQ4K : e % 8 == 0 ? kQ8_0 : e % 8 == 1 ? kQ6K : kQ4K;
            const size_t bytes = ty == kQ8_0 ? L_xl.bytes : ty == kQ6K ? L_md.bytes : L_sm.bytes;
            layer.expert_gu_type[e] = layer.expert_up_type[e] = layer.expert_d_type[e] = ty;
            layer.expert_offset[e] = offset - layer.offset;
            layer.expert_bytes[e] = bytes;
            offset += bytes;
        }
    }
    CHECK(offset <= data.size());
    core::ExpertTier tp(sp);
    core::LoadPlan pl;
    core::ExpertTier::Reserve rp;
    core::Loader ld;
    bool okp = tp.open(rp, h_rows, pl, err) && ld.run(pl, err) && tp.attach(err);
    CHECK(okp);
    if (!okp) return;
    const int homes = tp.peer_homes();
    CHECK(homes > 0 && homes < experts - 8);
    if (homes < 1 || homes >= experts - 8) return;
    std::vector<uint8_t> buf(L_xl.bytes);
    for (int pass = 0; pass < 8; ++pass) {
        std::vector<int32_t> incoming(layers);
        for (int l = 0; l < layers; ++l) {
            int e = 0;
            const int ty = !mixed ? kQ4K : pass == 0 ? kQ8_0 : pass == 1 ? kQ6K : kQ4K;
            while (e < experts && (sp.layers[l].expert_gu_type[e] != ty || !tp.locate(l, e).pinned)) ++e;
            CHECK(e < experts);
            if (e == experts) return;
            incoming[l] = e;
        }
        for (int rep = 0; rep < 3; ++rep) {
            tp.begin_token(1);
            for (int l = 0; l < layers; ++l) {
                core::ExpertTier::Lookup lk;
                CHECK(tp.lookup(l, incoming.data() + l, 1, lk, err));
                CHECK(!lk.dev[0] && !lk.peer[0] && lk.host[0]);
                tp.promote(l, lk);
                tp.mark_gap(nullptr);
                tp.pump_decode(l, 3);
            }
        }
        // Exercise a drain and a forced layer revisit with partially issued moves.
        if (pass % 2 == 0) tp.pump(-1, core::ExpertTier::kAllPieces);
        else for (int l = layers - 1; l >= 0; --l) tp.pump(l, 0);
        tp.settle();
        for (int l = 0; l < layers; ++l) {
            CHECK(tp.locate(l, incoming[l]).peer != nullptr);
            int found = 0;
            for (int e = 0; e < experts; ++e) {
                const auto src = tp.locate(l, e);
                const auto& ly = sp.layers[l];
                const auto* want = data.data() + ly.offset + ly.expert_offset[e];
                const size_t bytes = ly.expert_bytes[e];
                if (src.pinned) {
                    CHECK(std::memcmp(src.pinned, want, bytes) == 0);
                    continue;
                }
                found += src.peer != nullptr;
                if (src.peer) cudaSetDevice(1);
                CHECK(cudaMemcpy(buf.data(), src.peer ? src.peer : src.dev, bytes,
                                 cudaMemcpyDeviceToHost) == cudaSuccess);
                cudaSetDevice(0);
                CHECK(std::memcmp(buf.data(), want, bytes) == 0);
            }
            CHECK(found == homes);
        }
    }
    std::printf("expert_tier_test: %s peer rotation bytes checked\n", mixed ? "mixed" : "uniform");
}

}  // namespace
