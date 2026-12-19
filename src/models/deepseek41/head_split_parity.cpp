// src/models/deepseek41/head_split_parity.cpp - the output head split by vocabulary over CUDA devices 0 (main) and 1 (peer)
// against the whole product on device 0, byte for byte, at the model's dimensions: windows of 1 to 8 columns with both bus
// crossings, nothing written past the window, two streams that share the staging, and the widths it leaves to the whole
// product. Prints the latency of both. Skipped (77) without two like cards.
#include "models/deepseek41/head_split.hpp"
#include "models/deepseek41/kernels/test_util.hpp"

#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/core/card_link.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <random>
#include <vector>

using basalt::models::deepseek41::HeadSplit;
using dstest::check;
using dstest::Dev;
namespace k = basalt::kernels;

namespace {

constexpr int kIn = 5120, kOut = 129280, kType = 30, kCols = HeadSplit::kMaxCols;

// Two random finite BF16 values per word, exponents -8 through -1.
std::vector<uint8_t> random_rows() {
    std::vector<uint8_t> w(k::native_mmvq_weight_bytes(kType, kIn, kOut));
    std::mt19937 g(5);
    for (size_t i = 0; i < w.size(); i += 4) {
        uint32_t r = 0x3b803b80u + ((uint32_t) g() & 0x83ff83ffu);
        std::memcpy(w.data() + i, &r, 4);
    }
    return w;
}

size_t mismatches(const std::vector<float>& a, const std::vector<float>& b, size_t n) {
    size_t bad = 0;
    for (size_t i = 0; i < n; ++i) bad += std::memcmp(&a[i], &b[i], sizeof(float)) != 0;
    return bad;
}

// median microseconds from the first enqueue to the stream's end
double latency_us(const std::function<void()>& fn, cudaStream_t st) {
    std::vector<double> us;
    for (int i = 0; i < 220; ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        fn();
        check(cudaStreamSynchronize(st), "sync");
        if (i >= 20) us.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
    }
    std::nth_element(us.begin(), us.begin() + (ptrdiff_t) us.size() / 2, us.end());
    return us[us.size() / 2];
}

}  // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices < 2 || !HeadSplit::like_cards(0, 1)) {
        std::printf("ds41_head_split_parity: skipped, needs two like cards\n");
        return 77;
    }
    int tried = 0;
    if (basalt::core::enable_peer_access(2, tried) < 2) return 77;
    dstest::Verdict v;
    v.expect(HeadSplit::supported(kType, kIn, kOut), "the model's head can be split");
    v.expect(!HeadSplit::supported(14, kIn, kOut) && !HeadSplit::supported(kType, kIn, kOut + 8), "other types and part blocks cannot");
    check(cudaSetDevice(0), "device 0");
    cudaStream_t sa, sb;
    check(cudaStreamCreate(&sa), "stream");
    check(cudaStreamCreate(&sb), "stream");
    const Dev<uint8_t> w(random_rows());
    std::unique_ptr<HeadSplit> split = HeadSplit::create(w.p, kIn, kOut, 0, 1);
    if (!split) {
        std::printf("FAIL: no room for the split's buffers\n");
        return 1;
    }
    check(cudaMemcpyPeer(split->peer_dst(), 1, split->peer_src(), 0, split->peer_weight_bytes()), "the peer's rows");
    check(cudaDeviceSynchronize(), "the peer's rows");
    std::printf("rows: %d on device 0, %d on device 1 (%.0f MiB)\n", kOut - split->peer_rows(), split->peer_rows(),
                (double) split->peer_weight_bytes() / (1024.0 * 1024.0));

    const size_t xb = k::native_q8_1_bytes(kIn, kCols);
    const Dev<float> xa(dstest::randn((size_t) kCols * kIn, 21)), xc(dstest::randn((size_t) kCols * kIn, 22, 3.f));
    const Dev<uint8_t> qa(xb), qb(xb);
    k::native_quantize_q8_1(xa.p, qa.p, kIn, kCols, sa);
    k::native_quantize_q8_1(xc.p, qb.p, kIn, kCols, sa);
    const size_t all = (size_t) (kCols + 1) * kOut;   // a guard row past the widest window
    const Dev<float> whole(all), ya(all), yb(all);

    v.expect(!split->run(qa.p, ya.p, 1, sa), "no split before warm()");
    v.expect(split->warm(), "the peer's part runs");
    v.expect(!split->run(qa.p, ya.p, kCols + 1, sa), "a wider window is left to the whole product");

    for (const int T : {1, 2, 3, 4, 5, 6, 7, 8}) {
        const size_t n = (size_t) T * kOut;
        check(cudaMemsetAsync(whole.p, 0xa5, all * sizeof(float), sa), "memset");
        check(cudaMemsetAsync(ya.p, 0xa5, all * sizeof(float), sa), "memset");
        k::native_mmvq(kType, w.p, qa.p, whole.p, kIn, kOut, T, sa);
        v.expect(split->run(qa.p, ya.p, T, sa), "the split runs");
        check(cudaStreamSynchronize(sa), "sync");
        const std::vector<float> a = whole.down(), b = ya.down();
        const size_t bad = mismatches(a, b, n), past = mismatches(a, b, all) - bad;
        const bool finite = std::all_of(a.begin(), a.begin() + (ptrdiff_t) n, [](float f) { return std::isfinite(f); });
        std::printf("T=%d: %zu of %zu logits differ, %zu past the window\n", T, bad, n, past);
        v.expect(finite, "the reference is finite");
        v.expect(bad == 0 && past == 0, "the split writes the whole product's bytes and nothing else");
    }

    // two streams in turn with no wait between them, as a window's head and the drafter's: a run overwrites the staging
    // only once the run before it has left it
    Dev<float> wb(all);
    check(cudaMemsetAsync(whole.p, 0, all * sizeof(float), sa), "memset");
    check(cudaMemsetAsync(wb.p, 0, all * sizeof(float), sa), "memset");
    check(cudaMemsetAsync(ya.p, 0, all * sizeof(float), sa), "memset");
    check(cudaMemsetAsync(yb.p, 0, all * sizeof(float), sa), "memset");
    k::native_mmvq(kType, w.p, qa.p, whole.p, kIn, kOut, 8, sa);
    k::native_mmvq(kType, w.p, qb.p, wb.p, kIn, kOut, 4, sa);
    check(cudaStreamSynchronize(sa), "sync");
    const std::vector<float> ra = whole.down(), rb = wb.down();
    size_t bad = 0;
    for (int round = 0; round < 20; ++round) {
        for (int i = 0; i < 4; ++i)
            v.expect(split->run(qa.p, ya.p, 8, sa) && split->run(qb.p, yb.p, 4, sb), "the split runs on two streams");
        check(cudaStreamSynchronize(sa), "sync");
        check(cudaStreamSynchronize(sb), "sync");
        bad += mismatches(ra, ya.down(), all) + mismatches(rb, yb.down(), all);
    }
    std::printf("two streams: %zu logits differ\n", bad);
    v.expect(bad == 0, "streams that share the staging keep their own logits");

    for (const int T : {1, 2, 4, 6, 8}) {
        const double one = latency_us([&] { k::native_mmvq(kType, w.p, qa.p, whole.p, kIn, kOut, T, sa); }, sa);
        const double two = latency_us([&] { v.expect(split->run(qa.p, ya.p, T, sa), "the split runs"); }, sa);
        std::printf("bench T=%d: whole %.1f us, split %.1f us (%+.1f us)\n", T, one, two, two - one);
    }

    split.reset();
    cudaStreamDestroy(sa);
    cudaStreamDestroy(sb);
    std::printf(v.failures ? "FAILED\n" : "PASS\n");
    return v.failures ? 1 : 0;
}
