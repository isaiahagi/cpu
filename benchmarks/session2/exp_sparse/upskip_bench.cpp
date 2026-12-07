// upskip_bench.cpp - session2: does skipping the up rows of inactive expert neurons save memory time on this PC?
//
// SmallThinker experts: out = down( ReLU(gate x) * (up x) ). A neuron with gate <= 0 contributes exactly zero, so its up row
// (1536 weights, Q4_0 = 864 bytes) need not be read. Skipped rows are scattered (about 75% of rows per token), so hardware
// prefetchers may fetch them anyway. This benchmark replays the REAL access pattern of the up matrices: expert choices from
// route.bin and active neurons from gate.bin (written by session2/exp_head/headlab.exe), over a buffer laid out like the model
// (32 layers x 32 experts x 768 rows x 864 B = 680 MB, plain Q4_0 rows, not repacked), with ggml's own Q4_0 x Q8_0 dot product.
// Modes per token (4 threads, one barrier per layer like ggml's per-op barriers):
//   dense  : all 768 rows of each of the 4 selected experts (what the model reads today, in the plain layout)
//   sparse : only the rows of active neurons (exact: the result for skipped rows is multiplied by zero anyway)
//   sparse-g8 : rows in groups of 8 neurons, a group read if any neuron in it is active (the stock 8-row repack granularity)
// Output: ms per token for the up matrices and the effective read speed; the decision rule is in README.md.
// usage: upskip_bench DATA_DIR [n_tokens] [threads]
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <omp.h>
#include <intrin.h>
#include "ggml.h"
#include "ggml-cpu.h"

static const int NL = 32, NE = 32, NU = 4, NFF = 768, D = 1536;

int main(int argc, char ** argv) {
    if (argc < 2) { fprintf(stderr, "usage: upskip_bench DATA_DIR [n_tokens] [threads]\n"); return 1; }
    const std::string dir = argv[1];
    const int ntok = argc > 2 ? atoi(argv[2]) : 2000;
    const int nth = argc > 3 ? atoi(argv[3]) : 4;
    ggml_cpu_init();
    const size_t rs = ggml_row_size(GGML_TYPE_Q4_0, D);                 // 864
    const size_t q8rs = ggml_row_size(GGML_TYPE_Q8_0, D);
    const auto * tq = ggml_get_type_traits_cpu(GGML_TYPE_Q4_0);
    const auto * t8 = ggml_get_type_traits_cpu(GGML_TYPE_Q8_0);
    // weights: random Q4_0 bytes with a valid small fp16 scale per block
    const size_t nrows = (size_t) NL * NE * NFF;
    std::vector<uint8_t> W(nrows * rs);
    {
        uint64_t s = 88172645463325252ull;
        for (size_t i = 0; i < W.size(); i += 8) { s ^= s << 13; s ^= s >> 7; s ^= s << 17; memcpy(&W[i], &s, std::min<size_t>(8, W.size() - i)); }
        const ggml_fp16_t d = ggml_fp32_to_fp16(0.01f);
        const size_t bs = ggml_type_size(GGML_TYPE_Q4_0);
        for (size_t b = 0; b < W.size() / bs; b++) memcpy(&W[b * bs], &d, 2);
    }
    // activations: one Q8_0 vector per thread (the real kernel quantises x once per token)
    std::vector<float> x(D); for (int j = 0; j < D; j++) x[j] = (float) ((j * 7919) % 101 - 50) / 50.0f;
    std::vector<uint8_t> xq(q8rs); t8->from_float(x.data(), xq.data(), D);
    // access pattern from the dump
    const size_t route_per_pos = (size_t) NL * NU * 5, gate_per_pos = (size_t) NL * NU * (NFF / 8), REF = 64 * 8 + 16;
    FILE * fr = fopen((dir + "/ref.bin").c_str(), "rb"), * fo = fopen((dir + "/route.bin").c_str(), "rb"), * fg = fopen((dir + "/gate.bin").c_str(), "rb");
    if (!fr || !fo || !fg) { fprintf(stderr, "cannot open dump files in %s\n", dir.c_str()); return 1; }
    struct tok { std::vector<int8_t> e; std::vector<uint8_t> bits; };
    std::vector<tok> T;
    std::vector<uint8_t> rr(REF), ro(route_per_pos), rg(gate_per_pos);
    while ((int) T.size() < ntok && fread(rr.data(), 1, REF, fr) == REF && fread(ro.data(), 1, route_per_pos, fo) == route_per_pos && fread(rg.data(), 1, gate_per_pos, fg) == gate_per_pos) {
        tok t; t.e.resize(NL * NU); bool ok = true;
        for (int il = 0; il < NL; il++) for (int k = 0; k < NU; k++) { t.e[il * NU + k] = (int8_t) ro[il * NU * 5 + k]; if (t.e[il * NU + k] < 0) ok = false; }
        if (!ok) continue;
        t.bits = rg; T.push_back(std::move(t));
    }
    fclose(fr); fclose(fo); fclose(fg);
    printf("tokens replayed %zu, threads %d, up rows %zu B, model up buffer %.0f MB\n", T.size(), nth, rs, W.size() / 1e6);
    // Row lists are built BEFORE timing (v2, 01:25): the v1 smoke build rebuilt the full list in every thread inside the timed
    // loop, which adds the same bookkeeping to every mode and blurs the memory question. A real kernel would build the sparse
    // list once per token and layer from the gate output; that cost is measured separately below (single thread).
    // sparse list entry = k * 768 + j (k = slot of the selected expert, j = neuron); g8 list entry = k * 96 + g (group of 8).
    std::vector<uint16_t> LS, LG; std::vector<size_t> OS(T.size() * NL + 1, 0), OG(T.size() * NL + 1, 0);
    double build_ms = 0;
    {
        const auto b0 = std::chrono::steady_clock::now();
        for (size_t ti = 0; ti < T.size(); ti++) for (int il = 0; il < NL; il++) {
            for (int k = 0; k < NU; k++) {
                const uint64_t * w = (const uint64_t *) &T[ti].bits[((size_t) il * NU + k) * (NFF / 8)];
                for (int q = 0; q < NFF / 64; q++) { uint64_t m = w[q]; while (m) { unsigned long b; _BitScanForward64(&b, m); LS.push_back((uint16_t) (k * NFF + q * 64 + (int) b)); m &= m - 1; } }
            }
            OS[ti * NL + il + 1] = LS.size();
        }
        build_ms = std::chrono::duration<double>(std::chrono::steady_clock::now() - b0).count() * 1000.0 / T.size();
        for (size_t ti = 0; ti < T.size(); ti++) for (int il = 0; il < NL; il++) {
            for (int k = 0; k < NU; k++) { const uint8_t * b = &T[ti].bits[((size_t) il * NU + k) * (NFF / 8)]; for (int g = 0; g < NFF / 8; g++) if (b[g]) LG.push_back((uint16_t) (k * (NFF / 8) + g)); }
            OG[ti * NL + il + 1] = LG.size();
        }
    }
    printf("sparse list build (single thread, includes vector growth) %.3f ms/token\n", build_ms);
    double act_share = 0, g8_share = 0;
    auto run = [&](int mode, double & mb_read) {
        omp_set_num_threads(nth);
        std::vector<float> sink(nth * 16, 0.0f);
        double bytes = 0;
        const auto t0 = std::chrono::steady_clock::now();
        #pragma omp parallel
        {
            const int ith = omp_get_thread_num();
            float acc = 0;
            double mybytes = 0;
            for (size_t ti = 0; ti < T.size(); ti++) {
                const tok & t = T[ti];
                for (int il = 0; il < NL; il++) {
                    size_t base[NU];
                    for (int k = 0; k < NU; k++) base[k] = ((size_t) il * NE + t.e[il * NU + k]) * NFF;
                    const size_t li = ti * NL + il;
                    // n rows this layer; split evenly over the threads (contiguous chunks keep each thread's reads in order)
                    const size_t n = mode == 0 ? (size_t) NU * NFF : mode == 1 ? OS[li + 1] - OS[li] : (OG[li + 1] - OG[li]) * 8;
                    const size_t c0 = n * ith / nth, c1 = n * (ith + 1) / nth;
                    for (size_t r = c0; r < c1; r++) {
                        size_t row;
                        if (mode == 0) row = base[r / NFF] + r % NFF;
                        else if (mode == 1) { const unsigned v = LS[OS[li] + r]; row = base[v / NFF] + v % NFF; }
                        else { const unsigned v = LG[OG[li] + r / 8]; row = base[v / (NFF / 8)] + (v % (NFF / 8)) * 8 + r % 8; }
                        float v; tq->vec_dot(D, &v, 0, &W[row * rs], 0, xq.data(), 0, 1); acc += v;
                    }
                    mybytes += (double) (c1 - c0) * rs;
                    #pragma omp barrier
                }
            }
            sink[ith * 16] = acc;
            #pragma omp atomic
            bytes += mybytes;
        }
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        float chk = 0; for (float v : sink) chk += v;
        mb_read = bytes / T.size() / 1e6;
        return std::make_pair(s * 1000.0 / T.size(), chk);
    };
    // shares
    for (const tok & t : T) for (int i = 0; i < NL * NU; i++) for (int g = 0; g < NFF / 8; g++) { const uint8_t v = t.bits[(size_t) i * (NFF / 8) + g]; act_share += __popcnt(v); g8_share += v != 0; }
    act_share /= (double) T.size() * NL * NU * NFF; g8_share /= (double) T.size() * NL * NU * (NFF / 8);
    printf("active neurons %.4f, active groups of 8 %.4f\n", act_share, g8_share);
    const char * names[3] = {"dense", "sparse", "sparse-g8"};
    // warm-up pass, then NR rounds of each mode in rotating order (median of NR)
    const int NR = 5;
    double mb; run(0, mb);
    std::vector<double> ms[3];
    for (int rep = 0; rep < NR; rep++) for (int k = 0; k < 3; k++) { const int m = (k + rep) % 3; auto r = run(m, mb); ms[m].push_back(r.first); printf("round %d %-9s %.3f ms/token, %.1f MB/token, %.2f GB/s (check %.3g)\n", rep, names[m], r.first, mb, mb / r.first, r.second); }
    for (int m = 0; m < 3; m++) { std::sort(ms[m].begin(), ms[m].end()); printf("RESULT %-9s median %.3f ms/token (min %.3f max %.3f)\n", names[m], ms[m][NR / 2], ms[m][0], ms[m][NR - 1]); }
    printf("RESULT sparse/dense time ratio %.3f (bytes ratio %.3f); sparse-g8/dense %.3f (bytes ratio %.3f)\n", ms[1][NR / 2] / ms[0][NR / 2], act_share, ms[2][NR / 2] / ms[0][NR / 2], g8_share);
    return 0;
}
