// sparse_ana.cpp - session2 offline analysis of exact expert-neuron skipping (no model run; reads files written by headlab).
//
// SmallThinker's experts use ReLU(gate) * up -> down. A neuron whose gate value is <= 0 contributes exactly zero, so its up row
// and its down column need not be read. Memory is read in blocks, so a kernel can only skip a group of G neurons when all G are
// off for this token. Permuting the neurons of an expert (rows of gate and up, columns of down, the same permutation) changes
// nothing in the result, but it decides which neurons share a group. This tool measures, on held-out tokens:
//   - the share of all-off groups for G = 8, 16, 32, 64 in the stock order, after sorting neurons by firing rate, and after a
//     greedy co-activation grouping (both permutations built on the fit half only);
//   - the bytes that exact skipping would save per token (up and down matrices, 85 MB each in SmallThinker Q4_0);
//   - (direction 6) how the normalised routing weights of the 4 selected experts are spread, and how many expert reads a
//     threshold on that weight would remove (that part is NOT exact).
// usage: sparse_ana N_LAYER N_USED N_FF DIR [DIR ...]
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <string>
#include <vector>
#include <intrin.h>

static const int TOPN = 64;
static const size_t REF_BYTES = TOPN * 4 * 2 + 4 * 4;

struct pos_t { int set; int32_t src; };

int main(int argc, char ** argv) {
    if (argc < 5) { fprintf(stderr, "usage: sparse_ana N_LAYER N_USED N_FF DIR [DIR ...]\n"); return 1; }
    const int NL = atoi(argv[1]), NU = atoi(argv[2]), NFF = atoi(argv[3]);
    const int NB8 = NFF / 8;
    const int NE = 32;   // experts per layer (SmallThinker); ids are read from the file
    const size_t route_per_pos = (size_t) NL * NU * (1 + 4);
    const size_t gate_per_pos  = (size_t) NL * NU * NB8;

    // per (layer, expert): list of activity bit-vectors of the tokens routed to it, split fit/test
    struct bucket { std::vector<uint8_t> fit, test; int nfit = 0, ntest = 0; };
    std::vector<bucket> B((size_t) NL * NE);
    // routing weights
    std::vector<double> wsorted_sum(NU, 0.0); double wcount = 0;
    const int NTH = 6; const double TH[NTH] = {0.02, 0.05, 0.1, 0.15, 0.2, 0.25};
    double below[NTH] = {0};             // expert reads (token x layer x expert) with normalised weight < th
    double mass_below[NTH] = {0};        // routing weight removed
    double nreads = 0;
    long long npos_total = 0, npos_valid = 0;

    for (int a = 4; a < argc; a++) {
        std::string dir = argv[a];
        FILE * fr = fopen((dir + "/ref.bin").c_str(), "rb");
        FILE * fo = fopen((dir + "/route.bin").c_str(), "rb");
        FILE * fg = fopen((dir + "/gate.bin").c_str(), "rb");
        if (!fr || !fo || !fg) { fprintf(stderr, "cannot open files in %s\n", dir.c_str()); return 1; }
        std::vector<uint8_t> rr(REF_BYTES), ro(route_per_pos), rg(gate_per_pos);
        while (fread(rr.data(), 1, REF_BYTES, fr) == REF_BYTES) {
            if (fread(ro.data(), 1, route_per_pos, fo) != route_per_pos) break;
            if (fread(rg.data(), 1, gate_per_pos, fg) != gate_per_pos) break;
            npos_total++;
            int32_t src; memcpy(&src, rr.data() + TOPN * 8 + 8, 4);
            const bool is_fit = (src % 2) == 0;
            bool valid = true;
            const uint8_t * rp = ro.data();
            for (int il = 0; il < NL; il++) {
                const int8_t * ids = (const int8_t *) rp; const float * w = (const float *) (rp + NU);
                rp += NU * 5;
                if (ids[0] < 0) { valid = false; continue; }
                float ws[16]; for (int k = 0; k < NU; k++) ws[k] = w[k];
                std::sort(ws, ws + NU, [](float x, float y) { return x > y; });
                for (int k = 0; k < NU; k++) wsorted_sum[k] += ws[k];
                wcount += 1;
                for (int k = 0; k < NU; k++) {
                    nreads += 1;
                    for (int t = 0; t < NTH; t++) if (w[k] < TH[t] && k >= 0) { below[t] += 1; mass_below[t] += w[k]; }
                }
                for (int k = 0; k < NU; k++) {
                    const int e = ids[k];
                    if (e < 0 || e >= NE) continue;
                    bucket & bk = B[(size_t) il * NE + e];
                    const uint8_t * bits = rg.data() + ((size_t) il * NU + k) * NB8;
                    auto & vec = is_fit ? bk.fit : bk.test;
                    vec.insert(vec.end(), bits, bits + NB8);
                    (is_fit ? bk.nfit : bk.ntest)++;
                }
            }
            if (valid) npos_valid++;
        }
        fclose(fr); fclose(fo); fclose(fg);
    }
    printf("positions read %lld, with routes %lld\n", npos_total, npos_valid);
    printf("ROUTING mean normalised weight of the 1st..%dth expert (sorted):", NU);
    for (int k = 0; k < NU; k++) printf(" %.4f", wsorted_sum[k] / wcount);
    printf("\n");
    for (int t = 0; t < NTH; t++)
        printf("ROUTING threshold %.2f: share of expert reads below it %.4f, routing weight they carry (share of total) %.4f\n",
               TH[t], below[t] / nreads, mass_below[t] / wcount);

    // ---- neuron grouping
    const int NG = 4; const int GS[NG] = {8, 16, 32, 64};
    // results: per strategy (0 stock, 1 rate-sorted, 2 greedy), per G: all-off group count, total group count (test half)
    double alloff[3][NG] = {{0}}, total[3][NG] = {{0}};
    double neuron_off = 0, neuron_tot = 0;
    std::vector<double> layer_off(NL, 0), layer_tot(NL, 0), layer_g32[3]; for (auto & v : layer_g32) v.assign(NL, 0);
    std::vector<double> layer_g32_tot(NL, 0);
    for (int il = 0; il < NL; il++) for (int e = 0; e < NE; e++) {
        bucket & bk = B[(size_t) il * NE + e];
        if (bk.nfit < 16 || bk.ntest < 1) continue;
        // firing counts per neuron on fit
        std::vector<int> cnt(NFF, 0);
        for (int t = 0; t < bk.nfit; t++) { const uint8_t * b = &bk.fit[(size_t) t * NB8]; for (int i = 0; i < NFF; i++) cnt[i] += (b[i >> 3] >> (i & 7)) & 1; }
        std::vector<int> perm_stock(NFF), perm_rate(NFF);
        std::iota(perm_stock.begin(), perm_stock.end(), 0);
        perm_rate = perm_stock;
        std::stable_sort(perm_rate.begin(), perm_rate.end(), [&](int x, int y) { return cnt[x] < cnt[y]; });
        // neuron-major bitsets over fit tokens for the greedy grouping
        const int W64 = (bk.nfit + 63) / 64;
        std::vector<uint64_t> nb((size_t) NFF * W64, 0);
        for (int t = 0; t < bk.nfit; t++) { const uint8_t * b = &bk.fit[(size_t) t * NB8]; for (int i = 0; i < NFF; i++) if ((b[i >> 3] >> (i & 7)) & 1) nb[(size_t) i * W64 + (t >> 6)] |= 1ull << (t & 63); }
        // greedy: build groups of 32 (also used for 8 and 16 by splitting in build order, and 64 by pairing)
        std::vector<int> perm_greedy; perm_greedy.reserve(NFF);
        std::vector<char> used(NFF, 0);
        std::vector<uint64_t> uni(W64);
        for (int gstart = 0; gstart < NFF; gstart += 32) {
            // seed: least active unused neuron
            int seed = -1; for (int i : perm_rate) if (!used[i]) { seed = i; break; }
            used[seed] = 1; perm_greedy.push_back(seed);
            for (int w = 0; w < W64; w++) uni[w] = nb[(size_t) seed * W64 + w];
            for (int m = 1; m < 32 && (int) perm_greedy.size() < NFF; m++) {
                int best = -1; int bestc = 1 << 30;
                for (int i = 0; i < NFF; i++) {
                    if (used[i]) continue;
                    int c = 0; const uint64_t * v = &nb[(size_t) i * W64];
                    for (int w = 0; w < W64; w++) c += (int) __popcnt64(uni[w] | v[w]);
                    if (c < bestc || (c == bestc && cnt[i] < cnt[best])) { bestc = c; best = i; }
                }
                used[best] = 1; perm_greedy.push_back(best);
                for (int w = 0; w < W64; w++) uni[w] |= nb[(size_t) best * W64 + w];
            }
        }
        const std::vector<int> * perms[3] = {&perm_stock, &perm_rate, &perm_greedy};
        // evaluate on test
        for (int t = 0; t < bk.ntest; t++) {
            const uint8_t * b = &bk.test[(size_t) t * NB8];
            int on = 0; for (int i = 0; i < NFF; i++) on += (b[i >> 3] >> (i & 7)) & 1;
            neuron_off += NFF - on; neuron_tot += NFF; layer_off[il] += NFF - on; layer_tot[il] += NFF;
            for (int s = 0; s < 3; s++) {
                const std::vector<int> & P = *perms[s];
                for (int gi = 0; gi < NG; gi++) {
                    const int G = GS[gi];
                    for (int g0 = 0; g0 < NFF; g0 += G) {
                        bool any = false;
                        for (int j = g0; j < g0 + G && j < NFF; j++) { const int i = P[j]; if ((b[i >> 3] >> (i & 7)) & 1) { any = true; break; } }
                        alloff[s][gi] += !any; total[s][gi] += 1;
                        if (G == 32) { layer_g32[s][il] += !any; if (s == 0) layer_g32_tot[il] += 1; }
                    }
                }
            }
        }
    }
    printf("NEURONS off (gate <= 0) on the test half: %.4f\n", neuron_off / neuron_tot);
    const char * sname[3] = {"stock order", "sorted by firing rate (fit half)", "greedy co-activation groups of 32 (fit half)"};
    for (int s = 0; s < 3; s++) {
        printf("GROUPS %s:", sname[s]);
        for (int gi = 0; gi < NG; gi++) printf(" G%d=%.4f", GS[gi], alloff[s][gi] / total[s][gi]);
        printf("\n");
    }
    printf("BYTES exact skip of up+down (170 MB per token in SmallThinker Q4_0), MB saved per token:\n");
    for (int s = 0; s < 3; s++) {
        printf("  %s:", sname[s]);
        for (int gi = 0; gi < NG; gi++) printf(" G%d=%.1f", GS[gi], 170.0 * alloff[s][gi] / total[s][gi]);
        printf("  (ideal, one neuron at a time: %.1f)\n", 170.0 * neuron_off / neuron_tot);
    }
    printf("LAYER, neurons_off, G32_stock, G32_rate, G32_greedy\n");
    for (int il = 0; il < NL; il++) if (layer_tot[il] > 0)
        printf("%d, %.4f, %.4f, %.4f, %.4f\n", il, layer_off[il] / layer_tot[il], layer_g32[0][il] / layer_g32_tot[il], layer_g32[1][il] / layer_g32_tot[il], layer_g32[2][il] / layer_g32_tot[il]);
    return 0;
}
