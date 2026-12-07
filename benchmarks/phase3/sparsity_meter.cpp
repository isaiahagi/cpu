// sparsity_meter.cpp - Phase 3 measurement tool (reads only, changes nothing in the model).
// Runs a model over real text in 512-token pieces and, for every MoE layer, measures:
//  (a) how many ReGLU gate values are <= 0 (those neurons contribute exactly 0, so their up and down weights need not be read),
//      counted per token, per selected expert, per neuron; also how many whole 32-neuron and 8-neuron blocks are all <= 0;
//  (b) how many different experts k consecutive tokens use (k = 2, 4, 8), the real value to compare with the independent-routing
//      formula n_experts * (1 - (1 - top_k / n_experts)^k), and how many of the top-k experts two neighbouring tokens share.
// Based on the structure of examples/eval-callback (llama.cpp b13024). Prints a report to stdout.
// env: SM_MAX_TOKENS (default 12288), SM_CHUNK (default 512)
#include "arg.h"
#include "common.h"
#include "log.h"
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <clocale>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <set>
#include <string>
#include <vector>

struct meter {
    static const int KS = 3;
    const int ks[KS] = {2, 4, 8};
    int n_expert = 0, n_used = 0, n_ff = 0;
    std::vector<double> le0, tot, b32_all0, b32_tot, b8_all0, b8_tot;      // per layer
    std::vector<double> win_sum[KS], win_cnt[KS];                         // per layer, per window size
    std::vector<double> adj_overlap, adj_cnt;                              // per layer
    std::vector<double> pertok_hist;                                       // histogram of per-token sparsity (all layers), 20 bins
    std::vector<uint8_t> buf;
    int nl = 0;
    void ensure(int il) {
        if (il < nl) return;
        nl = il + 1;
        for (auto * v : {&le0, &tot, &b32_all0, &b32_tot, &b8_all0, &b8_tot, &adj_overlap, &adj_cnt}) v->resize(nl, 0.0);
        for (int k = 0; k < KS; k++) { win_sum[k].resize(nl, 0.0); win_cnt[k].resize(nl, 0.0); }
        if (pertok_hist.empty()) pertok_hist.assign(20, 0.0);
    }
};

static bool cb(struct ggml_tensor * t, bool ask, void * ud) {
    meter & m = *(meter *) ud;
    int il = -1;
    char tmp[96];
    bool is_gate = false, is_topk = false;
    if (sscanf(t->name, "ffn_moe_gate-%d", &il) == 1) {
        snprintf(tmp, sizeof tmp, "ffn_moe_gate-%d", il);
        is_gate = strcmp(tmp, t->name) == 0;      // exact name only, no view or reshape suffix
    }
    if (!is_gate && sscanf(t->name, "ffn_moe_topk-%d", &il) == 1) {
        snprintf(tmp, sizeof tmp, "ffn_moe_topk-%d", il);
        is_topk = strcmp(tmp, t->name) == 0;
    }
    if (ask) return is_gate || is_topk;
    if (!is_gate && !is_topk) return true;
    m.ensure(il);
    const size_t nbytes = ggml_nbytes(t);
    m.buf.resize(nbytes);
    ggml_backend_tensor_get(t, m.buf.data(), 0, nbytes);
    if (is_gate) {
        if (t->type != GGML_TYPE_F32 || t->ne[3] != 1) return true;
        const int64_t nff = t->ne[0], nu = t->ne[1], nt = t->ne[2];
        m.n_ff = (int) nff; m.n_used = (int) nu;
        for (int64_t tok = 0; tok < nt; tok++) {
            double tok_le0 = 0, tok_tot = 0;
            for (int64_t e = 0; e < nu; e++) {
                const float * row = (const float *) (m.buf.data() + e * t->nb[1] + tok * t->nb[2]);
                int64_t z = 0;
                for (int64_t b = 0; b + 32 <= nff; b += 32) {
                    int c = 0;
                    for (int i = 0; i < 32; i++) c += row[b + i] <= 0.0f;
                    z += c;
                    m.b32_tot[il] += 1; m.b32_all0[il] += (c == 32);
                    for (int g = 0; g < 4; g++) {
                        int c8 = 0;
                        for (int i = 0; i < 8; i++) c8 += row[b + g * 8 + i] <= 0.0f;
                        m.b8_tot[il] += 1; m.b8_all0[il] += (c8 == 8);
                    }
                }
                m.le0[il] += z; m.tot[il] += (double) ((nff / 32) * 32);
                tok_le0 += z; tok_tot += (double) ((nff / 32) * 32);
            }
            int bin = (int) (20.0 * tok_le0 / tok_tot); if (bin > 19) bin = 19;
            m.pertok_hist[bin] += 1;
        }
    } else {
        if (t->type != GGML_TYPE_I32) return true;
        const int64_t nu = t->ne[0], nt = t->ne[1];
        // the top-k tensor is a VIEW of the full sorted expert list: rows are n_expert ints apart, not n_used. Always use the byte strides.
        const uint8_t * base = m.buf.data();
        auto id = [&](int64_t tok, int64_t e) -> int32_t { return *(const int32_t *) (base + e * t->nb[0] + tok * t->nb[1]); };
        for (int k = 0; k < meter::KS; k++) {
            const int w = m.ks[k];
            for (int64_t s = 0; s + w <= nt; s++) {
                std::set<int32_t> u;
                for (int j = 0; j < w; j++) for (int64_t e = 0; e < nu; e++) u.insert(id(s + j, e));
                m.win_sum[k][il] += (double) u.size(); m.win_cnt[k][il] += 1;
            }
        }
        for (int64_t s = 0; s + 1 < nt; s++) {
            int ov = 0;
            for (int64_t a = 0; a < nu; a++) for (int64_t b = 0; b < nu; b++) ov += id(s, a) == id(s + 1, b);
            m.adj_overlap[il] += ov; m.adj_cnt[il] += 1;
        }
    }
    return true;
}

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");
    meter m;
    common_params params;
    common_init();
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_COMMON)) return 1;
    llama_backend_init();
    llama_numa_init(params.numa);
    params.cb_eval = cb;
    params.cb_eval_user_data = &m;
    params.warmup = false;
    auto llama_init = common_init_from_params(params);
    auto * model = llama_init->model();
    auto * ctx   = llama_init->context();
    if (!model || !ctx) { fprintf(stderr, "init failed\n"); return 1; }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const bool add_bos = llama_vocab_get_add_bos(vocab);
    std::vector<llama_token> all = common_tokenize(ctx, params.prompt, false, true);
    const int max_tok = getenv("SM_MAX_TOKENS") ? atoi(getenv("SM_MAX_TOKENS")) : 12288;
    const int chunk = getenv("SM_CHUNK") ? atoi(getenv("SM_CHUNK")) : 512;
    if ((int) all.size() > max_tok) all.resize(max_tok);
    int pieces = 0; long long ntok = 0;
    for (size_t i = 0; i + 16 <= all.size(); i += chunk) {
        std::vector<llama_token> piece;
        if (add_bos) piece.push_back(llama_vocab_bos(vocab));
        for (size_t j = i; j < std::min(all.size(), i + chunk); j++) piece.push_back(all[j]);
        llama_memory_clear(llama_get_memory(ctx), true);
        common_batch batch = common_batch_get_one(ctx, piece);
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) { fprintf(stderr, "decode failed\n"); return 1; }
        pieces++; ntok += (long long) piece.size();
    }
    printf("SPARSITY_METER_RESULT\n");
    printf("pieces %d, tokens %lld, layers %d, experts used per token %d, neurons per expert %d\n", pieces, ntok, m.nl, m.n_used, m.n_ff);
    double sum_s = 0, sum_b32 = 0, sum_b8 = 0; int cnt = 0;
    printf("layer, share_gate_le0, share_32blocks_all0, share_8blocks_all0\n");
    for (int il = 0; il < m.nl; il++) {
        if (m.tot[il] <= 0) continue;
        const double s = m.le0[il] / m.tot[il], b32 = m.b32_all0[il] / m.b32_tot[il], b8 = m.b8_all0[il] / m.b8_tot[il];
        printf("%d, %.4f, %.5f, %.5f\n", il, s, b32, b8);
        sum_s += s; sum_b32 += b32; sum_b8 += b8; cnt++;
    }
    printf("MEAN over layers: share_gate_le0 %.4f, share_32blocks_all0 %.5f, share_8blocks_all0 %.5f\n", sum_s / cnt, sum_b32 / cnt, sum_b8 / cnt);
    printf("per-token sparsity histogram (20 bins from 0 to 1, count of token x layer): ");
    for (double h : m.pertok_hist) printf("%.0f ", h);
    printf("\n");
    for (int k = 0; k < meter::KS; k++) {
        double sum = 0; int c = 0;
        for (int il = 0; il < m.nl; il++) if (m.win_cnt[k][il] > 0) { sum += m.win_sum[k][il] / m.win_cnt[k][il]; c++; }
        const int w = m.ks[k];
        printf("distinct experts in %d consecutive tokens: mean over layers %.3f (one token uses %d)\n", w, c ? sum / c : 0.0, m.n_used);
    }
    { double sum = 0; int c = 0; for (int il = 0; il < m.nl; il++) if (m.adj_cnt[il] > 0) { sum += m.adj_overlap[il] / m.adj_cnt[il]; c++; }
      printf("experts shared by two neighbouring tokens: mean %.3f of %d\n", c ? sum / c : 0.0, m.n_used); }
    llama_backend_free();
    return 0;
}
