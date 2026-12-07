// headlab.cpp - session2 measurement tool (reads only, changes nothing in the model or its output).
// Built against the static libraries of the unmodified llama.cpp b13024 tree (same way as benchmarks/phase3/sparsity_meter.cpp).
//
// Records, for every position where the model predicts a next token:
//   hidden.f32  : the final hidden state that goes into the output head ("result_norm", n_embd floats)
//   ref.bin     : the model's own logits summarised: top-64 token ids and logits (from llama.cpp, exact), log-sum-exp,
//                 the token that came next (text mode: the real next token; gen mode: the greedy pick), source id, position
//   route.bin   : per layer, the n_expert_used selected experts (int8) and their normalised routing weights (float)
//   gate.bin    : per layer, per selected expert, one bit per expert neuron: 1 if its gate value is > 0 (ReLU passes it)
//
// Modes (env HL_MODE):
//   text : run the text file given with -f in 512-token pieces (env HL_CHUNK, HL_MAX_TOKENS); every position is an output.
//   gen  : -f is a file with one prompt per line ("\n" written as the two characters \ and n). Each prompt is wrapped in the
//          model's chat template and the model writes HL_GEN_TOKENS tokens greedily (stops early at end of generation).
// Output folder: env HL_OUT (must exist). Prints a short summary to stdout.
#include "arg.h"
#include "common.h"
#include "log.h"
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <clocale>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

static const int TOPN = 64;

struct pending_route {
    std::vector<int32_t> ids;   // [layer][n_used][n_tok]
    std::vector<float>   w;
};

struct lab {
    int n_embd = 0, n_used = 0, n_layer = 0;
    int cur_ntok = 0;                     // tokens in the current ubatch
    bool capture_routes = true;
    std::vector<float> hidden;            // [n_out][n_embd] of the current ubatch
    int hidden_rows = 0;
    // routes of the current ubatch, per layer: ids [n_used * n_tok], weights [n_used * n_tok]
    std::vector<std::vector<int32_t>> rid;
    std::vector<std::vector<float>>   rw;
    std::vector<std::vector<uint8_t>> gb;   // per layer: [n_tok][n_used][n_ff/8] bit set if the gate value is > 0
    int n_ff = 0;
    std::vector<uint8_t> buf;
};

static bool exact_name(const char * name, const char * prefix, int * il) {
    char tmp[96];
    int v = -1;
    char fmt[64];
    snprintf(fmt, sizeof fmt, "%s-%%d", prefix);
    if (sscanf(name, fmt, &v) != 1) return false;
    snprintf(tmp, sizeof tmp, "%s-%d", prefix, v);
    if (strcmp(tmp, name) != 0) return false;
    *il = v;
    return true;
}

static bool cb(struct ggml_tensor * t, bool ask, void * ud) {
    lab & L = *(lab *) ud;
    int il = -1;
    const bool is_norm = strcmp(t->name, "result_norm") == 0;
    const bool is_topk = L.capture_routes && exact_name(t->name, "ffn_moe_topk", &il);
    const bool is_w    = L.capture_routes && !is_topk && exact_name(t->name, "ffn_moe_weights_norm", &il);
    const bool is_g    = L.capture_routes && !is_topk && !is_w && exact_name(t->name, "ffn_moe_gate", &il);
    if (ask) return is_norm || is_topk || is_w || is_g;
    if (!is_norm && !is_topk && !is_w && !is_g) return true;
    const size_t nbytes = ggml_nbytes(t);
    L.buf.resize(nbytes);
    ggml_backend_tensor_get(t, L.buf.data(), 0, nbytes);
    if (is_norm) {
        if (t->type != GGML_TYPE_F32) return true;
        const int64_t ne0 = t->ne[0], ne1 = t->ne[1];
        L.n_embd = (int) ne0;
        L.hidden.resize((size_t) ne0 * ne1);
        for (int64_t r = 0; r < ne1; r++) memcpy(&L.hidden[(size_t) r * ne0], L.buf.data() + r * t->nb[1], ne0 * sizeof(float));
        L.hidden_rows = (int) ne1;
        return true;
    }
    if ((int) L.rid.size() <= il) { L.rid.resize(il + 1); L.rw.resize(il + 1); L.gb.resize(il + 1); }
    if (L.n_layer < il + 1) L.n_layer = il + 1;
    if (is_g) {
        // [n_ff, n_used, n_tok] pre-activation gate values; ReLU(x) == 0 exactly when x <= 0
        if (t->type != GGML_TYPE_F32) return true;
        const int64_t nff = t->ne[0], nu = t->ne[1], nt = t->ne[2];
        L.n_ff = (int) nff;
        const int64_t nb8 = nff / 8;
        L.gb[il].assign(nt * nu * nb8, 0);
        for (int64_t k = 0; k < nt; k++) for (int64_t e = 0; e < nu; e++) {
            const float * row = (const float *) (L.buf.data() + e * t->nb[1] + k * t->nb[2]);
            uint8_t * dst = &L.gb[il][(k * nu + e) * nb8];
            for (int64_t i = 0; i < nff; i++) if (row[i] > 0.0f) dst[i >> 3] |= (uint8_t) (1u << (i & 7));
        }
        return true;
    }
    if (is_topk) {
        if (t->type != GGML_TYPE_I32) return true;
        const int64_t nu = t->ne[0], nt = t->ne[1];
        L.n_used = (int) nu;
        L.rid[il].resize(nu * nt);
        for (int64_t k = 0; k < nt; k++) memcpy(&L.rid[il][k * nu], L.buf.data() + k * t->nb[1], nu * sizeof(int32_t));
    } else {
        if (t->type != GGML_TYPE_F32) return true;
        // weights_norm is [n_used, n_tok] (2d view before the reshape back to 3d)
        const int64_t nu = t->ne[0], nt = t->ne[1] * t->ne[2];
        L.rw[il].resize(nu * nt);
        for (int64_t k = 0; k < nt; k++) {
            const int64_t i1 = t->ne[2] > 1 ? 0 : k, i2 = t->ne[2] > 1 ? k : 0;
            memcpy(&L.rw[il][k * nu], L.buf.data() + i1 * t->nb[1] + i2 * t->nb[2], nu * sizeof(float));
        }
    }
    return true;
}

struct writer {
    FILE * fh = nullptr, * fr = nullptr, * fo = nullptr, * fg = nullptr;
    long long n = 0;
    double sum_lse_check = 0;
};

// one output position: logits row -> top-64 + lse; write hidden row and route rows
static void write_pos(writer & W, lab & L, const float * logits, int n_vocab, int hrow, int route_tok, int route_ntok,
                      int32_t next_tok, int32_t src, int32_t pos) {
    // top-64 by partial sort of indices
    static std::vector<int32_t> idx;
    idx.resize(n_vocab);
    for (int i = 0; i < n_vocab; i++) idx[i] = i;
    std::partial_sort(idx.begin(), idx.begin() + TOPN, idx.end(), [&](int32_t a, int32_t b) {
        return logits[a] > logits[b] || (logits[a] == logits[b] && a < b);
    });
    double mx = logits[idx[0]], s = 0;
    for (int i = 0; i < n_vocab; i++) s += std::exp((double) logits[i] - mx);
    const float lse = (float) (mx + std::log(s));
    int32_t ids[TOPN]; float lg[TOPN];
    for (int k = 0; k < TOPN; k++) { ids[k] = idx[k]; lg[k] = logits[idx[k]]; }
    fwrite(ids, sizeof ids, 1, W.fr);
    fwrite(lg, sizeof lg, 1, W.fr);
    fwrite(&lse, sizeof lse, 1, W.fr);
    fwrite(&next_tok, sizeof next_tok, 1, W.fr);
    fwrite(&src, sizeof src, 1, W.fr);
    fwrite(&pos, sizeof pos, 1, W.fr);
    fwrite(&L.hidden[(size_t) hrow * L.n_embd], sizeof(float), L.n_embd, W.fh);
    // routes: [layer][n_used] ids (int8) and weights (float)
    for (int il = 0; il < L.n_layer; il++) {
        int8_t e[16] = {0}; float w[16] = {0};
        if (il < (int) L.rid.size() && (int) L.rid[il].size() == L.n_used * route_ntok && route_tok >= 0) {
            for (int k = 0; k < L.n_used && k < 16; k++) e[k] = (int8_t) L.rid[il][route_tok * L.n_used + k];
        } else { for (int k = 0; k < 16; k++) e[k] = -1; }
        if (il < (int) L.rw.size() && (int) L.rw[il].size() == L.n_used * route_ntok && route_tok >= 0) {
            for (int k = 0; k < L.n_used && k < 16; k++) w[k] = L.rw[il][route_tok * L.n_used + k];
        }
        fwrite(e, 1, L.n_used, W.fo);
        fwrite(w, sizeof(float), L.n_used, W.fo);
        // gate activity bits for this layer: n_used x n_ff/8 bytes (all zero if not available, then route ids are -1)
        const size_t nb8 = (size_t) L.n_ff / 8, per = (size_t) L.n_used * nb8;
        static std::vector<uint8_t> zero; zero.assign(per, 0);
        if (il < (int) L.gb.size() && L.gb[il].size() == per * route_ntok && route_tok >= 0) fwrite(&L.gb[il][route_tok * per], 1, per, W.fg);
        else fwrite(zero.data(), 1, per, W.fg);
    }
    W.n++;
}

static std::string unescape(const std::string & s) {
    std::string o;
    for (size_t i = 0; i < s.size(); i++) {
        if (s[i] == '\\' && i + 1 < s.size() && s[i + 1] == 'n') { o += '\n'; i++; }
        else o += s[i];
    }
    return o;
}

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");
    lab L;
    common_params params;
    common_init();
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_COMMON)) return 1;
    const char * mode_env = getenv("HL_MODE");
    const std::string mode = mode_env ? mode_env : "text";
    const char * out_env = getenv("HL_OUT");
    if (!out_env) { fprintf(stderr, "set HL_OUT\n"); return 1; }
    const std::string out = out_env;
    llama_backend_init();
    llama_numa_init(params.numa);
    params.cb_eval = cb;
    params.cb_eval_user_data = &L;
    params.warmup = false;
    auto llama_init = common_init_from_params(params);
    auto * model = llama_init->model();
    auto * ctx   = llama_init->context();
    if (!model || !ctx) { fprintf(stderr, "init failed\n"); return 1; }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);
    const bool add_bos = llama_vocab_get_add_bos(vocab);

    writer W;
    W.fh = fopen((out + "/hidden.f32").c_str(), "wb");
    W.fr = fopen((out + "/ref.bin").c_str(), "wb");
    W.fo = fopen((out + "/route.bin").c_str(), "wb");
    W.fg = fopen((out + "/gate.bin").c_str(), "wb");
    if (!W.fh || !W.fr || !W.fo || !W.fg) { fprintf(stderr, "cannot open output files in %s\n", out.c_str()); return 1; }

    if (mode == "text") {
        std::vector<llama_token> all = common_tokenize(ctx, params.prompt, false, true);
        const int max_tok = getenv("HL_MAX_TOKENS") ? atoi(getenv("HL_MAX_TOKENS")) : 12288;
        const int chunk   = getenv("HL_CHUNK") ? atoi(getenv("HL_CHUNK")) : 512;
        if ((int) all.size() > max_tok) all.resize(max_tok);
        int piece_id = 0;
        for (size_t i = 0; i + 16 <= all.size(); i += chunk) {
            std::vector<llama_token> piece;
            if (add_bos) piece.push_back(llama_vocab_bos(vocab));
            for (size_t j = i; j < std::min(all.size(), i + chunk); j++) piece.push_back(all[j]);
            llama_memory_clear(llama_get_memory(ctx), true);
            common_batch b(ctx);
            for (size_t j = 0; j < piece.size(); j++) b.add(piece[j], (llama_pos) j, 0, true);
            L.hidden_rows = 0;
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b.get())) { fprintf(stderr, "decode failed\n"); return 1; }
            const int nt = (int) piece.size();
            if (L.hidden_rows != nt) { fprintf(stderr, "hidden rows %d != tokens %d (ubatch smaller than piece? use -b and -ub >= chunk+1)\n", L.hidden_rows, nt); return 1; }
            // the last position has no next token in the piece; keep it anyway with next = -1
            for (int j = 0; j < nt; j++) {
                const float * lg = llama_get_logits_ith(ctx, j);
                const int32_t next = j + 1 < nt ? piece[j + 1] : -1;
                write_pos(W, L, lg, n_vocab, j, j, nt, next, piece_id, j);
            }
            piece_id++;
            fprintf(stderr, "piece %d done (%lld positions)\n", piece_id, W.n);
        }
    } else if (mode == "gen") {
        const int n_gen = getenv("HL_GEN_TOKENS") ? atoi(getenv("HL_GEN_TOKENS")) : 256;
        std::vector<std::string> prompts;
        { std::string line; std::istringstream in(params.prompt); while (std::getline(in, line)) if (!line.empty() && line[0] != '#') prompts.push_back(unescape(line)); }
        const char * tmpl = llama_model_chat_template(model, nullptr);
        int pid = 0;
        for (const auto & p : prompts) {
            llama_chat_message msg = {"user", p.c_str()};
            std::vector<char> fbuf(p.size() * 2 + 1024);
            int32_t len = llama_chat_apply_template(tmpl, &msg, 1, true, fbuf.data(), (int32_t) fbuf.size());
            if (len > (int32_t) fbuf.size()) { fbuf.resize(len + 1); len = llama_chat_apply_template(tmpl, &msg, 1, true, fbuf.data(), (int32_t) fbuf.size()); }
            if (len < 0) { fprintf(stderr, "chat template failed\n"); return 1; }
            std::string formatted(fbuf.data(), len);
            std::vector<llama_token> toks = common_tokenize(ctx, formatted, true, true);
            llama_memory_clear(llama_get_memory(ctx), true);
            // prompt: route capture only matters for generated positions; the last prompt position predicts the first token
            common_batch b(ctx);
            for (size_t j = 0; j < toks.size(); j++) b.add(toks[j], (llama_pos) j, 0, j + 1 == toks.size());
            L.hidden_rows = 0;
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b.get())) { fprintf(stderr, "decode failed\n"); return 1; }
            llama_pos pos = (llama_pos) toks.size();
            for (int g = 0; g < n_gen; g++) {
                const float * lg = llama_get_logits_ith(ctx, -1);
                int32_t best = 0;
                for (int i = 1; i < n_vocab; i++) if (lg[i] > lg[best]) best = i;
                // routes: for the prompt step the last-layer routes cover only the output row while earlier layers cover all
                // prompt tokens; record routes only for single-token steps (g > 0)
                const int ntok_route = (g == 0) ? -1 : 1;
                write_pos(W, L, lg, n_vocab, L.hidden_rows - 1, ntok_route == 1 ? 0 : -1, ntok_route == 1 ? 1 : 0, best, pid, (int32_t) pos);
                if (llama_vocab_is_eog(vocab, best)) break;
                common_batch nb(ctx);
                nb.add(best, pos, 0, true);
                L.hidden_rows = 0;
                if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, nb.get())) { fprintf(stderr, "decode failed\n"); return 1; }
                pos++;
            }
            pid++;
            fprintf(stderr, "prompt %d done (%lld positions)\n", pid, W.n);
        }
    } else {
        fprintf(stderr, "unknown HL_MODE %s\n", mode.c_str());
        return 1;
    }
    fclose(W.fh); fclose(W.fr); fclose(W.fo); fclose(W.fg);
    printf("HEADLAB_RESULT mode %s positions %lld n_embd %d n_vocab %d layers %d n_used %d n_ff %d topn %d\n",
           mode.c_str(), W.n, L.n_embd, n_vocab, L.n_layer, L.n_used, L.n_ff, TOPN);
    llama_backend_free();
    return 0;
}
