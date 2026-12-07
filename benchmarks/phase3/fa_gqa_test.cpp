// Standalone correctness test for the GQA flash-attention decode kernel (crack-the-cpu, phase 3).
//
// Builds a single-token FLASH_ATTN_EXT graph with an F32 Q and an F16 K/V cache view (llama.cpp
// layout), runs it on the ggml CPU backend, and compares against a float64 reference.
//
// The kernel switch GGML_FA_GQA is read once per process, so the driver runs this same binary
// three times as child processes:
//   stock : GGML_FA_GQA=0
//   new   : default (GQA kernel + valid-range partition)
//   newnv : GGML_FA_GQA_VALID=0 (GQA kernel, stock even partition)
// Each child writes all outputs to a file; the driver regenerates the same inputs (fixed seeds),
// computes the float64 references and compares.
//
// K/V rows of masked positions are filled with NaN: a kernel that reads them produces NaN.
//
// usage: fa_gqa_test.exe [work_dir]          (driver)
//        fa_gqa_test.exe --run <out_file>     (child)

#include "ggml.h"
#include "ggml-cpu.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>
#include <algorithm>

#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#endif

static const int N_KV[]    = { 512, 513, 700, 2048, 2304, 8192 };
static const int RS[]      = { 1, 2, 3, 4, 5, 6, 7, 8 };           // 5 and 7 added after review: the kernel enables them, so they must be tested
static const int DS[]      = { 64, 72, 80, 96, 128, 256 };         // 72, 80, 96 and 256 added after review (tail loops of the value step)
static const int THREADS[] = { 1, 2, 3, 4, 5, 6, 8 };
static const int N_KV_HEADS = 2;

enum mask_kind { MASK_NONE, MASK_CAUSAL_TAIL, MASK_HOLES, MASK_SWA, MASK_ALL_INF, MASK_COUNT };
static const char * MASK_NAME[] = { "none", "causal_tail", "holes", "swa_lead", "all_inf" };

enum variant_kind { VAR_PLAIN, VAR_SINKS, VAR_LARGE, VAR_COUNT };
static const char * VAR_NAME[] = { "plain", "sinks", "large_q" };

struct case_desc {
    int n_kv, R, D, mask, var;
    std::vector<int> threads;
};

static std::vector<case_desc> make_cases() {
    std::vector<case_desc> cs;
    for (int n_kv : N_KV) for (int R : RS) for (int D : DS) {
        for (int m = 0; m < MASK_COUNT; ++m) {
            cs.push_back({ n_kv, R, D, m, VAR_PLAIN, std::vector<int>(std::begin(THREADS), std::end(THREADS)) });
        }
        for (int m : { MASK_CAUSAL_TAIL, MASK_SWA, MASK_ALL_INF }) {
            cs.push_back({ n_kv, R, D, m, VAR_SINKS, { 1, 3, 4, 8 } });
        }
        for (int m : { MASK_NONE, MASK_HOLES }) {
            cs.push_back({ n_kv, R, D, m, VAR_LARGE, { 1, 3, 4, 8 } });
        }
    }
    return cs;
}

struct case_data {
    int n_kv, R, D, nh;
    std::vector<float>       q;      // [nh][D]
    std::vector<ggml_fp16_t> kc;     // [n_kv][N_KV_HEADS*D]  (cache layout)
    std::vector<ggml_fp16_t> vc;
    std::vector<ggml_fp16_t> mask;   // [n_kv], empty = no mask
    std::vector<float>       sinks;  // [nh], empty = no sinks
};

static case_data make_data(const case_desc & c, uint32_t seed) {
    case_data d;
    d.n_kv = c.n_kv; d.R = c.R; d.D = c.D; d.nh = c.R*N_KV_HEADS;
    std::mt19937 gen(seed);
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);

    const float qs = c.var == VAR_LARGE ? 20.0f : 1.0f;
    d.q.resize((size_t) d.nh*d.D);
    for (auto & x : d.q) x = qs*u(gen);

    d.kc.resize((size_t) d.n_kv*N_KV_HEADS*d.D);
    d.vc.resize(d.kc.size());
    for (auto & x : d.kc) x = ggml_fp32_to_fp16(u(gen));
    for (auto & x : d.vc) x = ggml_fp32_to_fp16(u(gen));

    std::vector<float> m(d.n_kv, 0.0f);
    const int n = d.n_kv;
    switch (c.mask) {
        case MASK_NONE: break;
        case MASK_CAUSAL_TAIL: {
            const int n_valid = n == 2304 ? 2049 : n - n/5;
            for (int i = n_valid; i < n; ++i) m[i] = -INFINITY;
        } break;
        case MASK_HOLES: {
            std::uniform_real_distribution<float> u01(0.0f, 1.0f);
            for (int i = 0; i < n; ++i) m[i] = u01(gen) < 0.3f ? -INFINITY : -2.0f*u01(gen);
        } break;
        case MASK_SWA: {
            const int lead = (int)(0.6*n);
            const int tail = n/16;
            for (int i = 0; i < lead; ++i) m[i] = -INFINITY;
            for (int i = n - tail; i < n; ++i) m[i] = -INFINITY;
        } break;
        case MASK_ALL_INF: for (auto & x : m) x = -INFINITY; break;
    }
    if (c.mask != MASK_NONE) {
        d.mask.resize(n);
        for (int i = 0; i < n; ++i) d.mask[i] = ggml_fp32_to_fp16(m[i]);
        // poison masked K/V rows
        const ggml_fp16_t nan16 = 0x7E00;
        for (int i = 0; i < n; ++i) {
            if (m[i] == -INFINITY) {
                for (int j = 0; j < N_KV_HEADS*d.D; ++j) {
                    d.kc[(size_t) i*N_KV_HEADS*d.D + j] = nan16;
                    d.vc[(size_t) i*N_KV_HEADS*d.D + j] = nan16;
                }
            }
        }
    }
    if (c.var == VAR_SINKS) {
        std::uniform_real_distribution<float> us(-10.0f, 10.0f);
        d.sinks.resize(d.nh);
        for (auto & x : d.sinks) x = us(gen);
    }
    return d;
}

// output [nh][D]
static std::vector<float> run_ggml(const case_data & d, int n_threads) {
    const size_t D = d.D, nh = d.nh, n_kv = d.n_kv;
    size_t mem = 0;
    mem += 2*n_kv*N_KV_HEADS*D*sizeof(ggml_fp16_t);
    mem += nh*D*sizeof(float)*2 + n_kv*sizeof(ggml_fp16_t) + nh*sizeof(float);
    mem += 64*1024*1024; // graph, work buffer, overhead
    ggml_init_params ip = { mem, nullptr, false };
    ggml_context * ctx = ggml_init(ip);

    ggml_tensor * kc = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, N_KV_HEADS*D, n_kv);
    ggml_tensor * vc = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, N_KV_HEADS*D, n_kv);
    memcpy(kc->data, d.kc.data(), ggml_nbytes(kc));
    memcpy(vc->data, d.vc.data(), ggml_nbytes(vc));
    ggml_tensor * k = ggml_view_3d(ctx, kc, D, n_kv, N_KV_HEADS, kc->nb[1], D*sizeof(ggml_fp16_t), 0);
    ggml_tensor * v = ggml_view_3d(ctx, vc, D, n_kv, N_KV_HEADS, vc->nb[1], D*sizeof(ggml_fp16_t), 0);

    ggml_tensor * q0 = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, nh, 1);
    memcpy(q0->data, d.q.data(), ggml_nbytes(q0));
    ggml_tensor * q = ggml_permute(ctx, q0, 0, 2, 1, 3); // [D, 1, nh, 1]

    ggml_tensor * m = nullptr;
    if (!d.mask.empty()) {
        m = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n_kv, 1);
        memcpy(m->data, d.mask.data(), ggml_nbytes(m));
    }

    ggml_tensor * out = ggml_flash_attn_ext(ctx, q, k, v, m, 1.0f/sqrtf((float) D), 0.0f, 0.0f);
    if (!d.sinks.empty()) {
        ggml_tensor * s = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, nh);
        memcpy(s->data, d.sinks.data(), ggml_nbytes(s));
        ggml_flash_attn_ext_set_sinks(out, s);
    }
    ggml_prec_set_acc(out, GGML_PREC_F32);

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    const ggml_status st = ggml_graph_compute_with_ctx(ctx, gf, n_threads);
    if (st != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "graph compute failed: %d\n", (int) st);
        exit(1);
    }

    // out: [D, nh, 1, 1] contiguous
    std::vector<float> res(nh*D);
    memcpy(res.data(), out->data, res.size()*sizeof(float));
    ggml_free(ctx);
    return res;
}

// float64 reference; round_q = round Q to F16 first (information only, b13024 does not round Q for F16 K)
static std::vector<double> run_ref(const case_data & d, bool round_q) {
    const int D = d.D, nh = d.nh, n_kv = d.n_kv;
    const double scale = 1.0/sqrt((double) D);
    std::vector<double> res((size_t) nh*D, 0.0);
    std::vector<double> qd(D), s(n_kv), acc(D);
    for (int h = 0; h < nh; ++h) {
        const int g = h/d.R;
        for (int i = 0; i < D; ++i) {
            const float x = d.q[(size_t) h*D + i];
            qd[i] = round_q ? (double) ggml_fp16_to_fp32(ggml_fp32_to_fp16(x)) : (double) x;
        }
        double mx = -INFINITY;
        for (int j = 0; j < n_kv; ++j) {
            const double mv = d.mask.empty() ? 0.0 : (double) ggml_fp16_to_fp32(d.mask[j]);
            if (mv == -INFINITY) { s[j] = -INFINITY; continue; }
            const ggml_fp16_t * kr = &d.kc[((size_t) j*N_KV_HEADS + g)*D];
            double dot = 0.0;
            for (int i = 0; i < D; ++i) dot += qd[i]*(double) ggml_fp16_to_fp32(kr[i]);
            s[j] = dot*scale + mv;
            mx = std::max(mx, s[j]);
        }
        const bool has_sink = !d.sinks.empty();
        const double sink = has_sink ? (double) d.sinks[h] : -INFINITY;
        if (has_sink) mx = std::max(mx, sink);
        if (mx == -INFINITY) continue; // everything masked, no sink: output 0 (same as ggml)
        double den = has_sink ? exp(sink - mx) : 0.0;
        std::fill(acc.begin(), acc.end(), 0.0);
        for (int j = 0; j < n_kv; ++j) {
            if (s[j] == -INFINITY) continue;
            const double p = exp(s[j] - mx);
            den += p;
            const ggml_fp16_t * vr = &d.vc[((size_t) j*N_KV_HEADS + g)*D];
            for (int i = 0; i < D; ++i) acc[i] += p*(double) ggml_fp16_to_fp32(vr[i]);
        }
        for (int i = 0; i < D; ++i) res[(size_t) h*D + i] = acc[i]/den;
    }
    return res;
}

struct err_stats {
    double max_abs = 0.0;
    double nmse    = 0.0; // sum (x - ref)^2 / sum ref^2 (absolute sum of squares if the reference is all zero)
    long   n_bad   = 0;   // NaN or Inf
};

static err_stats compare(const std::vector<float> & x, const std::vector<double> & ref) {
    err_stats e;
    double se = 0.0, sr = 0.0;
    for (size_t i = 0; i < x.size(); ++i) {
        if (!std::isfinite(x[i])) { e.n_bad++; continue; }
        const double d = (double) x[i] - ref[i];
        e.max_abs = std::max(e.max_abs, fabs(d));
        se += d*d;
        sr += ref[i]*ref[i];
    }
    e.nmse = sr > 0.0 ? se/sr : se;
    return e;
}

static void merge(err_stats & a, const err_stats & b) {
    a.max_abs = std::max(a.max_abs, b.max_abs);
    a.nmse    = std::max(a.nmse, b.nmse);
    a.n_bad  += b.n_bad;
}

static uint32_t case_seed(size_t i) { return 0x9E3779B9u ^ (uint32_t)(i*2654435761u); }

static int child_main(const char * out_path) {
    ggml_cpu_init();
    FILE * f = fopen(out_path, "wb");
    if (!f) { fprintf(stderr, "cannot open %s\n", out_path); return 1; }
    const auto cases = make_cases();
    for (size_t ci = 0; ci < cases.size(); ++ci) {
        const case_data d = make_data(cases[ci], case_seed(ci));
        for (int nt : cases[ci].threads) {
            const std::vector<float> r = run_ggml(d, nt);
            fwrite(r.data(), sizeof(float), r.size(), f);
        }
    }
    fclose(f);
    return 0;
}

static bool read_floats(FILE * f, std::vector<float> & v) {
    return fread(v.data(), sizeof(float), v.size(), f) == v.size();
}

int main(int argc, char ** argv) {
    if (argc >= 3 && strcmp(argv[1], "--run") == 0) {
        return child_main(argv[2]);
    }

    const std::string work = argc >= 2 ? argv[1] : ".";
    std::string self = argv[0];
#ifdef _WIN32
    {
        char buf[4096];
        GetModuleFileNameA(NULL, buf, sizeof(buf));
        self = buf;
    }
#endif

    struct run_cfg { const char * name; const char * gqa; const char * valid; };
    const run_cfg runs[] = {
        { "stock", "0", "1" },
        { "new",   "1", "1" },
        { "newnv", "1", "0" },
    };
    std::vector<std::string> files;
    for (const auto & rc : runs) {
        const std::string out = work + "/fa_out_" + rc.name + ".bin";
#ifdef _WIN32
        _putenv_s("GGML_FA_GQA", rc.gqa);
        _putenv_s("GGML_FA_GQA_VALID", rc.valid);
#else
        setenv("GGML_FA_GQA", rc.gqa, 1);
        setenv("GGML_FA_GQA_VALID", rc.valid, 1);
#endif
        const std::string cmd = "\"\"" + self + "\" --run \"" + out + "\"\"";
        printf("running %-5s (GGML_FA_GQA=%s GGML_FA_GQA_VALID=%s) ...\n", rc.name, rc.gqa, rc.valid);
        fflush(stdout);
        const int rcode = system(cmd.c_str());
        if (rcode != 0) { fprintf(stderr, "child %s failed: %d\n", rc.name, rcode); return 1; }
        files.push_back(out);
    }

    FILE * fs[3];
    for (int i = 0; i < 3; ++i) {
        fs[i] = fopen(files[i].c_str(), "rb");
        if (!fs[i]) { fprintf(stderr, "cannot read %s\n", files[i].c_str()); return 1; }
    }

    const auto cases = make_cases();
    const std::string table_path = work + "/fa_gqa_test_table.txt";
    FILE * tf = fopen(table_path.c_str(), "w");
    fprintf(tf, "# per case: max over thread counts. errors vs float64 reference of the same F32 Q / F16 K,V inputs; stk16/new16 = vs a float64 reference with Q rounded to F16 (information only)\n");
    fprintf(tf, "%-8s %-12s %4s %2s %5s | %-10s %-10s | %-10s %-10s | %-10s %-10s | %-10s %-10s | %-10s | bad(s/n/nv)\n",
            "variant", "mask", "D", "R", "n_kv", "stock_abs", "stock_nmse", "new_abs", "new_nmse", "newnv_abs", "newnv_nmse",
            "stk16_abs", "new16_abs", "new-stock");

    err_stats tot_s, tot_n, tot_nv, tot_s32, tot_n32;
    double tot_diff = 0.0;
    double worst_ratio_abs = 0.0, worst_ratio_nmse = 0.0;
    long n_runs = 0;
    bool ok = true;

    for (size_t ci = 0; ci < cases.size(); ++ci) {
        const case_desc & c = cases[ci];
        const case_data d = make_data(c, case_seed(ci));
        // b13024 dots F16 K with F32 Q (vec_dot_type F32), so the main reference uses the F32 Q as is;
        // ref16 (Q rounded to F16 first) is printed only for information
        const std::vector<double> ref32 = run_ref(d, false);
        const std::vector<double> ref16 = run_ref(d, true);
        err_stats cs, cn, cnv, cs32, cn32;
        double cdiff = 0.0;
        for (size_t ti = 0; ti < c.threads.size(); ++ti) {
            std::vector<float> o[3];
            for (int i = 0; i < 3; ++i) {
                o[i].resize((size_t) d.nh*d.D);
                if (!read_floats(fs[i], o[i])) { fprintf(stderr, "short read\n"); return 1; }
            }
            merge(cs,   compare(o[0], ref32));
            merge(cn,   compare(o[1], ref32));
            merge(cnv,  compare(o[2], ref32));
            merge(cs32, compare(o[0], ref16));
            merge(cn32, compare(o[1], ref16));
            for (size_t i = 0; i < o[0].size(); ++i) cdiff = std::max(cdiff, (double) fabsf(o[1][i] - o[0][i]));
            n_runs++;
        }
        fprintf(tf, "%-8s %-12s %4d %2d %5d | %.3e  %.3e  | %.3e  %.3e  | %.3e  %.3e  | %.3e  %.3e  | %.3e  | %ld/%ld/%ld\n",
                VAR_NAME[c.var], MASK_NAME[c.mask], c.D, c.R, c.n_kv,
                cs.max_abs, cs.nmse, cn.max_abs, cn.nmse, cnv.max_abs, cnv.nmse, cs32.max_abs, cn32.max_abs, cdiff,
                cs.n_bad, cn.n_bad, cnv.n_bad);
        merge(tot_s, cs); merge(tot_n, cn); merge(tot_nv, cnv); merge(tot_s32, cs32); merge(tot_n32, cn32);
        tot_diff = std::max(tot_diff, cdiff);
        // accuracy ratio vs stock, ignoring cases where both are at the float32 noise floor
        const double floor_abs = 1e-6, floor_nmse = 1e-12;
        const double ra = std::max(cn.max_abs, cnv.max_abs)/std::max(cs.max_abs, floor_abs);
        const double rn = std::max(cn.nmse, cnv.nmse)/std::max(cs.nmse, floor_nmse);
        worst_ratio_abs  = std::max(worst_ratio_abs, ra);
        worst_ratio_nmse = std::max(worst_ratio_nmse, rn);
        if (cs.n_bad || cn.n_bad || cnv.n_bad) ok = false;
    }
    fclose(tf);
    for (int i = 0; i < 3; ++i) fclose(fs[i]);

    printf("\n%zu input cases, %ld kernel runs per variant (thread counts included)\n", cases.size(), n_runs);
    printf("vs float64 reference (same F32 Q and F16 K/V inputs), worst over all runs:\n");
    printf("  stock : max_abs %.3e  max_nmse %.3e  NaN/Inf %ld\n", tot_s.max_abs,  tot_s.nmse,  tot_s.n_bad);
    printf("  new   : max_abs %.3e  max_nmse %.3e  NaN/Inf %ld\n", tot_n.max_abs,  tot_n.nmse,  tot_n.n_bad);
    printf("  newnv : max_abs %.3e  max_nmse %.3e  NaN/Inf %ld\n", tot_nv.max_abs, tot_nv.nmse, tot_nv.n_bad);
    printf("for information, vs float64 reference with Q rounded to F16:\n");
    printf("  stock : max_abs %.3e  max_nmse %.3e\n", tot_s32.max_abs, tot_s32.nmse);
    printf("  new   : max_abs %.3e  max_nmse %.3e\n", tot_n32.max_abs, tot_n32.nmse);
    printf("max |new - stock| over all outputs: %.3e\n", tot_diff);
    printf("worst per-case ratio (new or newnv) / stock: max_abs %.2f, nmse %.2f (floors 1e-6 / 1e-12)\n", worst_ratio_abs, worst_ratio_nmse);
    printf("per-case table: %s\n", table_path.c_str());

    const bool acc_ok = worst_ratio_abs <= 4.0 && worst_ratio_nmse <= 16.0;
    printf("RESULT: %s (no NaN/Inf: %s, accuracy within 4x abs / 16x nmse of stock: %s)\n",
           ok && acc_ok ? "PASS" : "FAIL", ok ? "yes" : "NO", acc_ok ? "yes" : "NO");
    return ok && acc_ok ? 0 : 2;
}
