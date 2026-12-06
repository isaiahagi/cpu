"""Creates the instrumented source tree and the stored patch.

  tools/src/llama.cpp-b13024          pristine (verified archive, never edited)
  tools/src/llama.cpp-b13024-opprof   copy of pristine + local timing patch in ggml/src/ggml-cpu/ggml-cpu.c
  patches/ggml-cpu-opprof.patch       unified diff (pristine -> opprof); this file is the reproducible artifact

The patch only measures: per-thread compute time and barrier-wait time per op bucket, bytes touched by matmul/attention nodes,
and graph time, for decode graphs (n_tokens == 1) and others. Enabled at run time with GGML_CPU_OPPROF=1
(GGML_CPU_OPPROF_OUT=<file> to append JSON; default stderr). With the variable unset the patched binary does not time anything.
This is a local measurement patch; it is not intended for upstream contribution.
"""
import os, shutil, subprocess, sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SRC = os.path.join(ROOT, "tools", "src")
PRISTINE = os.path.join(SRC, "llama.cpp-b13024")
PATCHED = os.path.join(SRC, "llama.cpp-b13024-opprof")
REL = os.path.join("ggml", "src", "ggml-cpu", "ggml-cpu.c")

if os.path.exists(PATCHED):
    shutil.rmtree(PATCHED)
shutil.copytree(PRISTINE, PATCHED)
path = os.path.join(PATCHED, REL)
s = open(path, encoding="utf-8", newline="").read()
nl = "\r\n" if "\r\n" in s else "\n"
s = s.replace("\r\n", "\n")

BLOCK = r'''// ---------------------------------------------------------------------------------------------
// crack-the-cpu: local per-op CPU timing patch (measurement only; no change to computation).
// Enable with GGML_CPU_OPPROF=1; optional GGML_CPU_OPPROF_OUT=<file> (appended JSON line at exit, default stderr).
// Buckets: one per ggml op, plus refinements of MUL_MAT: KQ / KQV (src0 is a view of the KV cache),
// weight matmuls split into attn / ffn / output / other by tensor name.
// Time per node = [end of previous node's barrier, end of this node's compute); wait = this node's barrier.
// Phases: 0 = decode graphs (first matmul has 1 token), 1 = everything else (prefill, batched).
// ---------------------------------------------------------------------------------------------
#define OPPROF_MAX_THREADS 64
#define OPPROF_B_KQ       (GGML_OP_COUNT + 0)
#define OPPROF_B_KQV      (GGML_OP_COUNT + 1)
#define OPPROF_B_W_ATTN   (GGML_OP_COUNT + 2)
#define OPPROF_B_W_FFN    (GGML_OP_COUNT + 3)
#define OPPROF_B_W_OUT    (GGML_OP_COUNT + 4)
#define OPPROF_B_W_OTHER  (GGML_OP_COUNT + 5)
#define OPPROF_NB         (GGML_OP_COUNT + 8)

struct opprof_cell { uint64_t comp, wait, calls, bytes; };
struct opprof_thread {
    struct opprof_cell c[2][OPPROF_NB];
    uint64_t graph_ticks[2], graphs[2];
    uint64_t seq[2];   // graphs seen per phase (used to skip warm-up graphs)
};
static struct opprof_thread g_opprof_th[OPPROF_MAX_THREADS];
static int      g_opprof_on   = -1;
static int      g_opprof_skip_decode = 0;   // GGML_CPU_OPPROF_SKIP_DECODE=N ignores the first N decode graphs (llama-bench warm-up = 1)
static uint64_t g_opprof_freq = 1000000000ull;

static inline uint64_t opprof_now(void) {
#if defined(_WIN32)
    LARGE_INTEGER c; QueryPerformanceCounter(&c); return (uint64_t) c.QuadPart;
#else
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return (uint64_t) ts.tv_sec * 1000000000ull + (uint64_t) ts.tv_nsec;
#endif
}

static const char * opprof_bucket_name(int b) {
    switch (b - GGML_OP_COUNT) {
        case 0: return "MUL_MAT_KQ(kv-cache K)";
        case 1: return "MUL_MAT_KQV(kv-cache V)";
        case 2: return "MUL_MAT_weights_attn";
        case 3: return "MUL_MAT_weights_ffn";
        case 4: return "MUL_MAT_weights_output";
        case 5: return "MUL_MAT_weights_other";
        default: break;
    }
    return b < GGML_OP_COUNT ? ggml_op_name((enum ggml_op) b) : "unused";
}

static void opprof_dump(void) {
    static int done = 0;
    if (done) { return; }
    done = 1;
    const char * outp = getenv("GGML_CPU_OPPROF_OUT");
    FILE * f = outp && outp[0] ? fopen(outp, "a") : stderr;
    if (!f) { f = stderr; }
    int nth = 0;
    for (int t = 0; t < OPPROF_MAX_THREADS; t++) {
        for (int p = 0; p < 2; p++) { if (g_opprof_th[t].graphs[p] || g_opprof_th[t].c[p][0].calls) { nth = t + 1; } }
        for (int p = 0; p < 2; p++) for (int b = 0; b < OPPROF_NB; b++) { if (g_opprof_th[t].c[p][b].calls) { nth = t + 1; } }
    }
    const double k = 1e9 / (double) g_opprof_freq;
    fprintf(f, "{\"opprof\":1,\"n_threads\":%d,\"phases\":[", nth);
    for (int p = 0; p < 2; p++) {
        fprintf(f, "%s{\"phase\":\"%s\",\"graphs\":%llu,\"graph_ns_thread0\":%.0f,\"buckets\":[", p ? "," : "", p ? "other" : "decode",
                (unsigned long long) g_opprof_th[0].graphs[p], (double) g_opprof_th[0].graph_ticks[p] * k);
        int first = 1;
        for (int b = 0; b < OPPROF_NB; b++) {
            uint64_t calls = g_opprof_th[0].c[p][b].calls;
            if (!calls) { continue; }
            double cs = 0, cmx = 0, cmn = 1e300, ws = 0, wmx = 0; int n = 0;
            for (int t = 0; t < nth; t++) {
                const struct opprof_cell * c = &g_opprof_th[t].c[p][b];
                if (!c->calls) { continue; }
                const double cc = (double) c->comp * k, ww = (double) c->wait * k;
                cs += cc; ws += ww; n++;
                if (cc > cmx) { cmx = cc; } if (cc < cmn) { cmn = cc; } if (ww > wmx) { wmx = ww; }
            }
            fprintf(f, "%s{\"name\":\"%s\",\"calls\":%llu,\"threads_seen\":%d,\"comp_ns_mean\":%.0f,\"comp_ns_max\":%.0f,\"comp_ns_min\":%.0f,"
                       "\"wait_ns_mean\":%.0f,\"wait_ns_max\":%.0f,\"bytes_thread0\":%llu}",
                    first ? "" : ",", opprof_bucket_name(b), (unsigned long long) calls, n, cs / n, cmx, cmn, ws / n, wmx,
                    (unsigned long long) g_opprof_th[0].c[p][b].bytes);
            first = 0;
        }
        fprintf(f, "]}");
    }
    fprintf(f, "]}\n");
    if (f != stderr) { fclose(f); }
}

static int opprof_enabled(void) {
    int v = g_opprof_on;
    if (v < 0) {
        const char * e = getenv("GGML_CPU_OPPROF");
        v = (e && e[0] && e[0] != '0') ? 1 : 0;
        if (v) {
#if defined(_WIN32)
            LARGE_INTEGER fr; QueryPerformanceFrequency(&fr); g_opprof_freq = (uint64_t) fr.QuadPart;
#endif
            { const char * sk = getenv("GGML_CPU_OPPROF_SKIP_DECODE"); g_opprof_skip_decode = sk ? atoi(sk) : 0; }
            atexit(opprof_dump);
        }
        g_opprof_on = v;
    }
    return v;
}

static int opprof_phase(const struct ggml_cgraph * g) {
    for (int i = 0; i < g->n_nodes; i++) {
        const struct ggml_tensor * n = g->nodes[i];
        if (n->op == GGML_OP_MUL_MAT && n->src[1]) { return n->src[1]->ne[1] == 1 ? 0 : 1; }
    }
    return 1;
}

static int opprof_bucket(const struct ggml_tensor * node, uint64_t * bytes) {
    *bytes = 0;
    switch (node->op) {
        case GGML_OP_MUL_MAT: {
            const struct ggml_tensor * s0 = node->src[0];
            const struct ggml_tensor * root = s0->view_src ? s0->view_src : s0;
            *bytes = (uint64_t) ggml_nbytes(s0);
            if (strncmp(root->name, "cache_", 6) == 0 && !strstr(root->name, "rot")) {
                return strstr(root->name, "_k_l") ? OPPROF_B_KQ : OPPROF_B_KQV;
            }
            if (strstr(s0->name, "attn"))   { return OPPROF_B_W_ATTN; }
            if (strstr(s0->name, "ffn"))    { return OPPROF_B_W_FFN; }
            if (strstr(s0->name, "output")) { return OPPROF_B_W_OUT; }
            return OPPROF_B_W_OTHER;
        }
        case GGML_OP_MUL_MAT_ID: {
            const struct ggml_tensor * s0 = node->src[0];
            const struct ggml_tensor * ids = node->src[2];
            if (s0 && ids && s0->ne[2] > 0) {
                *bytes = (uint64_t) ggml_nbytes(s0) / (uint64_t) s0->ne[2] * (uint64_t) (ids->ne[0] * ids->ne[1]);
            }
            return GGML_OP_MUL_MAT_ID;
        }
        case GGML_OP_FLASH_ATTN_EXT:
            if (node->src[1] && node->src[2]) { *bytes = (uint64_t) (ggml_nbytes(node->src[1]) + ggml_nbytes(node->src[2])); }
            return GGML_OP_FLASH_ATTN_EXT;
        default:
            return (int) node->op;
    }
}

'''

def rep(old, new, count=1):
    global s
    assert s.count(old) == count, (old[:60], s.count(old))
    s = s.replace(old, new)

rep("static thread_ret_t ggml_graph_compute_thread(void * data) {", BLOCK + "static thread_ret_t ggml_graph_compute_thread(void * data) {")

rep("""    for (int node_n = 0; node_n < cgraph->n_nodes && atomic_load_explicit(&tp->abort, memory_order_relaxed) != node_n; node_n++) {
        struct ggml_tensor * node = cgraph->nodes[node_n];
""", """    int opp = opprof_enabled();
    int opp_phase = 0; uint64_t opp_prev = 0, opp_g0 = 0;
    if (opp) {
        opp_phase = opprof_phase(cgraph);
        if (opp_phase == 0 && ++g_opprof_th[state->ith & (OPPROF_MAX_THREADS - 1)].seq[0] <= (uint64_t) g_opprof_skip_decode) { opp = 0; }
    }
    if (opp) { opp_g0 = opprof_now(); opp_prev = opp_g0; }

    for (int node_n = 0; node_n < cgraph->n_nodes && atomic_load_explicit(&tp->abort, memory_order_relaxed) != node_n; node_n++) {
        struct ggml_tensor * node = cgraph->nodes[node_n];
""")

rep("""        // TODO: move fused-op detection into ggml_graph_plan so fusion decisions are made once at planning time
        // Try fused ops, fall back to normal compute
        const int n_fused = ggml_cpu_try_fuse_ops(cgraph, node_n, &params, cplan);
        if (n_fused > 0) {
            node_n += n_fused;
        } else {
            ggml_compute_forward(&params, node);
        }
""", """        int opp_b = 0; uint64_t opp_bytes = 0;
        if (opp) { opp_b = opprof_bucket(node, &opp_bytes); }

        // TODO: move fused-op detection into ggml_graph_plan so fusion decisions are made once at planning time
        // Try fused ops, fall back to normal compute
        const int n_fused = ggml_cpu_try_fuse_ops(cgraph, node_n, &params, cplan);
        if (n_fused > 0) {
            node_n += n_fused;
        } else {
            ggml_compute_forward(&params, node);
        }
        const uint64_t opp_t1 = opp ? opprof_now() : 0;
""")

rep("""        if (node_n + 1 < cgraph->n_nodes) {
            ggml_barrier(state->threadpool);
        }
    }
""", """        if (node_n + 1 < cgraph->n_nodes) {
            ggml_barrier(state->threadpool);
        }

        if (opp) {
            const uint64_t opp_t2 = opprof_now();
            struct opprof_cell * oc = &g_opprof_th[state->ith & (OPPROF_MAX_THREADS - 1)].c[opp_phase][opp_b];
            oc->comp += opp_t1 - opp_prev; oc->wait += opp_t2 - opp_t1; oc->calls++;
            if (state->ith == 0) { oc->bytes += opp_bytes; }
            opp_prev = opp_t2;
        }
    }
""")

rep("""    ggml_barrier(state->threadpool);

#ifdef GGML_USE_CPU_RISCV64_SPACEMIT
    ggml_backend_cpu_riscv64_spacemit_clear_numa_thread_affinity_threaded(state->ith);
#endif
""", """    ggml_barrier(state->threadpool);

    if (opp && state->ith == 0) {
        g_opprof_th[0].graph_ticks[opp_phase] += opprof_now() - opp_g0;
        g_opprof_th[0].graphs[opp_phase]++;
    }

#ifdef GGML_USE_CPU_RISCV64_SPACEMIT
    ggml_backend_cpu_riscv64_spacemit_clear_numa_thread_affinity_threaded(state->ith);
#endif
""")

rep("""enum ggml_status ggml_graph_compute(struct ggml_cgraph * cgraph, struct ggml_cplan * cplan) {
    ggml_cpu_init();
""", """enum ggml_status ggml_graph_compute(struct ggml_cgraph * cgraph, struct ggml_cplan * cplan) {
    ggml_cpu_init();
    opprof_enabled();
""")

open(path, "w", encoding="utf-8", newline="").write(s.replace("\n", nl))

# stored patch (pristine -> patched), unified diff with forward-slash relative paths
os.makedirs(os.path.join(ROOT, "patches"), exist_ok=True)
out = subprocess.run(["git", "diff", "--no-index", "--no-color", "--src-prefix=a/", "--dst-prefix=b/",
                      "llama.cpp-b13024/" + REL.replace("\\", "/"), "llama.cpp-b13024-opprof/" + REL.replace("\\", "/")],
                     capture_output=True, text=True, encoding="utf-8", cwd=SRC).stdout
open(os.path.join(ROOT, "patches", "ggml-cpu-opprof.patch"), "w", encoding="utf-8", newline="\n").write(out)
print("patched tree ready;", len(out.splitlines()), "diff lines")
