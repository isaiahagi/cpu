/*
 * membw.c - sustained memory bandwidth microbenchmark (Windows, x64, AVX2).
 *
 * Measures what the CPU can actually pull from DRAM, to give the H1 ceiling for
 * decode tok/s. It is NOT an inference engine; it only streams memory.
 *
 * Modes (bytes counted in decimal GB, STREAM convention, RFO traffic NOT counted):
 *   read       32-byte AVX2 loads, 8 independent accumulators, result folded to a sink
 *   write_rfo  regular AVX2 stores (hardware also reads each line first: RFO)
 *   write_nt   non-temporal stores (no RFO)
 *   copy       load + regular store; bytes counted = read + written
 *
 * Build (x64 Native Tools prompt):  cl /O2 /arch:AVX2 /nologo membw.c /Fe:membw.exe
 *
 * Usage:
 *   membw --modes read,copy --threads 1,2,4,8,16 --mib 1024 --passes 20 --warmup 3 --out ..\..\results\raw\x.jsonl
 *   membw --modes read --sustain 60 --sustain-threads 8 --mib 1024 --out ...      (per-second timeline)
 *
 * Threads are pinned: one logical CPU per physical core first, SMT siblings after
 * (so threads <= 8 use distinct cores; 9..16 add the SMT siblings).
 */
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <immintrin.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>

#define MAXT 64

typedef struct {
    int id;
    DWORD_PTR cpu_mask;
    char *src, *dst;        /* thread's first byte (pattern 0) or region base (pattern 1) */
    size_t bytes;           /* pattern 0: per-thread partition bytes; pattern 1: total region bytes */
    int pattern, nthreads;  /* 0 = contiguous partitions, 1 = chunk-interleaved over the whole region */
    size_t chunk;           /* pattern 1 chunk bytes (multiple of 256) */
    int mode;               /* 0 read, 1 write_rfo, 2 write_nt, 3 copy */
    int passes;
    SYNCHRONIZATION_BARRIER *bar;
    double *times;          /* written by id 0 only */
    volatile uint64_t sink;
} job_t;

static const char *MODE_NAMES[] = { "read", "write_rfo", "write_nt", "copy" };
static double g_qpf;

static double now_s(void) {
    LARGE_INTEGER c; QueryPerformanceCounter(&c);
    return (double)c.QuadPart / g_qpf;
}

static uint64_t k_read(const char *p, size_t bytes) {
    const __m256i *q = (const __m256i *)p;
    size_t n = bytes / 32;
    __m256i a0 = _mm256_setzero_si256(), a1 = a0, a2 = a0, a3 = a0, a4 = a0, a5 = a0, a6 = a0, a7 = a0;
    for (size_t i = 0; i < n; i += 8) {
        a0 = _mm256_add_epi64(a0, _mm256_load_si256(q + i + 0));
        a1 = _mm256_add_epi64(a1, _mm256_load_si256(q + i + 1));
        a2 = _mm256_add_epi64(a2, _mm256_load_si256(q + i + 2));
        a3 = _mm256_add_epi64(a3, _mm256_load_si256(q + i + 3));
        a4 = _mm256_add_epi64(a4, _mm256_load_si256(q + i + 4));
        a5 = _mm256_add_epi64(a5, _mm256_load_si256(q + i + 5));
        a6 = _mm256_add_epi64(a6, _mm256_load_si256(q + i + 6));
        a7 = _mm256_add_epi64(a7, _mm256_load_si256(q + i + 7));
    }
    a0 = _mm256_add_epi64(_mm256_add_epi64(a0, a1), _mm256_add_epi64(a2, a3));
    a4 = _mm256_add_epi64(_mm256_add_epi64(a4, a5), _mm256_add_epi64(a6, a7));
    a0 = _mm256_add_epi64(a0, a4);
    uint64_t t[4];
    _mm256_storeu_si256((__m256i *)t, a0);
    return t[0] ^ t[1] ^ t[2] ^ t[3];
}

static int g_streams = 1;
/* S concurrent sequential streams per thread (S in {2,4,8}); each stream advances 32 B per step */
static uint64_t k_read_ms(const char *p, size_t bytes, int S) {
    size_t L = (bytes / S) & ~(size_t)255, n = L / 32;
    __m256i a = _mm256_setzero_si256();
    for (size_t i = 0; i < n; i++)
        for (int s = 0; s < S; s++)
            a = _mm256_add_epi64(a, _mm256_load_si256((const __m256i *)(p + (size_t)s * L) + i));
    uint64_t t[4];
    _mm256_storeu_si256((__m256i *)t, a);
    return t[0] ^ t[1] ^ t[2] ^ t[3];
}

static void k_write(char *p, size_t bytes, int nt) {
    __m256i *q = (__m256i *)p;
    size_t n = bytes / 32;
    __m256i v = _mm256_set1_epi64x(0x0123456789abcdefLL);
    if (nt) {
        for (size_t i = 0; i < n; i += 8) {
            _mm256_stream_si256(q + i + 0, v); _mm256_stream_si256(q + i + 1, v);
            _mm256_stream_si256(q + i + 2, v); _mm256_stream_si256(q + i + 3, v);
            _mm256_stream_si256(q + i + 4, v); _mm256_stream_si256(q + i + 5, v);
            _mm256_stream_si256(q + i + 6, v); _mm256_stream_si256(q + i + 7, v);
        }
        _mm_sfence();
    } else {
        for (size_t i = 0; i < n; i += 8) {
            _mm256_store_si256(q + i + 0, v); _mm256_store_si256(q + i + 1, v);
            _mm256_store_si256(q + i + 2, v); _mm256_store_si256(q + i + 3, v);
            _mm256_store_si256(q + i + 4, v); _mm256_store_si256(q + i + 5, v);
            _mm256_store_si256(q + i + 6, v); _mm256_store_si256(q + i + 7, v);
        }
    }
}

static void k_copy(const char *s, char *d, size_t bytes) {
    const __m256i *a = (const __m256i *)s;
    __m256i *b = (__m256i *)d;
    size_t n = bytes / 32;
    for (size_t i = 0; i < n; i += 4) {
        __m256i x0 = _mm256_load_si256(a + i + 0), x1 = _mm256_load_si256(a + i + 1);
        __m256i x2 = _mm256_load_si256(a + i + 2), x3 = _mm256_load_si256(a + i + 3);
        _mm256_store_si256(b + i + 0, x0); _mm256_store_si256(b + i + 1, x1);
        _mm256_store_si256(b + i + 2, x2); _mm256_store_si256(b + i + 3, x3);
    }
}

static void run_kernel(job_t *j, int mode, size_t off, size_t len, uint64_t *acc) {
    switch (mode) {
    case 0: *acc ^= (g_streams > 1) ? k_read_ms(j->src + off, len, g_streams) : k_read(j->src + off, len); break;
    case 1: k_write(j->dst + off, len, 0); break;
    case 2: k_write(j->dst + off, len, 1); break;
    case 3: k_copy(j->src + off, j->dst + off, len); break;
    }
}

static void sweep_ranges(job_t *j, int mode, uint64_t *acc) {
    if (j->pattern == 0) {
        run_kernel(j, mode, 0, j->bytes, acc);
    } else {
        for (size_t off = (size_t)j->id * j->chunk; off + j->chunk <= j->bytes; off += (size_t)j->nthreads * j->chunk)
            run_kernel(j, mode, off, j->chunk, acc);
    }
}

static DWORD WINAPI worker(LPVOID arg) {
    job_t *j = (job_t *)arg;
    SetThreadAffinityMask(GetCurrentThread(), j->cpu_mask);
    uint64_t acc = 0;
    /* first-touch + non-zero fill (same ranges the thread will read later) */
    { uint64_t dummy = 0;
      if (j->src) { char *keep = j->dst; j->dst = j->src; sweep_ranges(j, 1, &dummy); j->dst = keep; }
      if (j->dst) sweep_ranges(j, 1, &dummy); }
    for (int pass = 0; pass < j->passes; pass++) {
        EnterSynchronizationBarrier(j->bar, SYNCHRONIZATION_BARRIER_FLAGS_SPIN_ONLY);
        double t0 = 0;
        if (j->id == 0) t0 = now_s();
        sweep_ranges(j, j->mode, &acc);
        EnterSynchronizationBarrier(j->bar, SYNCHRONIZATION_BARRIER_FLAGS_SPIN_ONLY);
        if (j->id == 0) j->times[pass] = now_s() - t0;
    }
    j->sink = acc;
    return 0;
}

/* ---- topology: one logical CPU per physical core first, then SMT siblings ---- */
static int build_cpu_order(DWORD_PTR *order) {
    DWORD len = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, NULL, &len);
    char *buf = (char *)malloc(len);
    GetLogicalProcessorInformationEx(RelationProcessorCore, (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)buf, &len);
    DWORD_PTR first[MAXT], second[MAXT];
    int nc = 0, ns = 0;
    for (char *p = buf; p < buf + len;) {
        PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX e = (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)p;
        if (e->Relationship == RelationProcessorCore) {
            DWORD_PTR m = e->Processor.GroupMask[0].Mask;
            DWORD_PTR lo = m & (~m + 1);       /* lowest set bit */
            DWORD_PTR rest = m & ~lo;
            if (nc < MAXT) first[nc++] = lo;
            if (rest && ns < MAXT) second[ns++] = rest & (~rest + 1);
        }
        p += e->Size;
    }
    free(buf);
    int n = 0;
    for (int i = 0; i < nc; i++) order[n++] = first[i];
    for (int i = 0; i < ns; i++) order[n++] = second[i];
    return n;
}

typedef struct { double mean, sd, mn, mx; int n; } stats_t;
static stats_t stats(const double *gbps, int n) {
    stats_t s = { 0, 0, 1e30, 0, n };
    for (int i = 0; i < n; i++) { s.mean += gbps[i]; if (gbps[i] < s.mn) s.mn = gbps[i]; if (gbps[i] > s.mx) s.mx = gbps[i]; }
    s.mean /= n;
    for (int i = 0; i < n; i++) s.sd += (gbps[i] - s.mean) * (gbps[i] - s.mean);
    s.sd = n > 1 ? sqrt(s.sd / (n - 1)) : 0;
    return s;
}

/* returns pass times in times[passes]; bytes_moved_per_pass via out param */
static int g_pattern = 0; static size_t g_stagger = 0, g_chunk = 256 * 1024;
static int run_cfg(int mode, int nthreads, size_t total_bytes, int passes, double *times, double *bytes_per_pass,
                   const DWORD_PTR *order, int ncpu) {
    if (nthreads > ncpu) return -1;
    size_t part = (total_bytes / nthreads) & ~(size_t)255;
    if (g_pattern == 1) { size_t unit = g_chunk * (size_t)nthreads; part = (total_bytes / unit) * g_chunk; }
    if (part < 256) return -2;
    int need_src = (mode == 0 || mode == 3), need_dst = (mode != 0);
    char *src = NULL, *dst = NULL;
    size_t alloc = part * nthreads + (size_t)nthreads * g_stagger + 4096;
    if (need_src) src = (char *)VirtualAlloc(NULL, alloc, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    if (need_dst) dst = (char *)VirtualAlloc(NULL, alloc, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    if ((need_src && !src) || (need_dst && !dst)) { fprintf(stderr, "alloc failed\n"); return -3; }
    SYNCHRONIZATION_BARRIER bar;
    InitializeSynchronizationBarrier(&bar, nthreads, -1);
    job_t jobs[MAXT]; HANDLE th[MAXT];
    for (int i = 0; i < nthreads; i++) {
        jobs[i] = (job_t){ 0 };
        jobs[i].id = i; jobs[i].cpu_mask = order[i];
        if (g_pattern == 0) {
            size_t off = part * i + (size_t)i * g_stagger;
            jobs[i].src = src ? src + off : NULL;
            jobs[i].dst = dst ? dst + off : NULL;
            jobs[i].bytes = part;
        } else {
            jobs[i].src = src; jobs[i].dst = dst; jobs[i].bytes = part * nthreads;
        }
        jobs[i].pattern = g_pattern; jobs[i].nthreads = nthreads; jobs[i].chunk = g_chunk;
        jobs[i].mode = mode; jobs[i].passes = passes;
        jobs[i].bar = &bar; jobs[i].times = times;
        th[i] = CreateThread(NULL, 0, worker, &jobs[i], 0, NULL);
    }
    WaitForMultipleObjects(nthreads, th, TRUE, INFINITE);
    for (int i = 0; i < nthreads; i++) CloseHandle(th[i]);
    if (src) VirtualFree(src, 0, MEM_RELEASE);
    if (dst) VirtualFree(dst, 0, MEM_RELEASE);
    *bytes_per_pass = (double)part * nthreads * (mode == 3 ? 2.0 : 1.0);
    (void)0;
    return 0;
}

static char *dup_token(const char *s, size_t n) { char *r = (char *)malloc(n + 1); memcpy(r, s, n); r[n] = 0; return r; }
static int parse_int_list(const char *s, int *out, int max) {
    int n = 0; const char *p = s;
    while (*p && n < max) { out[n++] = atoi(p); while (*p && *p != ',') p++; if (*p == ',') p++; }
    return n;
}
static int mode_from_name(const char *s, size_t n) {
    for (int i = 0; i < 4; i++) if (strlen(MODE_NAMES[i]) == n && strncmp(MODE_NAMES[i], s, n) == 0) return i;
    return -1;
}

int main(int argc, char **argv) {
    LARGE_INTEGER f; QueryPerformanceFrequency(&f); g_qpf = (double)f.QuadPart;
    SetPriorityClass(GetCurrentProcess(), HIGH_PRIORITY_CLASS);
    const char *modes_s = "read", *threads_s = "1,2,4,8", *out_path = NULL;
    int mib = 1024, passes = 20, warmup = 3, sustain = 0, sustain_threads = 8;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--modes") && i + 1 < argc) modes_s = argv[++i];
        else if (!strcmp(argv[i], "--threads") && i + 1 < argc) threads_s = argv[++i];
        else if (!strcmp(argv[i], "--mib") && i + 1 < argc) mib = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--passes") && i + 1 < argc) passes = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--warmup") && i + 1 < argc) warmup = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--out") && i + 1 < argc) out_path = argv[++i];
        else if (!strcmp(argv[i], "--streams") && i + 1 < argc) g_streams = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--pattern") && i + 1 < argc) g_pattern = !strcmp(argv[++i], "interleave");
        else if (!strcmp(argv[i], "--stagger") && i + 1 < argc) g_stagger = (size_t)atoll(argv[++i]);
        else if (!strcmp(argv[i], "--chunk-kib") && i + 1 < argc) g_chunk = (size_t)atoll(argv[++i]) * 1024;
        else if (!strcmp(argv[i], "--sustain") && i + 1 < argc) sustain = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--sustain-threads") && i + 1 < argc) sustain_threads = atoi(argv[++i]);
        else { fprintf(stderr, "unknown arg %s\n", argv[i]); return 2; }
    }
    DWORD_PTR order[MAXT]; int ncpu = build_cpu_order(order);
    FILE *out = out_path ? fopen(out_path, "a") : NULL;
    SYSTEMTIME st; GetSystemTime(&st);
    char date[64]; snprintf(date, sizeof date, "%04d-%02d-%02dT%02d:%02d:%02dZ", st.wYear, st.wMonth, st.wDay, st.wHour, st.wMinute, st.wSecond);
    fprintf(stderr, "logical CPUs usable: %d, buffer %d MiB, passes %d (+%d warmup)\n", ncpu, mib, passes, warmup);

    int tl[MAXT]; int ntl = parse_int_list(threads_s, tl, MAXT);
    /* mode list */
    int ml[4]; int nml = 0;
    for (const char *p = modes_s; *p;) {
        const char *e = p; while (*e && *e != ',') e++;
        int m = mode_from_name(p, (size_t)(e - p));
        if (m < 0) { fprintf(stderr, "bad mode\n"); return 2; }
        ml[nml++] = m; p = *e ? e + 1 : e;
    }
    size_t total = (size_t)mib * 1024 * 1024;
    double *times = (double *)malloc(sizeof(double) * (size_t)(passes + warmup + (sustain ? sustain * 200 : 0) + 8));

    if (!sustain) {
        for (int mi = 0; mi < nml; mi++) for (int ti = 0; ti < ntl; ti++) {
            int nt = tl[ti], mode = ml[mi];
            double bpp;
            int rc = run_cfg(mode, nt, total, passes + warmup, times, &bpp, order, ncpu);
            if (rc) { fprintf(stderr, "skip mode=%s threads=%d rc=%d\n", MODE_NAMES[mode], nt, rc); continue; }
            double g[4096]; int n = 0;
            for (int p = warmup; p < passes + warmup && n < 4096; p++) g[n++] = bpp / times[p] / 1e9;
            stats_t s = stats(g, n);
            char line[512];
            snprintf(line, sizeof line,
                "{\"date\":\"%s\",\"tool\":\"membw\",\"pattern\":\"%s\",\"stagger\":%d,\"streams\":%d,\"mode\":\"%s\",\"threads\":%d,\"buf_mib\":%d,\"passes\":%d,"
                "\"gbps_mean\":%.2f,\"gbps_sd\":%.2f,\"gbps_min\":%.2f,\"gbps_max\":%.2f}",
                date, g_pattern ? "interleave" : "partition", (int)g_stagger, g_streams, MODE_NAMES[mode], nt, mib, n, s.mean, s.sd, s.mn, s.mx);
            printf("%s\n", line); fflush(stdout);
            if (out) { fprintf(out, "%s\n", line); fflush(out); }
        }
    } else {
        int mode = ml[0], nt = sustain_threads;
        /* calibrate pass time, then size a run of ~`sustain` seconds */
        double bpp; double cal[16];
        if (run_cfg(mode, nt, total, 8, cal, &bpp, order, ncpu)) { fprintf(stderr, "calibration failed\n"); return 1; }
        double tp = 0; for (int i = 3; i < 8; i++) tp += cal[i]; tp /= 5;
        int np = (int)(sustain / tp) + 1;
        free(times); times = (double *)malloc(sizeof(double) * (size_t)np);
        if (run_cfg(mode, nt, total, np, times, &bpp, order, ncpu)) { fprintf(stderr, "sustain run failed\n"); return 1; }
        double acc_t = 0, acc_b = 0; int sec = 1;
        for (int p = 0; p < np; p++) {
            acc_t += times[p]; acc_b += bpp;
            if (acc_t >= 1.0) {
                char line[400];
                snprintf(line, sizeof line,
                    "{\"date\":\"%s\",\"tool\":\"membw-sustain\",\"mode\":\"%s\",\"threads\":%d,\"buf_mib\":%d,\"t_s\":%d,\"gbps\":%.2f}",
                    date, MODE_NAMES[mode], nt, mib, sec++, acc_b / acc_t / 1e9);
                printf("%s\n", line);
                if (out) fprintf(out, "%s\n", line);
                acc_t = 0; acc_b = 0;
            }
        }
        if (out) fflush(out);
    }
    if (out) fclose(out);
    return 0;
}
