"""Decode/prefill speed + RAM benchmark driver around llama.cpp's llama-bench.

For one model it runs:
  stage "sweep": token-generation (tg) at thread counts --threads, depth 0, -r reps
  stage "main" : pp512 + tg128 at depths --depths for each thread count in --main-threads
and samples the process' PeakWorkingSetSize / PrivateUsage while it runs.

Raw llama-bench JSON is written to results/raw/speed_<name>_<stage>.json (one record per config),
and one summary row per config is appended to results/summary.csv.

Stdlib only (ctypes for memory counters). Windows only.
"""
import argparse, csv, ctypes, ctypes.wintypes as wt, datetime, json, os, subprocess, sys, time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


class PMC(ctypes.Structure):
    _fields_ = [("cb", wt.DWORD), ("PageFaultCount", wt.DWORD), ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t), ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t), ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t), ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t), ("PrivateUsage", ctypes.c_size_t)]


def mem_counters(pid: int):
    k32 = ctypes.windll.kernel32
    psapi = ctypes.windll.psapi
    h = k32.OpenProcess(0x1000 | 0x0400, False, pid)  # QUERY_LIMITED_INFORMATION | QUERY_INFORMATION
    if not h:
        return None
    try:
        c = PMC(); c.cb = ctypes.sizeof(c)
        if psapi.GetProcessMemoryInfo(h, ctypes.byref(c), c.cb):
            return c
    finally:
        k32.CloseHandle(h)
    return None


def run_bench(cmd, log):
    # stdout/stderr go to temp files: piping them without draining deadlocks once the OS pipe fills
    import tempfile
    with tempfile.TemporaryFile("w+", encoding="utf-8") as fo, tempfile.TemporaryFile("w+", encoding="utf-8") as fe:
        p = subprocess.Popen(cmd, stdout=fo, stderr=fe, text=True)
        peak_ws = peak_priv = 0
        while p.poll() is None:
            c = mem_counters(p.pid)
            if c:
                peak_ws = max(peak_ws, c.PeakWorkingSetSize)
                peak_priv = max(peak_priv, c.PrivateUsage)
            time.sleep(0.1)
        fo.seek(0); fe.seek(0)
        out, err = fo.read(), fe.read()
    if p.returncode != 0:
        raise RuntimeError(f"llama-bench failed rc={p.returncode}\n{err[-2000:]}")
    log.write(err)
    recs = json.loads(out)
    return recs, peak_ws, peak_priv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine-dir", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--stages", default="sweep,main")
    ap.add_argument("--threads", default="1,2,3,4,5,6,8,12,16")
    ap.add_argument("--main-threads", default="")  # comma list; default = best tg thread + 8
    ap.add_argument("--depths", default="0,2048")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--extra", default="")  # extra llama-bench args, e.g. "--no-mmap"
    a = ap.parse_args()

    bench = os.path.join(a.engine_dir, "llama-bench.exe")
    ver = subprocess.run([bench, "--version"], capture_output=True, text=True)
    version = (ver.stdout + ver.stderr).strip().splitlines()[-1:] or ["?"]
    raw_dir = os.path.join(ROOT, "results", "raw"); os.makedirs(raw_dir, exist_ok=True)
    summ_path = os.path.join(ROOT, "results", "summary.csv")
    cols = ["date", "runtime", "version", "model", "model_gb", "stage", "test", "threads", "depth", "reps",
            "tps_mean", "tps_sd", "peak_ws_mb", "peak_private_mb", "extra"]
    new = not os.path.exists(summ_path)
    sf = open(summ_path, "a", newline="", encoding="utf-8"); w = csv.writer(sf)
    if new:
        w.writerow(cols)
    model_gb = round(os.path.getsize(a.model) / 1e9, 3)
    log = open(os.path.join(raw_dir, f"speed_{a.name}_stderr.log"), "a", encoding="utf-8")
    best_threads = None

    def record(stage, recs, pws, ppr):
        nonlocal best_threads
        raw = os.path.join(raw_dir, f"speed_{a.name}_{stage}.jsonl")
        with open(raw, "a", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(r) + "\n")
        for r in recs:
            test = f"pp{r['n_prompt']}" if r["n_gen"] == 0 else f"tg{r['n_gen']}"
            depth = r.get("n_depth", 0)
            w.writerow([datetime.datetime.now().isoformat(timespec="seconds"), "llama.cpp", " ".join(version), a.name, model_gb,
                        stage, test, r["n_threads"], depth, len(r.get("samples_ts", [])), round(r["avg_ts"], 3),
                        round(r["stddev_ts"], 3), round(pws / 1048576), round(ppr / 1048576), a.extra])
        sf.flush()

    stages = a.stages.split(",")
    if "sweep" in stages:
        cmd = [bench, "-m", a.model, "-p", "0", "-n", "64", "-t", a.threads, "-r", str(a.reps), "-o", "json"] + a.extra.split()
        print("SWEEP", " ".join(cmd), flush=True)
        recs, pws, ppr = run_bench(cmd, log)
        record("sweep", recs, pws, ppr)
        best = max(recs, key=lambda r: r["avg_ts"])
        best_threads = best["n_threads"]
        print(f"best tg64 threads={best_threads}  {best['avg_ts']:.2f} +/- {best['stddev_ts']:.2f} tok/s; peak WS {pws/1048576:.0f} MiB")
    if "main" in stages:
        mt = a.main_threads or ",".join(sorted({str(best_threads or 3), "8"}, key=int))
        for t in mt.split(","):
            # ONE depth per llama-bench invocation: with "-d 0,2048" in a single call the depth-0 tg numbers
            # were lower and noisier (observed on SmallThinker: 45-54 vs steady 61 tok/s standalone).
            for d in a.depths.split(","):
                cmd = [bench, "-m", a.model, "-p", "512", "-n", "128", "-d", d, "-t", t, "-r", str(a.reps), "-o", "json"] + a.extra.split()
                print("MAIN", " ".join(cmd), flush=True)
                recs, pws, ppr = run_bench(cmd, log)
                record("main", recs, pws, ppr)
                for r in recs:
                    print(f"  t={r['n_threads']} depth={r.get('n_depth',0)} {'pp'+str(r['n_prompt']) if r['n_gen']==0 else 'tg'+str(r['n_gen'])}: {r['avg_ts']:.2f} +/- {r['stddev_ts']:.2f}")
    sf.close()


if __name__ == "__main__":
    main()
