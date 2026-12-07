"""session2 experiment: the gap between llama-bench speed and real-text speed (SmallThinker-4B-A0.6B, official b13024).

Every launch is a fresh program run. Blocked, randomized order (seed below); one throwaway warm-up launch per program at the start
of every block. Comparisons are declared here BEFORE the run (see COMPARE). Unit: generated tokens per second.
Cells:
  bench_d0     llama-bench -p 0 -n 128 -r 3                (the README number: random tokens, no sampling, empty chat)
  bench_d128   llama-bench -p 0 -n 128 -r 3 -d 128         (same, started at depth 128 so the mean depth matches the real runs)
  cli_greedy   llama-completion, real chat prompt (template applied, about 60 tokens), 256 tokens, --temp 0
  cli_sample   the same with llama.cpp's default sampler chain (top-k 40, top-p 0.95, min-p 0.05, temp 0.8), seed 42
  cli_nommap   cli_greedy with --no-mmap (tests whether first-touch page faults of memory-mapped weights cost speed)
  server_warm  llama-server -np 1, one warm-up request, then 3 requests of 256 tokens (greedy); value = median of the 3
  pr_bench_d0, pr_cli_greedy, pr_cli_sample: the same three measurements with the pruned output head (65,536 rows, session2/exp_prune):
               patched program session2/build/pruned/bin, model session2/models_prune/st-prune2-65536.gguf (added 01:15, before the run)
For the llama-completion cells the value is the "eval time" rate (decode only); the "sampling time" per token is kept too, and an
end-to-end rate = tokens / (eval + sampling time) is reported.
usage: gap_ab.py run | report RUN_ID | plan
Writes session2/exp_gap/launches.jsonl and session2/exp_gap/report_<RUN_ID>.md.
"""
import datetime, json, os, random, re, statistics as st, subprocess, sys, time, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "benchmarks", "phase2"))
import stats_helpers as sh  # read-only use of the project's statistics helpers

BIN = os.path.join(ROOT, "tools", "llama.cpp-b13024")
MODEL = os.path.join(ROOT, "models", "SmallThinker-4B-A0.6B-Instruct.Q4_0.gguf")
THREADS = 4
BLOCKS = int(os.environ.get("GAP_BLOCKS", "5"))
SEED = 2026120701
NGEN = 256
PORT = 8093
OUT = os.path.join(HERE, "launches.jsonl")
USER = ("Write an essay of about 600 words about how a computer stores data in memory and reads it back, "
        "with a short introduction, three sections with headings, and a conclusion.")
SYSTEM = "You are SmallThinker. You are a helpful assistant."
PROMPT = f"<|im_start|>system\n{SYSTEM}<|im_end|>\n<|im_start|>user\n{USER}<|im_end|>\n<|im_start|>assistant\n"
PROMPT_FILE = os.path.join(HERE, "prompt.txt")
CELLS = ["bench_d0", "bench_d128", "cli_greedy", "cli_sample", "cli_nommap", "server_warm", "pr_bench_d0", "pr_cli_greedy", "pr_cli_sample"]
COMPARE = [("bench_d0", "cli_greedy"), ("bench_d128", "cli_greedy"), ("cli_greedy", "cli_sample"),
           ("cli_greedy", "cli_nommap"), ("cli_greedy", "server_warm"), ("bench_d0", "bench_d128"),
           ("bench_d0", "pr_bench_d0"), ("cli_greedy", "pr_cli_greedy"), ("cli_sample", "pr_cli_sample"), ("pr_bench_d0", "pr_cli_greedy")]
PR_BIN = os.path.join(ROOT, "session2", "build", "pruned", "bin")
PR_MODEL = os.path.join(ROOT, "session2", "models_prune", "st-prune2-65536.gguf")


def cpu_load():
    try:
        r = subprocess.run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).LoadPercentage"],
                           capture_output=True, text=True, timeout=20)
        return float(r.stdout.strip().splitlines()[0])
    except Exception:
        return None


def run_bench(depth, reps, pruned=False):
    cmd = [os.path.join(PR_BIN if pruned else BIN, "llama-bench.exe"), "-m", PR_MODEL if pruned else MODEL, "-p", "0", "-n", "128", "-r", str(reps), "-t", str(THREADS), "-o", "json"]
    if depth:
        cmd += ["-d", str(depth)]
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    j = json.loads(r.stdout[r.stdout.index("["):])[0]
    return {"samples": j["samples_ts"], "value": st.median(j["samples_ts"]), "cmd": cmd[1:]}


EVAL_RE = re.compile(r"eval time =\s*([\d.]+) ms /\s*(\d+) (?:runs|tokens)")
SAMP_RE = re.compile(r"sampling time =\s*([\d.]+) ms")


def run_cli(cell):
    pruned = cell.startswith("pr_")
    cell = cell[3:] if pruned else cell
    cmd = [os.path.join(PR_BIN if pruned else BIN, "llama-completion.exe"), "-m", PR_MODEL if pruned else MODEL, "-f", PROMPT_FILE, "-n", str(NGEN), "-t", str(THREADS),
           "-c", "4096", "-ngl", "0", "-no-cnv", "--no-display-prompt"]
    if cell in ("cli_greedy", "cli_nommap"):
        cmd += ["--temp", "0"]
    else:
        cmd += ["--seed", "42"]
    if cell == "cli_nommap":
        cmd += ["--load-mode", "none"]   # b13024 has no --no-mmap (fixed 01:33 after run gap20261207T012458 stopped on it)
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    err = r.stderr
    ev = [m for m in EVAL_RE.finditer(err) if "prompt" not in err[max(0, m.start() - 8):m.start()]]
    m = ev[-1]
    ms, n = float(m.group(1)), int(m.group(2))
    sm = SAMP_RE.search(err)
    samp_ms = float(sm.group(1)) if sm else None
    text = r.stdout
    return {"value": n / ms * 1000.0, "eval_ms": ms, "eval_runs": n, "sampling_ms": samp_ms,
            "e2e_ts": n / (ms + (samp_ms or 0.0)) * 1000.0, "text_head": text[:300], "text_len": len(text), "cmd": cmd[1:]}


def post(path, body, timeout=600):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as f:
        return json.loads(f.read())


def run_server():
    cmd = [os.path.join(BIN, "llama-server.exe"), "-m", MODEL, "-t", str(THREADS), "-c", "4096", "-ngl", "0", "-np", "1",
           "--no-kv-unified", "--port", str(PORT), "--host", "127.0.0.1", "--no-webui"]
    p = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        t0 = time.time()
        while True:
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2) as f:
                    if f.status == 200:
                        break
            except Exception:
                pass
            if time.time() - t0 > 180 or p.poll() is not None:
                raise RuntimeError("server did not start")
            time.sleep(0.5)
        body = {"prompt": PROMPT, "n_predict": 32, "temperature": 0, "cache_prompt": False}
        post("/completion", body)
        res = []
        for _ in range(3):
            body = {"prompt": PROMPT, "n_predict": NGEN, "temperature": 0, "cache_prompt": False}
            j = post("/completion", body)
            res.append(j["timings"])
        vals = [t["predicted_per_second"] for t in res]
        return {"value": st.median(vals), "samples": vals, "predicted_n": [t["predicted_n"] for t in res], "cmd": cmd[1:]}
    finally:
        p.terminate()
        try:
            p.wait(timeout=30)
        except Exception:
            p.kill()


def launch(cell, warm=False):
    load = cpu_load()
    t0 = datetime.datetime.now()
    if cell == "bench_d0":
        res = run_bench(0, 1 if warm else 3)
    elif cell == "bench_d128":
        res = run_bench(128, 1 if warm else 3)
    elif cell == "pr_bench_d0":
        res = run_bench(0, 1 if warm else 3, pruned=True)
    elif cell.startswith("cli") or cell.startswith("pr_cli"):
        res = run_cli(cell)
    else:
        res = run_server()
    res.update({"cell": cell, "start": t0.isoformat(timespec="seconds"), "end": datetime.datetime.now().isoformat(timespec="seconds"),
                "cpu_load_before": load, "warmup": warm})
    return res


def plan():
    rng = random.Random(SEED)
    out = []
    for b in range(BLOCKS):
        out += [(b, -1, c, True) for c in ("bench_d0", "cli_greedy", "server_warm", "pr_bench_d0", "pr_cli_greedy")]
        order = CELLS[:]
        rng.shuffle(order)
        out += [(b, i, c, False) for i, c in enumerate(order)]
    return out


def report(run_id):
    rows = [json.loads(l) for l in open(OUT, encoding="utf-8")]
    rows = [r for r in rows if r.get("run_id") == run_id]
    meas = [r for r in rows if not r["warmup"]]
    get = lambda c: [r["value"] for r in meas if r["cell"] == c]
    md = [f"### session2: llama-bench speed against real-text speed, SmallThinker-4B-A0.6B Q4_0, official b13024, {THREADS} threads\n",
          f"Run id {run_id}. {BLOCKS} blocks, random order inside each block (seed {SEED}), warm-up launches not counted. "
          f"Values are generated tokens per second (llama-bench: median of 3 repeats of 128 tokens; llama-completion: eval rate of one "
          f"256-token answer; server: median of 3 answers of 256 tokens after a warm-up request).\n",
          "| cell | launches | mean | median | SD | min to max | ms per token |", "|---|---|---|---|---|---|---|"]
    for c in CELLS:
        v = get(c)
        if v:
            md.append(f"| {c} | {len(v)} | {st.mean(v):.2f} | {st.median(v):.2f} | {st.stdev(v) if len(v) > 1 else 0:.2f} | {min(v):.1f} to {max(v):.1f} | {1000 / st.mean(v):.2f} |")
    cli = [r for r in meas if r["cell"].startswith("cli") or r["cell"].startswith("pr_cli")]
    if cli:
        md.append("\nSampling time per token in the llama-completion cells (ms): " + ", ".join(
            f"{c}: {st.mean([r['sampling_ms'] / r['eval_runs'] for r in cli if r['cell'] == c]):.3f}" for c in ("cli_greedy", "cli_sample", "cli_nommap", "pr_cli_greedy", "pr_cli_sample") if any(r['cell'] == c for r in cli)))
        md.append("End-to-end rate (eval + sampling) per cell: " + ", ".join(
            f"{c}: {st.mean([r['e2e_ts'] for r in cli if r['cell'] == c]):.2f}" for c in ("cli_greedy", "cli_sample", "cli_nommap", "pr_cli_greedy", "pr_cli_sample") if any(r['cell'] == c for r in cli)))
    md += ["\n### Comparisons (declared before the run)\n", "| base | test | mean diff | percent of base | 95% interval (percent) | Mann-Whitney p | ranges overlap | verdict |", "|---|---|---|---|---|---|---|---|"]
    for a, b in COMPARE:
        x, y = get(a), get(b)
        if len(x) < 2 or len(y) < 2:
            continue
        diff, lo, hi, df = sh.welch(x, y)
        p = sh.mann_whitney_exact(x, y) if len(x) + len(y) <= 24 else float("nan")
        bm = st.mean(x)
        overlap = not (min(y) > max(x) or max(y) < min(x))
        clear = (lo > 0 or hi < 0) and not overlap
        md.append(f"| {a} | {b} | {diff:+.2f} | {100 * diff / bm:+.1f}% | {100 * lo / bm:+.1f} to {100 * hi / bm:+.1f} | {p:.4f} | {'yes' if overlap else 'no'} | {'clear' if clear else 'not clear'} |")
    loads = [r["cpu_load_before"] for r in meas if r.get("cpu_load_before") is not None]
    if loads:
        md.append(f"\nMachine load before each measured launch: median {st.median(loads):.0f} percent, max {max(loads):.0f}. Launches above 30: {[r['seq'] for r in meas if (r.get('cpu_load_before') or 0) > 30] or 'none'}.")
    md += ["\n### Every launch\n", "| seq | block | pos | warm-up | cell | start | value | load |", "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['seq']} | {r['block']} | {r['position']} | {'yes' if r['warmup'] else ''} | {r['cell']} | {r['start']} | {r['value']:.2f} | {r.get('cpu_load_before')} |")
    path = os.path.join(HERE, f"report_{run_id}.md")
    open(path, "w", encoding="utf-8").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "plan"
    if mode == "plan":
        for x in plan():
            print(x)
    elif mode == "report":
        report(sys.argv[2])
    elif mode == "run":
        open(PROMPT_FILE, "w", encoding="utf-8", newline="").write(PROMPT)
        run_id = datetime.datetime.now().strftime("gap%Y%m%dT%H%M%S")
        seq = 0
        for b, pos, cell, warm in plan():
            res = launch(cell, warm)
            res.update({"run_id": run_id, "seq": seq, "block": b, "position": pos})
            with open(OUT, "a", encoding="utf-8") as f:
                f.write(json.dumps(res) + "\n")
            print(seq, "block", b, "pos", pos, "WARM" if warm else "", cell, round(res["value"], 2), "load", res["cpu_load_before"], flush=True)
            seq += 1
        report(run_id)
