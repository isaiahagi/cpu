# [Package note, not in the file that ran: the docstring below says tier_ab.py is unchanged. tier_ab.py as published has one later change, the TIER_TB_BIN override added at 02:48:53 after the first run; the default program path is the one that ran. Delete this line to get the file whose SHA256 (a341eb1f...) was logged before the repeat run.]
"""session2 exp_tier REPEAT run (tier_ab2.py, a copy of tier_ab.py with cells added at the main session's request; the first run's
file tier_ab.py is unchanged). TB is now the FINAL program v2 (session2/build/tiered2/bin: v1 + guards, built with
LLAMA_USE_PREBUILT_UI=OFF). Added cells, so that the pruned-file speed carries over to the published patch:
  b_p1_p65on   P1 (pruned-head program v1, session2/build/pruned/bin) + P65 (session2/models_prune/st-prune2-65536.gguf), head on
  b_tb_p65on   TB (v2) + P65, head on            b_tb_p65off  TB (v2) + P65, LLAMA_PRUNED_HEAD=0
New seed 2026120704; launches go to exp_tier/launches2.jsonl. Rule: exp_tier/README.md, section "Repeat timing run: rules".
Original description follows.
session2 exp_tier: blocked, randomised speed run for the tiered output head (llama-bench AND real text in one run).

Every launch is a fresh program run. 5 blocks; at the start of each block one throwaway warm-up launch per distinct
(program, model); then every cell once in a fresh random order (seed below). Comparisons are declared in COMPARE BEFORE the run.
Unit: generated tokens per second, 4 threads.
Programs: OFF = official b13024 release (tools/llama.cpp-b13024), STOCK = pristine b13024 built here with the tiered program's exact
configuration (session2/build/stock/bin; isolates the patch from compiler/build differences), TB = the tiered-head program (session2/build/tiered/bin).
Models:   ORIG = the original Q4_0 file (Q6_K head), Q40H = the main session's Q4_0-head file, TIER = session2/models_tier/st-tier-65536-q2k.gguf.
Cells (bench = llama-bench -p 0 -n 128 -r 3, value = median of 3; cli = llama-completion on the exp_gap chat prompt, 256 tokens,
greedy (--temp 0), value = the "eval time" rate; the generated text is stored so texts can be compared):
  b_off_orig   OFF + ORIG                 b_off_q40h  OFF + Q40H             b_tb_orig  TB + ORIG (stock-file speed)
  b_tb_on      TB + TIER (tiered head)    b_tb_off    TB + TIER, LLAMA_PRUNED_HEAD=0 (full head, same file and program)
  b_st_orig    STOCK + ORIG
  c_off_orig   OFF + ORIG                 c_off_q40h  OFF + Q40H             c_tb_orig  TB + ORIG   c_tb_on  TB + TIER   c_st_orig  STOCK + ORIG
LLAMA_PRUNED_HEAD is removed from the environment of every launch except b_tb_off.
usage: tier_ab.py run | report RUN_ID | plan      writes exp_tier/launches.jsonl and exp_tier/report_<RUN_ID>.md
"""
import datetime, hashlib, json, os, random, re, statistics as st, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "benchmarks", "phase2"))
import stats_helpers as sh  # read-only use of the project's statistics helpers

OFF = os.path.join(ROOT, "tools", "llama.cpp-b13024")
TB = os.path.join(ROOT, "session2", "build", "tiered2", "bin")
P1 = os.path.join(ROOT, "session2", "build", "pruned", "bin")
STOCK = os.path.join(ROOT, "session2", "build", "stock", "bin")
ORIG = os.path.join(ROOT, "models", "SmallThinker-4B-A0.6B-Instruct.Q4_0.gguf")
Q40H = os.path.join(ROOT, "models", "variants", "SmallThinker-4B-A0.6B-head-q4_0.gguf")
TIER = os.path.join(ROOT, "session2", "models_tier", "st-tier-65536-q2k.gguf")
P65 = os.path.join(ROOT, "session2", "models_prune", "st-prune2-65536.gguf")
PROMPT_FILE = os.path.join(ROOT, "session2", "exp_gap", "prompt.txt")
THREADS = 4
BLOCKS = int(os.environ.get("TIER_BLOCKS", "5"))
SEED = 2026120704
NGEN_CLI = 256
OUT = os.path.join(HERE, "launches2.jsonl")

CELLS = {
    "b_off_orig": ("bench", OFF, ORIG, {}), "b_off_q40h": ("bench", OFF, Q40H, {}), "b_tb_orig": ("bench", TB, ORIG, {}),
    "b_tb_on": ("bench", TB, TIER, {}), "b_tb_off": ("bench", TB, TIER, {"LLAMA_PRUNED_HEAD": "0"}), "b_st_orig": ("bench", STOCK, ORIG, {}),
    "b_p1_p65on": ("bench", P1, P65, {}), "b_tb_p65on": ("bench", TB, P65, {}), "b_tb_p65off": ("bench", TB, P65, {"LLAMA_PRUNED_HEAD": "0"}),
    "c_off_orig": ("cli", OFF, ORIG, {}), "c_off_q40h": ("cli", OFF, Q40H, {}), "c_tb_orig": ("cli", TB, ORIG, {}), "c_tb_on": ("cli", TB, TIER, {}), "c_st_orig": ("cli", STOCK, ORIG, {}),
}
COMPARE = [("b_st_orig", "b_tb_orig"), ("c_st_orig", "c_tb_orig"), ("b_off_orig", "b_st_orig"), ("b_off_orig", "b_tb_orig"), ("b_off_orig", "b_tb_on"), ("b_off_q40h", "b_tb_on"), ("b_tb_off", "b_tb_on"), ("b_off_orig", "b_off_q40h"),
           ("c_off_orig", "c_tb_orig"), ("c_off_orig", "c_tb_on"), ("c_off_q40h", "c_tb_on"), ("b_tb_on", "c_tb_on"),
           ("b_p1_p65on", "b_tb_p65on"), ("b_tb_p65off", "b_tb_p65on"), ("b_off_orig", "b_tb_p65on"), ("b_off_orig", "b_p1_p65on"), ("b_tb_p65on", "b_tb_on")]


def cpu_load():
    try:
        r = subprocess.run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).LoadPercentage"], capture_output=True, text=True, timeout=20)
        return float(r.stdout.strip().splitlines()[0])
    except Exception:
        return None


def rel(args):
    return [os.path.relpath(a, ROOT) if os.path.isabs(a) else a for a in args]


def env_for(extra):
    env = {k: v for k, v in os.environ.items() if k != "LLAMA_PRUNED_HEAD"}
    env.update(extra)
    return env


EVAL_RE = re.compile(r"eval time =\s*([\d.]+) ms /\s*(\d+) (?:runs|tokens)")
SAMP_RE = re.compile(r"sampling time =\s*([\d.]+) ms")


def run(cell, warm):
    kind, bindir, model, extra = CELLS[cell]
    if kind == "bench":
        cmd = [os.path.join(bindir, "llama-bench.exe"), "-m", model, "-p", "0", "-n", "128", "-r", "1" if warm else "3", "-t", str(THREADS), "-o", "json"]
        r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", env=env_for(extra))
        if r.returncode != 0:
            raise SystemExit(f"launch failed {cell}: {r.stderr[-600:]}")
        j = json.loads(r.stdout[r.stdout.index("["):])[0]
        return {"samples": j["samples_ts"], "value": st.median(j["samples_ts"]), "build_commit": j.get("build_commit"), "cmd": rel(cmd[1:])}
    cmd = [os.path.join(bindir, "llama-completion.exe"), "-m", model, "-f", PROMPT_FILE, "-n", str(NGEN_CLI), "-t", str(THREADS),
           "-c", "4096", "-ngl", "0", "-no-cnv", "--no-display-prompt", "--temp", "0"]
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", env=env_for(extra))
    if r.returncode != 0:
        raise SystemExit(f"launch failed {cell}: {r.stderr[-600:]}")
    err = r.stderr
    ev = [m for m in EVAL_RE.finditer(err) if "prompt" not in err[max(0, m.start() - 8):m.start()]]
    m = ev[-1]
    ms, n = float(m.group(1)), int(m.group(2))
    sm = SAMP_RE.search(err)
    return {"value": n / ms * 1000.0, "eval_ms": ms, "eval_runs": n, "sampling_ms": float(sm.group(1)) if sm else None,
            "text": r.stdout, "text_sha256": hashlib.sha256(r.stdout.encode("utf-8")).hexdigest(), "cmd": rel(cmd[1:])}


def plan():
    rng = random.Random(SEED)
    out = []
    for b in range(BLOCKS):
        warm = []
        for c, (kind, bindir, model, extra) in CELLS.items():
            if (bindir, model) not in [(CELLS[w][1], CELLS[w][2]) for w in warm] and kind == "bench" and not extra:
                warm.append(c)
        out += [(b, -1, c, True) for c in warm]
        order = list(CELLS)
        rng.shuffle(order)
        out += [(b, i, c, False) for i, c in enumerate(order)]
    return out


def first_diff(a, b):
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    return None if len(a) == len(b) else n


def report(run_id):
    rows = [json.loads(l) for l in open(OUT, encoding="utf-8")]
    rows = [r for r in rows if r.get("run_id") == run_id]
    meas = [r for r in rows if not r["warmup"]]
    get = lambda c: [r["value"] for r in meas if r["cell"] == c]
    md = [f"### session2 exp_tier: tiered output head speed, llama-bench and real text, {THREADS} threads\n",
          f"Run id {run_id}. {BLOCKS} blocks, random order inside each block (seed {SEED}), one warm-up per (program, model) per block, not counted. "
          "bench = llama-bench tg128, median of 3 repeats; cli = llama-completion, exp_gap chat prompt, 256 tokens greedy, eval rate.\n",
          "| cell | launches | mean | median | SD | min to max | ms per token |", "|---|---|---|---|---|---|---|"]
    for c in CELLS:
        v = get(c)
        if v:
            md.append(f"| {c} | {len(v)} | {st.mean(v):.2f} | {st.median(v):.2f} | {st.stdev(v) if len(v) > 1 else 0:.2f} | {min(v):.1f} to {max(v):.1f} | {1000 / st.mean(v):.2f} |")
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
    cli = [r for r in meas if r["cell"].startswith("c_")]
    if cli:
        md.append("\nSampling time per token (ms): " + ", ".join(f"{c}: {st.mean([r['sampling_ms'] / r['eval_runs'] for r in cli if r['cell'] == c]):.3f}" for c in CELLS if c.startswith("c_") and any(r['cell'] == c for r in cli)))
        ref = [r for r in cli if r["cell"] == "c_off_orig"]
        md.append("\n### Generated text (greedy, so every launch of a cell should give the same text)\n")
        md.append("| cell | distinct texts | same text as c_off_orig | first differing character vs c_off_orig |")
        md.append("|---|---|---|---|")
        for c in CELLS:
            rs = [r for r in cli if r["cell"] == c]
            if not rs or not ref:
                continue
            md.append(f"| {c} | {len({r['text_sha256'] for r in rs})} | {sum(r['text_sha256'] == ref[0]['text_sha256'] for r in rs)} of {len(rs)} | {first_diff(rs[0]['text'], ref[0]['text'])} |")
    loads = [r["cpu_load_before"] for r in meas if r.get("cpu_load_before") is not None]
    if loads:
        md.append(f"\nMachine load before each measured launch: median {st.median(loads):.0f} percent, max {max(loads):.0f}. Launches above 30: {[r['seq'] for r in meas if (r.get('cpu_load_before') or 0) > 30] or 'none'}.")
    md.append("build_commit seen (llama-bench cells): " + ", ".join(sorted({f"{r['cell'][2:4]}:{r.get('build_commit')}" for r in rows if r['cell'].startswith('b_')})))
    md += ["\n### Every launch\n", "| seq | block | pos | warm-up | cell | start | value | load |", "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['seq']} | {r['block']} | {r['position']} | {'yes' if r['warmup'] else ''} | {r['cell']} | {r['start']} | {r['value']:.2f} | {r.get('cpu_load_before')} |")
    path = os.path.join(HERE, f"report_{run_id}.md")
    open(path, "w", encoding="utf-8").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "plan"
    if mode == "plan":
        pl = plan()
        print(len(pl), "launches,", sum(1 for x in pl if not x[3]), "measured")
        for x in pl[:16]:
            print(x)
    elif mode == "report":
        report(sys.argv[2])
    elif mode == "run":
        run_id = datetime.datetime.now().strftime("tier%Y%m%dT%H%M%S")
        for seq, (b, pos, cell, warm) in enumerate(plan()):
            load = cpu_load()
            t0 = datetime.datetime.now()
            res = run(cell, warm)
            env_seen = {k: v for k, v in sorted(env_for(CELLS[cell][3]).items()) if k.startswith("LLAMA_") or k.startswith("GGML_")}
            res.update({"run_id": run_id, "seq": seq, "block": b, "position": pos, "cell": cell, "warmup": warm, "cpu_load_before": load,
                        "env_llama_ggml": env_seen, "program": os.path.relpath(CELLS[cell][1], ROOT), "model": os.path.relpath(CELLS[cell][2], ROOT),
                        "start": t0.isoformat(timespec="seconds"), "end": datetime.datetime.now().isoformat(timespec="seconds")})
            with open(OUT, "a", encoding="utf-8") as f:
                f.write(json.dumps(res) + "\n")
            print(seq, "block", b, "pos", pos, "WARM" if warm else "", cell, round(res["value"], 2), "load", load, flush=True)
        report(run_id)
