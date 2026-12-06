"""Phase 2 context test: base vs fa0 vs kvq8, SmallThinker-4B-A0.6B Q4_0, official llama.cpp b13024.

Design (v2, blocked): 4 blocks. Each block starts with one throwaway warm-up launch (depth 2048, base,
saved with warmup=true, left out of all stats), then runs all 9 cells (depth 0, 2048, 8192 x settings base,
fa0, kvq8) once, in a fresh random order per block (seed 22). Each launch is a separate llama-bench run
(-p 0 -n 128 -r 3, 4 threads, -o json).
Settings:
  base  : no extra flags (flash attention auto, f16 KV cache)
  fa0   : -fa 0
  kvq8  : -fa 1 -ctk q8_0 -ctv q8_0   (speed only; also changes the thread split in b13024; accuracy not tested)
Per-launch value = MEDIAN of the 3 repeats (declared before seeing data); the mean is also reported.
Primary comparison (declared in advance): fa0 vs base at depth 2048. All others are secondary.
stderr of every launch goes to results/raw/phase2_stderr/ (v3 only). Writes results/raw/phase2_ctx_launches.jsonl (one JSON line per launch, has run_id) and results/phase2_ctx_test.md.
The report only uses lines with the run_id of this run (or the run_id given as 2nd argument with "report").

usage: ctx_test.py            run the test and write the report
       ctx_test.py report [run_id]   only rebuild the report
"""
import datetime, json, os, random, re, statistics as st, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import stats_helpers as sh

ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
ENG = os.path.join(ROOT, "tools", "llama.cpp-b13024", "llama-bench.exe")
MODEL = os.path.join(ROOT, "models", "SmallThinker-4B-A0.6B-Instruct.Q4_0.gguf")
THREADS = 4
DEPTHS = [0, 2048, 8192]
SETTINGS = {"base": [], "fa0": ["-fa", "0"], "kvq8": ["-fa", "1", "-ctk", "q8_0", "-ctv", "q8_0"]}
EXPECT = {"base": (-1, "f16"), "fa0": (0, "f16"), "kvq8": (1, "q8_0")}  # flash_attn, type_k/type_v as llama-bench reports them
BLOCKS = 4
OUT = os.path.join(ROOT, "results", "raw", "phase2_ctx_launches.jsonl")
MD = os.path.join(ROOT, "results", "phase2_ctx_test.md")
ERRDIR = os.path.join(ROOT, "results", "raw", "phase2_stderr")
REPORT_ONLY = len(sys.argv) > 1 and sys.argv[1] == "report"
RUN_ID = sys.argv[2] if REPORT_ONLY and len(sys.argv) > 2 else datetime.datetime.now().strftime("ctx3_%Y%m%dT%H%M%S")


def launch(depth, setting):
    cmd = [ENG, "-m", MODEL, "-p", "0", "-n", "128", "-d", str(depth), "-t", str(THREADS), "-r", "3", "-o", "json"] + SETTINGS[setting]
    t0 = datetime.datetime.now()
    with tempfile.TemporaryFile("w+", encoding="utf-8") as fo, tempfile.TemporaryFile("w+", encoding="utf-8") as fe:
        r = subprocess.run(cmd, stdout=fo, stderr=fe)
        fo.seek(0)
        fe.seek(0)
        txt, err = fo.read(), fe.read()
        fe.seek(0)
        if r.returncode != 0 or not txt.strip():
            raise SystemExit(f"launch failed (code {r.returncode}): {fe.read()[-500:]}")
    t1 = datetime.datetime.now()
    j = json.loads(txt)[0]
    return j, err, t0, t1


if not REPORT_ONLY:
    rng = random.Random(22)
    seq = 0
    with open(OUT, "a", encoding="utf-8") as f:
        for b in range(1, BLOCKS + 1):
            cells = [(d, s) for d in DEPTHS for s in SETTINGS]
            rng.shuffle(cells)
            plan = [(0, 2048, "base", True)] + [(p, d, s, False) for p, (d, s) in enumerate(cells, 1)]
            for pos, d, s, warm in plan:
                j, err, t0, t1 = launch(d, s)
                seq += 1
                samples = j["samples_ts"]
                os.makedirs(ERRDIR, exist_ok=True)
                ef = os.path.join(ERRDIR, f"{RUN_ID}_seq{seq:02d}.txt")
                open(ef, "w", encoding="utf-8").write(err)
                keep = [ln.strip() for ln in err.splitlines() if re.search(r"load_backend|n_ctx|resolve_fused_ops", ln)]
                rec = {"run_id": RUN_ID, "seq": seq, "block": b, "position": pos, "warmup": warm, "setting": s, "depth": d, "threads": THREADS,
                       "start": t0.isoformat(timespec="seconds"), "end": t1.isoformat(timespec="seconds"), "time": t1.isoformat(timespec="seconds"),
                       "flash_attn": j.get("flash_attn"), "type_k": j.get("type_k"), "type_v": j.get("type_v"), "n_depth": j.get("n_depth"),
                       "n_prompt": j.get("n_prompt"), "n_gen": j.get("n_gen"), "n_threads": j.get("n_threads"), "build_commit": j.get("build_commit"),
                       "stderr_file": os.path.relpath(ef, ROOT).replace(chr(92), "/"), "fused_line_in_stderr_needs_v": bool(re.search(r"resolve_fused_ops.*enabled", err, re.I)), "stderr_key_lines": keep, "samples": samples, "mean": st.mean(samples), "median": st.median(samples)}
                f.write(json.dumps(rec) + "\n")
                f.flush()
                print(seq, "block", b, "pos", pos, "warmup" if warm else "", d, s, "median", round(st.median(samples), 2), flush=True)

rows = [r for r in (json.loads(l) for l in open(OUT, encoding="utf-8")) if r.get("run_id") == RUN_ID and not r["warmup"]]
allrows = [r for r in (json.loads(l) for l in open(OUT, encoding="utf-8")) if r.get("run_id") == RUN_ID]
get = lambda d, s, key="median": [r[key] for r in rows if r["depth"] == d and r["setting"] == s]
f1 = lambda v: f"{v:.1f}"

md = ["### Phase 2 context test: base vs fa0 vs kvq8 (tokens per second, tg128)\n",
      f"Run id: {RUN_ID}. SmallThinker-4B-A0.6B Q4_0, official llama.cpp b13024 llama-bench, 4 threads, tg128, 3 repeats per launch.",
      "Each launch is a separate program run. Blocked design: 4 blocks, each block runs all 9 cells (3 depths x 3 settings) once in a fresh random order (seed 22), after one throwaway warm-up launch (depth 2048, base) that is not in the stats.",
      "Per-launch value = median of the 3 repeats (chosen before seeing data). The table also shows the mean of the 3 repeats for comparison. Summary columns are over the 4 launch values.",
      "Settings: base = default flags (flash attention auto, f16 KV cache); fa0 = -fa 0; kvq8 = -fa 1 -ctk q8_0 -ctv q8_0.",
      "kvq8 caveat: this is a speed test only (made-up tokens, accuracy not tested). In b13024 the CPU flash attention path that splits the KV cache across threads is only used with f16 or f32 K and V, so kvq8 changes both the bytes read and the thread split.\n",
      "| context | setting | launches | mean | median | SD | min to max | mean of repeat means | ms per token (from mean) | change vs base |", "|---|---|---|---|---|---|---|---|---|---|"]
for d in DEPTHS:
    for s in SETTINGS:
        v = get(d, s)
        if not v:
            continue
        mm = get(d, s, "mean")
        b = get(d, "base")
        chg = "-" if s == "base" or not b else f"{100*(st.mean(v)/st.mean(b)-1):+.1f}%"
        md.append(f"| {d} | {s} | {len(v)} | {st.mean(v):.2f} | {st.median(v):.2f} | {st.stdev(v) if len(v) > 1 else 0:.2f} | {f1(min(v))} to {f1(max(v))} | {st.mean(mm):.2f} | {1000/st.mean(v):.1f} | {chg} |")

md += ["\n### Comparisons (variant minus base, tokens per second, launch medians)\n",
       "Primary comparison, declared in advance: fa0 vs base at depth 2048. All others are secondary.",
       "Interval = Welch 95 percent interval of the difference of means. p = exact two-sided Mann-Whitney test (4 vs 4 launches, the smallest possible p is 0.029). The word clear is used only if the interval excludes zero AND the min to max ranges do not overlap.",
       "With 4 vs 4 launches, effects under about 10 percent cannot be judged.\n",
       "| role | context | variant | mean diff | percent of base | 95 percent interval (percent of base) | Mann-Whitney p | ranges | verdict |", "|---|---|---|---|---|---|---|---|---|"]
for d, s in [(2048, "fa0"), (2048, "kvq8"), (8192, "fa0"), (8192, "kvq8"), (0, "fa0"), (0, "kvq8")]:
    a, v = get(d, "base"), get(d, s)
    if len(a) < 2 or len(v) < 2:
        continue
    diff, lo, hi, df = sh.welch(a, v)
    p = sh.mann_whitney_exact(a, v)
    bm = st.mean(a)
    overlap = not (min(v) > max(a) or max(v) < min(a))
    clear = (lo > 0 or hi < 0) and not overlap
    role = "PRIMARY" if (d, s) == (2048, "fa0") else "secondary"
    md.append(f"| {role} | {d} | {s} | {diff:+.2f} | {100*diff/bm:+.1f}% | {100*lo/bm:+.1f}% to {100*hi/bm:+.1f}% | {p:.3f} | {'overlap' if overlap else 'no overlap'} | {'clear' if clear else 'not clear'} |")

md += ["\n### Added time per token compared with depth 0 (same setting, calculated from means)\n", "| setting | context | ms per token | added ms vs depth 0 |", "|---|---|---|---|"]
for s in SETTINGS:
    z = get(0, s)
    for d in (2048, 8192):
        v = get(d, s)
        if z and v:
            md.append(f"| {s} | {d} | {1000/st.mean(v):.1f} | {1000/st.mean(v)-1000/st.mean(z):+.1f} |")

md += ["\n### Flag check (what llama-bench reported for each launch)\n"]
bad = []
for r in allrows:
    fa, tk = EXPECT[r["setting"]]
    if r["flash_attn"] != fa or r["type_k"] != tk or r["type_v"] != tk or r["n_depth"] != r["depth"] or r["n_threads"] != THREADS or r["n_gen"] != 128 or r["n_prompt"] != 0:
        bad.append(r["seq"])
builds = sorted({str(r["build_commit"]) for r in allrows})
md.append(f"Launches checked: {len(allrows)} (including {sum(r['warmup'] for r in allrows)} warm-ups). Launches whose reported flags did not match the request: {bad if bad else 'none'}. build_commit values seen: {', '.join(builds)}.\n")

md += ["### Every launch (warm-ups marked)\n", "| seq | block | pos | warmup | context | setting | start | end | repeats | median | mean |", "|---|---|---|---|---|---|---|---|---|---|---|"]
for r in allrows:
    md.append(f"| {r['seq']} | {r['block']} | {r['position']} | {'yes' if r['warmup'] else ''} | {r['depth']} | {r['setting']} | {r['start']} | {r['end']} | {', '.join(f'{x:.1f}' for x in r['samples'])} | {r['median']:.2f} | {r['mean']:.2f} |")
md.append("\nRaw per launch data: results/raw/phase2_ctx_launches.jsonl (filter on the run_id above).")
open(MD, "w", encoding="utf-8").write("\n".join(md) + "\n")
print("\n".join(md))
