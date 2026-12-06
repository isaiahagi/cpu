"""Phase 2 generalization test: does turning flash attention off (-fa 0) also help other models at depth 2048?
Official llama.cpp b13024 llama-bench, tg128, 3 repeats per launch, depth 2048.
Models: Llama-3.2-3B Q4_K_M (5 threads), Qwen3.5-2B Q4_K_M (4 threads).  Settings: base (default flags), fa0 (-fa 0).
Design: 3 blocks. Each block starts with one throwaway warm-up per model (depth 2048, base, saved with warmup=true, not in stats),
then runs the 4 cells (2 models x 2 settings) once in a fresh random order (seed 24). Each launch is a separate program run.
Per-launch value = median of the 3 repeats (mean also shown). Comparison per model: fa0 vs base, Welch 95 percent interval and exact
Mann-Whitney p (only 3 vs 3 launches, the smallest possible p is 0.1). "clear" only if the interval excludes zero AND ranges do not overlap.
Writes results/raw/phase2_generalize_launches.jsonl and results/phase2_generalize.md (filtered on run_id).

usage: generalize_test.py            run and write the report
       generalize_test.py report [run_id]
"""
import datetime, json, os, random, statistics as st, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import stats_helpers as sh

ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
ENG = os.path.join(ROOT, "tools", "llama.cpp-b13024", "llama-bench.exe")
MODELS = {"llama3.2-3b-q4km": ("Llama-3.2-3B-Instruct-Q4_K_M.gguf", 5), "qwen3.5-2b-q4km": ("Qwen3.5-2B-Q4_K_M.gguf", 4)}
SETTINGS = {"base": [], "fa0": ["-fa", "0"]}
EXPECT_FA = {"base": -1, "fa0": 0}
DEPTH = 2048
BLOCKS = 3
OUT = os.path.join(ROOT, "results", "raw", "phase2_generalize_launches.jsonl")
MD = os.path.join(ROOT, "results", "phase2_generalize.md")
REPORT_ONLY = len(sys.argv) > 1 and sys.argv[1] == "report"
RUN_ID = sys.argv[2] if REPORT_ONLY and len(sys.argv) > 2 else datetime.datetime.now().strftime("gen%Y%m%dT%H%M%S")


def launch(model, setting):
    fn, t = MODELS[model]
    cmd = [ENG, "-m", os.path.join(ROOT, "models", fn), "-p", "0", "-n", "128", "-d", str(DEPTH), "-t", str(t), "-r", "3", "-o", "json"] + SETTINGS[setting]
    t0 = datetime.datetime.now()
    with tempfile.TemporaryFile("w+", encoding="utf-8", errors="replace") as fo, tempfile.TemporaryFile("w+", encoding="utf-8", errors="replace") as fe:
        r = subprocess.run(cmd, stdout=fo, stderr=fe)
        fo.seek(0)
        fe.seek(0)
        txt, err = fo.read(), fe.read()
        if r.returncode != 0 or not txt.strip():
            raise SystemExit(f"launch failed ({model} {setting}, code {r.returncode}): {err[-500:]}")
    return json.loads(txt)[0], t0, datetime.datetime.now()


if not REPORT_ONLY:
    rng = random.Random(24)
    seq = 0
    with open(OUT, "a", encoding="utf-8") as f:
        for b in range(1, BLOCKS + 1):
            cells = [(m, s) for m in MODELS for s in SETTINGS]
            rng.shuffle(cells)
            plan = [(0, m, "base", True) for m in MODELS] + [(p, m, s, False) for p, (m, s) in enumerate(cells, 1)]
            for pos, m, s, warm in plan:
                j, t0, t1 = launch(m, s)
                seq += 1
                sm = j["samples_ts"]
                f.write(json.dumps({"run_id": RUN_ID, "seq": seq, "block": b, "position": pos, "warmup": warm, "model": m, "setting": s, "depth": DEPTH, "threads": MODELS[m][1],
                                    "start": t0.isoformat(timespec="seconds"), "end": t1.isoformat(timespec="seconds"),
                                    "flash_attn": j.get("flash_attn"), "type_k": j.get("type_k"), "type_v": j.get("type_v"), "n_depth": j.get("n_depth"),
                                    "n_prompt": j.get("n_prompt"), "n_gen": j.get("n_gen"), "n_threads": j.get("n_threads"), "build_commit": j.get("build_commit"),
                                    "model_filename": j.get("model_filename"), "samples": sm, "mean": st.mean(sm), "median": st.median(sm)}) + "\n")
                f.flush()
                print(seq, "block", b, "pos", pos, "warmup" if warm else "", m, s, "median", round(st.median(sm), 2), flush=True)

allrows = [r for r in (json.loads(l) for l in open(OUT, encoding="utf-8")) if r.get("run_id") == RUN_ID]
rows = [r for r in allrows if not r["warmup"]]
get = lambda m, s, key="median": [r[key] for r in rows if r["model"] == m and r["setting"] == s]
md = ["### Phase 2 generalization: flash attention off (-fa 0) vs default at depth 2048 (tokens per second, tg128)\n",
      f"Run id: {RUN_ID}. Official llama.cpp b13024 llama-bench, 3 repeats per launch. 3 blocks; each block has one throwaway warm-up per model, then all 4 cells (2 models x 2 settings) in random order (seed 24). Per-launch value = median of the 3 repeats.",
      "Base = default flags (flash attention auto, f16 KV cache). Only 3 vs 3 launches, so effects under about 10 percent cannot be judged and the smallest possible exact p is 0.1.\n",
      "| model | threads | setting | launches | mean | median | SD | min to max | mean of repeat means | ms per token | change vs base |", "|---|---|---|---|---|---|---|---|---|---|---|"]
for m in MODELS:
    for s in SETTINGS:
        v = get(m, s)
        if not v:
            continue
        b = get(m, "base")
        chg = "-" if s == "base" or not b else f"{100*(st.mean(v)/st.mean(b)-1):+.1f}%"
        md.append(f"| {m} | {MODELS[m][1]} | {s} | {len(v)} | {st.mean(v):.2f} | {st.median(v):.2f} | {st.stdev(v) if len(v) > 1 else 0:.2f} | {min(v):.1f} to {max(v):.1f} | {st.mean(get(m, s, 'mean')):.2f} | {1000/st.mean(v):.1f} | {chg} |")
md += ["\n### fa0 minus base\n", "| model | mean diff | percent of base | 95 percent interval (percent of base) | Mann-Whitney p | ranges | verdict |", "|---|---|---|---|---|---|---|"]
for m in MODELS:
    a, v = get(m, "base"), get(m, "fa0")
    if len(a) < 2 or len(v) < 2:
        continue
    diff, lo, hi, df = sh.welch(a, v)
    p = sh.mann_whitney_exact(a, v)
    bm = st.mean(a)
    overlap = not (min(v) > max(a) or max(v) < min(a))
    clear = (lo > 0 or hi < 0) and not overlap
    md.append(f"| {m} | {diff:+.2f} | {100*diff/bm:+.1f}% | {100*lo/bm:+.1f}% to {100*hi/bm:+.1f}% | {p:.3f} | {'overlap' if overlap else 'no overlap'} | {'clear' if clear else 'not clear'} |")
bad = [r["seq"] for r in allrows if r["flash_attn"] != EXPECT_FA[r["setting"]] or r["n_depth"] != DEPTH or r["n_threads"] != MODELS[r["model"]][1] or r["type_k"] != "f16" or r["type_v"] != "f16"]
md.append(f"\nFlag check: launches whose reported flash_attn, depth, threads or KV type did not match the request: {bad if bad else 'none'}. build_commit seen: {', '.join(sorted({str(r['build_commit']) for r in allrows}))}.\n")
md += ["### Every launch (warm-ups marked)\n", "| seq | block | pos | warmup | model | setting | start | end | repeats | median | mean |", "|---|---|---|---|---|---|---|---|---|---|---|"]
for r in allrows:
    md.append(f"| {r['seq']} | {r['block']} | {r['position']} | {'yes' if r['warmup'] else ''} | {r['model']} | {r['setting']} | {r['start']} | {r['end']} | {', '.join(f'{x:.1f}' for x in r['samples'])} | {r['median']:.2f} | {r['mean']:.2f} |")
md.append("\nRaw per launch data: results/raw/phase2_generalize_launches.jsonl (filter on the run_id above).")
open(MD, "w", encoding="utf-8").write("\n".join(md) + "\n")
print("\n".join(md))
