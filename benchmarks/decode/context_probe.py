"""Context-degradation probe (measurement only; no optimizations).

Question: what drives the drop in decode speed with context depth (SmallThinker: 60.9 -> 38.4 tok/s at 2048)?

Measures tg128 at several depths (separate llama-bench call per config) and fits  time_per_token = a + b * depth.
Variants (one variable at a time, from the baseline f16 KV / flash-attention auto):
  base     : defaults
  fa0/fa1  : flash attention off / on
  kvq8     : K and V cache q8_0 (requires flash attention)
  threads  : 2, 4, 8 (does the slope b scale with threads?)
Output: results/raw/context_probe.jsonl and results/context_probe.md. Run only on an otherwise idle machine.
"""
import json, os, statistics as st, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
ENG = os.path.join(ROOT, "tools", "llama.cpp-b13024", "llama-bench.exe")
MODELS = {"smallthinker-4b-a0.6b-q4_0": ("SmallThinker-4B-A0.6B-Instruct.Q4_0.gguf", 4), "llama3.2-3b-q4km": ("Llama-3.2-3B-Instruct-Q4_K_M.gguf", 5),
          "qwen3.5-2b-q4km": ("Qwen3.5-2B-Q4_K_M.gguf", 4)}
DEPTHS = [0, 256, 512, 1024, 2048, 4096, 8192]
VARIANTS = {"base": [], "fa0": ["-fa", "0"], "fa1": ["-fa", "1"], "kvq8": ["-fa", "1", "-ctk", "q8_0", "-ctv", "q8_0"]}
# optional CLI: context_probe.py [models,comma|all] [depths,comma] [variants,comma]   (default = everything)
if len(sys.argv) > 1 and sys.argv[1] != "all":
    MODELS = {k: v for k, v in MODELS.items() if k in sys.argv[1].split(",")}
if len(sys.argv) > 2:
    DEPTHS = [int(x) for x in sys.argv[2].split(",")]
if len(sys.argv) > 3:
    VARIANTS = {k: v for k, v in VARIANTS.items() if k in sys.argv[3].split(",")}
out_path = os.path.join(ROOT, "results", "raw", "context_probe.jsonl")


def run(model, threads, depth, extra, reps=3):
    cmd = [ENG, "-m", os.path.join(ROOT, "models", MODELS[model][0]), "-p", "0", "-n", "128", "-d", str(depth), "-t", str(threads), "-r", str(reps), "-o", "json"] + extra
    with tempfile.TemporaryFile("w+", encoding="utf-8") as fo, tempfile.TemporaryFile("w+", encoding="utf-8") as fe:
        subprocess.run(cmd, stdout=fo, stderr=fe)
        fo.seek(0)
        return json.loads(fo.read())[0]["samples_ts"]


jobs = []
for m, (fn, bt) in MODELS.items():
    for v, extra in VARIANTS.items():
        for d in DEPTHS:
            jobs.append((m, bt, v, extra, d))
# thread sensitivity of the slope (base variant only)
for m, (fn, bt) in MODELS.items():
    for t in (2, 8):
        for d in (0, 2048):
            jobs.append((m, t, "base", [], d))
with open(out_path, "a", encoding="utf-8") as f:
    for i, (m, t, v, extra, d) in enumerate(jobs, 1):
        s = run(m, t, d, extra)
        f.write(json.dumps({"model": m, "threads": t, "variant": v, "depth": d, "samples": s}) + "\n"); f.flush()
        print(i, len(jobs), m, t, v, d, round(st.mean(s), 2), flush=True)

rows = [json.loads(l) for l in open(out_path, encoding="utf-8")]


def fit(xs, ys):
    n = len(xs); mx, my = sum(xs) / n, sum(ys) / n
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
    a = my - b * mx
    ss_res = sum((y - (a + b * x)) ** 2 for x, y in zip(xs, ys)); ss_tot = sum((y - my) ** 2 for y in ys)
    return a, b, 1 - ss_res / ss_tot if ss_tot else 1.0


md = ["### time/token = a + b*depth  (ms and microseconds per context position; 3 reps per point)\n",
      "| model | variant | threads | tok/s at depths " + ", ".join(map(str, DEPTHS)) + " | a (ms) | b (µs/position) | R² |", "|---|---|---|---|---|---|---|"]
for m, (fn, bt) in MODELS.items():
    for v in VARIANTS:
        pts = sorted((r["depth"], st.mean(r["samples"])) for r in rows if r["model"] == m and r["variant"] == v and r["threads"] == bt)
        if len(pts) >= 4:
            a, b, r2 = fit([p[0] for p in pts], [1000 / p[1] for p in pts])
            md.append(f"| {m} | {v} | {bt} | " + " / ".join(f"{p[1]:.1f}" for p in pts) + f" | {a:.2f} | {b*1000:.2f} | {r2:.3f} |")
md.append("\n### Thread sensitivity of the context cost (base variant)\n")
md.append("| model | threads | tok/s d0 | tok/s d2048 | extra ms/token | µs/position |")
md.append("|---|---|---|---|---|---|")
for m, (fn, bt) in MODELS.items():
    for t in (2, bt, 8):
        d0 = [st.mean(r["samples"]) for r in rows if r["model"] == m and r["variant"] == "base" and r["threads"] == t and r["depth"] == 0]
        d2 = [st.mean(r["samples"]) for r in rows if r["model"] == m and r["variant"] == "base" and r["threads"] == t and r["depth"] == 2048]
        if d0 and d2:
            ex = 1000 / st.mean(d2) - 1000 / st.mean(d0)
            md.append(f"| {m} | {t} | {st.mean(d0):.1f} | {st.mean(d2):.1f} | {ex:.1f} | {ex/2048*1000:.2f} |")
open(os.path.join(ROOT, "results", "context_probe.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
print("\n".join(md))
