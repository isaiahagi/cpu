"""Confirmation test: flash attention on (llama.cpp default) vs off (-fa 0), official release build.

Independent launches in a random interleaved order, so heat, background work and drift hit both settings equally.
Writes results/raw/fa_confirm_launches.jsonl and results/fa_confirmation.md.

usage: fa_confirm.py [launches]
"""
import datetime, json, os, random, statistics as st, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
ENG = os.path.join(ROOT, "tools", "llama.cpp-b13024", "llama-bench.exe")
MODELS = {"smallthinker-4b-a0.6b-q4_0": ("SmallThinker-4B-A0.6B-Instruct.Q4_0.gguf", 4), "llama3.2-3b-q4km": ("Llama-3.2-3B-Instruct-Q4_K_M.gguf", 5)}
CONFIGS = [("smallthinker-4b-a0.6b-q4_0", 0), ("smallthinker-4b-a0.6b-q4_0", 2048), ("smallthinker-4b-a0.6b-q4_0", 8192), ("llama3.2-3b-q4km", 2048)]
N = int(sys.argv[1]) if len(sys.argv) > 1 else 4
out = os.path.join(ROOT, "results", "raw", "fa_confirm_launches.jsonl")

items = [(m, d, fa, k) for (m, d) in CONFIGS for fa in ("default", "fa0") for k in range(N)]
random.Random(21).shuffle(items)
with open(out, "a", encoding="utf-8") as f:
    for i, (m, d, fa, k) in enumerate(items, 1):
        fn, t = MODELS[m]
        cmd = [ENG, "-m", os.path.join(ROOT, "models", fn), "-p", "0", "-n", "128", "-d", str(d), "-t", str(t), "-r", "3", "-o", "json"] + (["-fa", "0"] if fa == "fa0" else [])
        with tempfile.TemporaryFile("w+", encoding="utf-8") as fo, tempfile.TemporaryFile("w+", encoding="utf-8") as fe:
            subprocess.run(cmd, stdout=fo, stderr=fe)
            fo.seek(0)
            s = json.loads(fo.read())[0]["samples_ts"]
        f.write(json.dumps({"seq": i, "time": datetime.datetime.now().isoformat(timespec="seconds"), "model": m, "threads": t, "depth": d, "fa": fa, "samples": s, "mean": st.mean(s)}) + "\n")
        f.flush()
        print(i, len(items), m, d, fa, round(st.mean(s), 2), flush=True)

rows = [json.loads(l) for l in open(out, encoding="utf-8")]
md = ["### Flash attention on (default) vs off (-fa 0): tokens per second, official build, random interleaved order\n",
      "Each launch is a separate program run with 3 repeats. Numbers are the mean, median and SD of the launch averages.\n",
      "| model | threads | context | setting | launches | mean | median | SD | min to max |", "|---|---|---|---|---|---|---|---|---|"]
summary = []
for (m, d) in CONFIGS:
    res = {}
    for fa in ("default", "fa0"):
        v = [r["mean"] for r in rows if r["model"] == m and r["depth"] == d and r["fa"] == fa]
        if not v:
            continue
        res[fa] = v
        md.append(f"| {m} | {MODELS[m][1]} | {d} | {'flash attention on' if fa == 'default' else 'flash attention off'} | {len(v)} | {st.mean(v):.2f} | {st.median(v):.2f} | {st.stdev(v) if len(v) > 1 else 0:.2f} | {min(v):.1f} to {max(v):.1f} |")
    if len(res) == 2:
        ratio = st.mean(res["fa0"]) / st.mean(res["default"])
        sep = min(res["fa0"]) > max(res["default"]) if ratio > 1 else max(res["fa0"]) < min(res["default"])
        summary.append(f"- {m}, context {d}: flash attention off is {100*(ratio-1):+.1f}% (mean of launch means). The ranges {'do not overlap' if sep else 'overlap'}.")
md.append("\n" + "\n".join(summary))
open(os.path.join(ROOT, "results", "fa_confirmation.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
print("\n".join(md))
