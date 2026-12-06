"""Variance study (measurement only): independent relaunches of llama-bench with ambient conditions logged.

For each (model, threads, depth) config, run L independent llama-bench launches (3 reps each) in a randomized
interleaved order (so thermal/clock/background drift is not confounded with config). Before each launch it records
CPU performance % (typeperf '\\Processor Information(_Total)\\% Processor Performance'), CPU utilisation and the
Defender (MsMpEng) CPU-time delta. Output: results/raw/variance_launches.jsonl and results/variance_study.md.

Run only when the machine is otherwise idle (after the quality evaluations).
"""
import json, os, random, statistics as st, subprocess, sys, tempfile, time, datetime

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
ENG = os.path.join(ROOT, "tools", "llama.cpp-b13024", "llama-bench.exe")
MODELS = {"smallthinker-4b-a0.6b-q4_0": "SmallThinker-4B-A0.6B-Instruct.Q4_0.gguf", "llama3.2-3b-q4km": "Llama-3.2-3B-Instruct-Q4_K_M.gguf",
          "qwen3.5-2b-q4km": "Qwen3.5-2B-Q4_K_M.gguf", "bitnet-2b4t-tq2_0": "bitnet-b1.58-2B-4T-TQ2_0.gguf"}
CONFIGS = [("smallthinker-4b-a0.6b-q4_0", 4), ("llama3.2-3b-q4km", 5), ("qwen3.5-2b-q4km", 4), ("bitnet-2b4t-tq2_0", 6)]
DEPTHS = [0, 2048]
LAUNCHES = int(sys.argv[1]) if len(sys.argv) > 1 else 5
out_path = os.path.join(ROOT, "results", "raw", "variance_launches.jsonl")


def ps(cmd):
    return subprocess.run(["powershell", "-NoProfile", "-Command", cmd], capture_output=True, text=True).stdout.strip()


def ambient():
    perf = ps("(Get-Counter '\\Processor Information(_Total)\\% Processor Performance','\\Processor Information(_Total)\\% Processor Utility' -SampleInterval 1 -MaxSamples 2).CounterSamples | ForEach-Object { [math]::Round($_.CookedValue,1) }").split()
    defender = ps("(Get-Process MsMpEng -ErrorAction SilentlyContinue).CPU")
    return {"perf_utility_samples": perf, "msmpeng_cpu_s": defender}


items = [(m, t, d, k) for (m, t) in CONFIGS for d in DEPTHS for k in range(LAUNCHES)]
random.Random(1).shuffle(items)
seq = 0
with open(out_path, "a", encoding="utf-8") as f:
    for (m, t, d, k) in items:
        amb = ambient()
        cmd = [ENG, "-m", os.path.join(ROOT, "models", MODELS[m]), "-p", "0", "-n", "128", "-d", str(d), "-t", str(t), "-r", "3", "-o", "json"]
        with tempfile.TemporaryFile("w+", encoding="utf-8") as fo, tempfile.TemporaryFile("w+", encoding="utf-8") as fe:
            subprocess.run(cmd, stdout=fo, stderr=fe)
            fo.seek(0)
            r = json.loads(fo.read())[0]
        seq += 1
        f.write(json.dumps({"seq": seq, "time": datetime.datetime.now().isoformat(timespec="seconds"), "model": m, "threads": t, "depth": d,
                            "samples": r["samples_ts"], "mean": st.mean(r["samples_ts"]), "ambient": amb}) + "\n")
        f.flush()
        print(seq, len(items), m, t, d, round(st.mean(r["samples_ts"]), 2), flush=True)

# ---- analysis ----
rows = [json.loads(l) for l in open(out_path, encoding="utf-8")]
md = ["### Independent-launch variance study (tg128, 3 reps per launch, randomized interleaved order)\n",
      "| model | threads | depth | launches | mean of launch means | median | SD between launches | CV% between | min–max | mean within-launch SD |", "|---|---|---|---|---|---|---|---|---|---|"]
for (m, t) in CONFIGS:
    for d in DEPTHS:
        rs = [r for r in rows if r["model"] == m and r["threads"] == t and r["depth"] == d]
        if len(rs) < 2:
            continue
        mu = [r["mean"] for r in rs]
        wi = st.mean(st.stdev(r["samples"]) for r in rs)
        md.append(f"| {m} | {t} | {d} | {len(rs)} | {st.mean(mu):.2f} | {st.median(mu):.2f} | {st.stdev(mu):.2f} | {100*st.stdev(mu)/st.mean(mu):.1f} | {min(mu):.1f}–{max(mu):.1f} | {wi:.2f} |")
md.append("\nPer-config context drop with between-launch uncertainty (drop = 1 - mean(d2048)/mean(d0)):\n")
md.append("| model | threads | drop % | worst-case drop % (best d2048 vs worst d0) | best-case drop % |")
md.append("|---|---|---|---|---|")
for (m, t) in CONFIGS:
    a = [r["mean"] for r in rows if r["model"] == m and r["threads"] == t and r["depth"] == 0]
    b = [r["mean"] for r in rows if r["model"] == m and r["threads"] == t and r["depth"] == 2048]
    if a and b:
        md.append(f"| {m} | {t} | {100*(1-st.mean(b)/st.mean(a)):.1f} | {100*(1-min(b)/max(a)):.1f}..{100*(1-max(b)/min(a)):.1f} | |")
open(os.path.join(ROOT, "results", "variance_study.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
print("\n".join(md))
