"""Descriptive statistics for every llama-bench configuration, straight from the raw per-repetition samples.

Reads results/raw/speed_<model>_{sweep,main}.jsonl (+ optional extra dirs given on the command line),
writes results/speed_stats.csv and prints markdown tables. Stdlib only.

Reported per configuration: n, mean, median, sample SD, CV%, min, max.
Context-drop rows: relative drop depth0 -> depth2048 with a Welch-style 95% interval (normal approx).
"""
import csv, glob, json, math, os, statistics as st, sys, collections

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RAW = os.path.join(ROOT, "results", "raw")


def load(pattern):
    out = []
    for f in sorted(glob.glob(pattern)):
        stage = "sweep" if f.endswith("_sweep.jsonl") else "main"
        name = os.path.basename(f)[len("speed_"):].rsplit("_", 1)[0]
        for l in open(f, encoding="utf-8"):
            r = json.loads(l)
            s = r["samples_ts"]
            out.append({"model": name, "stage": stage, "test": ("pp%d" % r["n_prompt"]) if r["n_gen"] == 0 else ("tg%d" % r["n_gen"]),
                        "threads": r["n_threads"], "depth": r.get("n_depth", 0), "n": len(s), "mean": st.mean(s), "median": st.median(s),
                        "sd": st.stdev(s) if len(s) > 1 else 0.0, "min": min(s), "max": max(s), "samples": s,
                        "model_bytes": r["model_size"]})
    return out


rows = load(os.path.join(RAW, "speed_*_sweep.jsonl")) + load(os.path.join(RAW, "speed_*_main.jsonl"))
for r in rows:
    r["cv"] = 100 * r["sd"] / r["mean"] if r["mean"] else 0.0

with open(os.path.join(ROOT, "results", "speed_stats.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["model", "stage", "test", "threads", "depth", "n", "mean", "median", "sd", "cv_pct", "min", "max", "samples"])
    for r in rows:
        w.writerow([r["model"], r["stage"], r["test"], r["threads"], r["depth"], r["n"], f"{r['mean']:.3f}", f"{r['median']:.3f}",
                    f"{r['sd']:.3f}", f"{r['cv']:.2f}", f"{r['min']:.2f}", f"{r['max']:.2f}", " ".join(f"{x:.2f}" for x in r["samples"])])

models = list(dict.fromkeys(r["model"] for r in rows))
ths = [1, 2, 3, 4, 5, 6, 8, 12, 16]

print("### tg64 thread sweep, depth 0: mean (median) +/- SD, tok/s, n=5 each\n")
print("| model | " + " | ".join(f"t={t}" for t in ths) + " |")
print("|---|" + "---|" * len(ths))
for m in models:
    cells = []
    for t in ths:
        x = [r for r in rows if r["model"] == m and r["stage"] == "sweep" and r["threads"] == t]
        cells.append(f"{x[0]['mean']:.1f} ({x[0]['median']:.1f}) ±{x[0]['sd']:.1f}" if x else "-")
    print(f"| {m} | " + " | ".join(cells) + " |")

print("\n### main stage (one depth per llama-bench call): mean / median / SD / CV% / min-max, n=5\n")
print("| model | threads | depth | test | mean | median | SD | CV% | min | max |")
print("|---|---|---|---|---|---|---|---|---|---|")
for r in rows:
    if r["stage"] == "main":
        print(f"| {r['model']} | {r['threads']} | {r['depth']} | {r['test']} | {r['mean']:.2f} | {r['median']:.2f} | {r['sd']:.2f} | {r['cv']:.1f} | {r['min']:.1f} | {r['max']:.1f} |")

print("\n### context drop tg128, depth 0 -> 2048 (same thread count)\n")
print("| model | threads | d0 mean | d2048 mean | drop % | approx 95% interval of drop % |")
print("|---|---|---|---|---|---|")
for m in models:
    for t in sorted({r["threads"] for r in rows if r["model"] == m and r["stage"] == "main"}):
        a = [r for r in rows if r["model"] == m and r["stage"] == "main" and r["threads"] == t and r["test"] == "tg128" and r["depth"] == 0]
        b = [r for r in rows if r["model"] == m and r["stage"] == "main" and r["threads"] == t and r["test"] == "tg128" and r["depth"] == 2048]
        if not a or not b:
            continue
        a, b = a[0], b[0]
        drop = 100 * (1 - b["mean"] / a["mean"])
        # delta method on ratio b/a
        se_ratio = (b["mean"] / a["mean"]) * math.sqrt((b["sd"] ** 2 / b["n"]) / b["mean"] ** 2 + (a["sd"] ** 2 / a["n"]) / a["mean"] ** 2)
        lo, hi = drop - 196 * se_ratio, drop + 196 * se_ratio
        print(f"| {m} | {t} | {a['mean']:.2f} | {b['mean']:.2f} | {drop:.1f} | {lo:.1f} to {hi:.1f} |")
