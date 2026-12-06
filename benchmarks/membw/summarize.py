"""Summarise membw runs into markdown tables (stdout). Stdlib only.

Reads results/raw/membw_sweep_run*.jsonl (3 independent process launches) and the probe/sustain files.
"""
import glob, json, os, statistics as st, collections

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
raw = os.path.join(ROOT, "results", "raw")

runs = collections.defaultdict(list)  # (mode, threads) -> [run means]
sd_in = collections.defaultdict(list)
for f in sorted(glob.glob(os.path.join(raw, "membw_sweep_run*.jsonl"))):
    for l in open(f, encoding="utf-8"):
        j = json.loads(l)
        runs[(j["mode"], j["threads"])].append(j["gbps_mean"])
        sd_in[(j["mode"], j["threads"])].append(j["gbps_sd"])

modes = ["read", "write_nt", "write_rfo", "copy"]
threads = sorted({t for _, t in runs})
print("| threads | " + " | ".join(modes) + " |")
print("|---|" + "---|" * len(modes))
for t in threads:
    cells = []
    for m in modes:
        v = runs.get((m, t))
        if not v:
            cells.append("-")
            continue
        cells.append(f"{st.mean(v):.1f} ({min(v):.1f}-{max(v):.1f})")
    print(f"| {t} | " + " | ".join(cells) + " |")
print("\n(GB/s, decimal; mean of 3 process launches x 20 passes of 1 GiB; range of launch means in parentheses)")

print("\nPattern/stream probe (read, 1 GiB, 20 passes, single launch):")
for name in ("membw_pattern_probe.jsonl", "membw_streams_probe.jsonl"):
    p = os.path.join(raw, name)
    if os.path.exists(p):
        print(f"\n{name}")
        for l in open(p, encoding="utf-8"):
            j = json.loads(l)
            print(f"  pattern={j.get('pattern','partition'):<10} stagger={j.get('stagger',0):<6} streams/thread={j.get('streams',1)} threads={j['threads']:<2} {j['gbps_mean']:.1f} +/- {j['gbps_sd']:.1f}")

p = os.path.join(raw, "membw_sustain_60s.jsonl")
if os.path.exists(p):
    by = collections.defaultdict(list)
    for l in open(p, encoding="utf-8"):
        j = json.loads(l)
        by[j["threads"]].append(j["gbps"])
    print("\nSustained read, ~60 s:")
    for t, g in sorted(by.items()):
        print(f"  threads={t}: {len(g)} s, mean {st.mean(g):.2f}, min {min(g):.2f}, max {max(g):.2f}, first10 {st.mean(g[:10]):.2f}, last10 {st.mean(g[-10:]):.2f}")
