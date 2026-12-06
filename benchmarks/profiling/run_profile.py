"""Profiling driver (measurement only). Run on an otherwise idle machine.

Stage "parity" (hard gate P0): official release llama-bench vs our unmodified self-build vs the instrumented build with profiling OFF
and ON, tg128 at depth 0 and 2048, N independent launches in randomized interleaved order.
  Gate: median(self-build uninstrumented) within +/-5% of median(official) for every config, else STOP and report.
  Overhead: instrumented ON vs instrumented OFF.

Stage "profile" (P1-P4): instrumented build with GGML_CPU_OPPROF=1 (warm-up decode graph skipped), per model x depth x variant,
independent launches; raw JSON appended to results/raw/opprof_runs.jsonl; summary in results/opprof_summary.md.

usage: run_profile.py parity|profile|summarize [launches]
"""
import json, os, random, statistics as st, subprocess, sys, tempfile, datetime

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
OFFICIAL = os.path.join(ROOT, "tools", "llama.cpp-b13024", "llama-bench.exe")
SELF = os.path.join(ROOT, "tools", "build", "uninstrumented", "bin", "llama-bench.exe")
OPP = os.path.join(ROOT, "tools", "build", "opprof", "bin", "llama-bench.exe")
MODELS = {"smallthinker-4b-a0.6b-q4_0": ("SmallThinker-4B-A0.6B-Instruct.Q4_0.gguf", 4), "llama3.2-3b-q4km": ("Llama-3.2-3B-Instruct-Q4_K_M.gguf", 5),
          "qwen3.5-2b-q4km": ("Qwen3.5-2B-Q4_K_M.gguf", 4), "qwen3-4b-inst-q4km": ("Qwen3-4B-Instruct-Q4_K_M.gguf", 6)}
RAW = os.path.join(ROOT, "results", "raw")
mode = sys.argv[1] if len(sys.argv) > 1 else "summarize"
N = int(sys.argv[2]) if len(sys.argv) > 2 else 5


def bench(exe, model, threads, depth, extra=(), env=None, reps=3):
    cmd = [exe, "-m", os.path.join(ROOT, "models", MODELS[model][0]), "-p", "0", "-n", "128", "-d", str(depth), "-t", str(threads), "-r", str(reps), "-o", "json", *extra]
    e = dict(os.environ)
    if env:
        e.update(env)
    with tempfile.TemporaryFile("w+", encoding="utf-8") as fo, tempfile.TemporaryFile("w+", encoding="utf-8") as fe:
        subprocess.run(cmd, stdout=fo, stderr=fe, env=e)
        fo.seek(0)
        return json.loads(fo.read())[0]["samples_ts"]


def run_parity():
    # short research cycle: SmallThinker d0/d2048 + Llama-3.2-3B d0 (Llama d2048 dropped to save ~10 min)
    configs = [("smallthinker-4b-a0.6b-q4_0", 4, d) for d in (0, 2048)] + [("llama3.2-3b-q4km", 5, 0)]
    builds = {"official": (OFFICIAL, None), "selfbuild": (SELF, None), "opprof_off": (OPP, None),
              "opprof_on": (OPP, {"GGML_CPU_OPPROF": "1", "GGML_CPU_OPPROF_SKIP_DECODE": "1", "GGML_CPU_OPPROF_OUT": os.path.join(tempfile.gettempdir(), "opp_parity.json")})}
    items = [(c, b, k) for c in configs for b in builds for k in range(N)]
    random.Random(7).shuffle(items)
    out = os.path.join(RAW, "parity_launches.jsonl")
    with open(out, "a", encoding="utf-8") as f:
        for i, ((m, t, d), b, k) in enumerate(items, 1):
            exe, env = builds[b]
            s = bench(exe, m, t, d, env=env)
            f.write(json.dumps({"seq": i, "time": datetime.datetime.now().isoformat(timespec="seconds"), "model": m, "threads": t, "depth": d, "build": b, "samples": s, "mean": st.mean(s)}) + "\n"); f.flush()
            print(i, len(items), m, d, b, round(st.mean(s), 2), flush=True)
    summarize_parity()


def summarize_parity():
    rows = [json.loads(l) for l in open(os.path.join(RAW, "parity_launches.jsonl"), encoding="utf-8")]
    md = ["### P0 parity gate: tg128 tok/s, median of launch means (n launches x 3 reps)\n",
          "| model | threads | depth | official | self-build | self/official | opprof off | off/official | opprof ON | ON/off (overhead) | CV% between launches (official) | gate (self within ±5%) |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    ok_all = True
    for (m, t, d) in sorted({(r["model"], r["threads"], r["depth"]) for r in rows}):
        med = {}
        cv = None
        for b in ("official", "selfbuild", "opprof_off", "opprof_on"):
            v = [r["mean"] for r in rows if r["model"] == m and r["depth"] == d and r["build"] == b]
            med[b] = st.median(v) if v else float("nan")
            if b == "official" and len(v) > 1:
                cv = 100 * st.stdev(v) / st.mean(v)
        r1 = med["selfbuild"] / med["official"]; ok = abs(r1 - 1) <= 0.05; ok_all &= ok
        md.append(f"| {m} | {t} | {d} | {med['official']:.2f} | {med['selfbuild']:.2f} | {r1:.3f} | {med['opprof_off']:.2f} | {med['opprof_off']/med['official']:.3f} | {med['opprof_on']:.2f} | {med['opprof_on']/med['opprof_off']:.3f} | {cv:.1f} | {'PASS' if ok else 'FAIL'} |")
    md.append("\n### Between-launch statistics per build (mean of launch means; each launch = 3 reps)\n")
    md.append("| model | depth | build | launches | mean | median | SD | CV% | min–max |")
    md.append("|---|---|---|---|---|---|---|---|---|")
    for (m, t, d) in sorted({(r["model"], r["threads"], r["depth"]) for r in rows}):
        for b in ("official", "selfbuild", "opprof_off", "opprof_on"):
            v = [r["mean"] for r in rows if r["model"] == m and r["depth"] == d and r["build"] == b]
            if len(v) > 1:
                md.append(f"| {m} | {d} | {b} | {len(v)} | {st.mean(v):.2f} | {st.median(v):.2f} | {st.stdev(v):.2f} | {100*st.stdev(v)/st.mean(v):.1f} | {min(v):.1f}–{max(v):.1f} |")
    md.append(f"\n**Overall gate: {'PASS' if ok_all else 'FAIL'}**")
    open(os.path.join(ROOT, "results", "parity_gate.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
    print("\n".join(md))


def run_profile():
    jobs = []
    # short research cycle: SmallThinker at 0/2048/8192, Llama-3.2-3B and Qwen3.5-2B at 0/2048, SmallThinker with flash attention off
    plan = [("smallthinker-4b-a0.6b-q4_0", (0, 2048, 8192), "fa_auto", []), ("llama3.2-3b-q4km", (0, 2048), "fa_auto", []),
            ("qwen3.5-2b-q4km", (0, 2048), "fa_auto", []), ("smallthinker-4b-a0.6b-q4_0", (0, 2048), "fa0", ["-fa", "0"])]
    for m, depths, var, extra in plan:
        t = MODELS[m][1]
        for d in depths:
            for k in range(N):
                jobs.append((m, t, d, var, extra, k))
    random.Random(11).shuffle(jobs)
    out = os.path.join(RAW, "opprof_runs.jsonl")
    with open(out, "a", encoding="utf-8") as f:
        for i, (m, t, d, var, extra, k) in enumerate(jobs, 1):
            tmp = os.path.join(tempfile.gettempdir(), "opp_run.json")
            if os.path.exists(tmp):
                os.remove(tmp)
            s = bench(OPP, m, t, d, extra=extra, env={"GGML_CPU_OPPROF": "1", "GGML_CPU_OPPROF_SKIP_DECODE": "1", "GGML_CPU_OPPROF_OUT": tmp})
            prof = json.loads(open(tmp, encoding="utf-8").readline()) if os.path.exists(tmp) else None
            f.write(json.dumps({"seq": i, "time": datetime.datetime.now().isoformat(timespec="seconds"), "model": m, "threads": t, "depth": d, "variant": var,
                                "samples": s, "mean": st.mean(s), "prof": prof}) + "\n"); f.flush()
            print(i, len(jobs), m, d, var, round(st.mean(s), 2), flush=True)
    summarize_profile()


def summarize_profile():
    rows = [json.loads(l) for l in open(os.path.join(RAW, "opprof_runs.jsonl"), encoding="utf-8")]
    md = []
    for var in ("fa_auto", "fa0"):
        for m in MODELS:
            rs = [r for r in rows if r["model"] == m and r["variant"] == var and r["prof"]]
            depths = sorted({r["depth"] for r in rs})
            if not depths:
                continue
            per = {}  # depth -> bucket -> list of (wall_ms, comp_ms, wait_ms, imb_ms, bytes_MB) per graph
            tot = {}
            for r in rs:
                ph = r["prof"]["phases"][0]
                g = ph["graphs"]
                if not g:
                    continue
                tot.setdefault(r["depth"], []).append(ph["graph_ns_thread0"] / g / 1e6)
                for b in ph["buckets"]:
                    wall = (b["comp_ns_mean"] + b["wait_ns_mean"]) / g / 1e6
                    per.setdefault(r["depth"], {}).setdefault(b["name"], []).append((wall, b["comp_ns_mean"] / g / 1e6, b["wait_ns_mean"] / g / 1e6,
                                                                                   (b["comp_ns_max"] - b["comp_ns_min"]) / g / 1e6, b["bytes_thread0"] / g / 1e6))
            names = sorted({n for d in per.values() for n in d}, key=lambda n: -max(st.mean([x[0] for x in per[d][n]]) for d in per if n in per[d]))
            md.append(f"\n### {m} ({var}, threads {MODELS[m][1]}): ms per decode token by operation bucket (mean over {len(tot.get(depths[0], []))} launches)\n")
            hdr = "| bucket | " + " | ".join(f"d={d} wall ms" for d in depths) + " | Δ(max depth − 0) ms | share of Δ | GB/s @d0 | GB/s @max | bytes MB @max | wait ms @max | thread imbalance ms @max |"
            md += [hdr, "|---|" + "---|" * (len(depths) + 8)]
            dmax = depths[-1]
            total_delta = st.mean(tot[dmax]) - st.mean(tot[0]) if 0 in tot and dmax in tot else float("nan")
            for n in names[:12]:
                w = {d: st.mean([x[0] for x in per[d][n]]) if n in per[d] else 0.0 for d in depths}
                by = {d: st.mean([x[4] for x in per[d][n]]) if n in per[d] else 0.0 for d in depths}
                gb = lambda d: (by[d] / 1000 / (w[d] / 1000)) if w[d] > 0 and by[d] > 0 else float("nan")
                dl = w[dmax] - w[0]
                wait = st.mean([x[2] for x in per[dmax][n]]) if n in per[dmax] else 0.0
                imb = st.mean([x[3] for x in per[dmax][n]]) if n in per[dmax] else 0.0
                md.append(f"| {n} | " + " | ".join(f"{w[d]:.2f}" for d in depths) + f" | {dl:+.2f} | {100*dl/total_delta:.0f}% | {gb(0):.1f} | {gb(dmax):.1f} | {by[dmax]:.0f} | {wait:.2f} | {imb:.2f} |")
            md.append("| **graph total (thread 0)** | " + " | ".join(f"{st.mean(tot[d]):.2f}" for d in depths) + f" | {total_delta:+.2f} | 100% | | | | | |")
            md.append("| llama-bench tok/s -> ms/token | " + " | ".join(f"{1000/st.mean([r['mean'] for r in rs if r['depth']==d]):.2f}" for d in depths) + " | | | | | | | |")
    open(os.path.join(ROOT, "results", "opprof_summary.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
    print("\n".join(md))


if mode == "parity":
    run_parity()
elif mode == "profile":
    run_profile()
elif mode == "summarize":
    for fn in (summarize_parity, summarize_profile):
        try:
            fn()
        except FileNotFoundError:
            pass
