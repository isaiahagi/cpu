"""Phase 2 thread test: how does speed at depth 2048 change with thread count? SmallThinker-4B-A0.6B Q4_0, base flags
(default: flash attention auto, f16 KV cache), official llama.cpp b13024 llama-bench, tg128, 3 repeats per launch.

What it measures: how much more threads cut the added time per token at depth 2048 (ms per token at 2048 minus ms per
token at depth 0, same thread count, same block). This test measures how much more threads cut the added time at 2048.
It cannot tell compute from memory latency; that needs a cache-fit test or hardware counters. Reason: the split-KV attention
path divides the KV positions by thread count, so a latency limited kernel also scales about 1 over threads, and per-thread
cache fit changes between 2 and 4 threads (about 590 KB vs 295 KB per KV head at 2048 against 512 KB L2).
Known limits: no thread pinning, clock speed changes with thread count, masked tail in the last KV chunk.

Design: threads 2, 4, 6, 8. 3 blocks. Every block has 10 cells in a fresh random order (seed 23): depth 2048 and depth 0 at
each of the 4 thread counts, plus depth 8192 at 4 and 8 threads (one launch each per block). A throwaway warm-up (depth 2048,
4 threads, saved with warmup=true) comes first in each block. Per-launch value = median of the 3 repeats (mean also shown).
stderr of every launch is saved to results/raw/phase2_stderr/ (llama-bench silences llama logs without -v, so the "resolve_fused_ops ... enabled"
line is NOT expected in these timed runs; -v is not used because it changes log level. Flash attention resolution is checked after the run with separate short -v calls, see the notes in the report).
Writes results/raw/phase2_threads_launches.jsonl and results/phase2_thread_test.md (filtered on run_id).
Run only after ctx_test.py has finished (nothing else may use the CPU).

usage: thread_test.py            run and write the report
       thread_test.py report [run_id]
"""
import datetime, json, os, random, re, statistics as st, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
ENG = os.path.join(ROOT, "tools", "llama.cpp-b13024", "llama-bench.exe")
MODEL = os.path.join(ROOT, "models", "SmallThinker-4B-A0.6B-Instruct.Q4_0.gguf")
THREADS = [2, 4, 6, 8]
BLOCKS = 3
OUT = os.path.join(ROOT, "results", "raw", "phase2_threads_launches.jsonl")
ERRDIR = os.path.join(ROOT, "results", "raw", "phase2_stderr")
MD = os.path.join(ROOT, "results", "phase2_thread_test.md")
REPORT_ONLY = len(sys.argv) > 1 and sys.argv[1] == "report"
RUN_ID = sys.argv[2] if REPORT_ONLY and len(sys.argv) > 2 else datetime.datetime.now().strftime("thr%Y%m%dT%H%M%S")


def launch(depth, t):
    cmd = [ENG, "-m", MODEL, "-p", "0", "-n", "128", "-d", str(depth), "-t", str(t), "-r", "3", "-o", "json"]
    t0 = datetime.datetime.now()
    with tempfile.TemporaryFile("w+", encoding="utf-8", errors="replace") as fo, tempfile.TemporaryFile("w+", encoding="utf-8", errors="replace") as fe:
        r = subprocess.run(cmd, stdout=fo, stderr=fe)
        fo.seek(0)
        fe.seek(0)
        txt, err = fo.read(), fe.read()
        if r.returncode != 0 or not txt.strip():
            raise SystemExit(f"launch failed (code {r.returncode}): {err[-500:]}")
    return json.loads(txt)[0], err, t0, datetime.datetime.now()


if not REPORT_ONLY:
    os.makedirs(ERRDIR, exist_ok=True)
    rng = random.Random(23)
    seq = 0
    with open(OUT, "a", encoding="utf-8") as f:
        for b in range(1, BLOCKS + 1):
            cells = [(d, t) for d in (2048, 0) for t in THREADS] + [(8192, 4), (8192, 8)]
            rng.shuffle(cells)
            plan = [(0, 2048, 4, True)] + [(p, d, t, False) for p, (d, t) in enumerate(cells, 1)]
            for pos, d, t, warm in plan:
                j, err, t0, t1 = launch(d, t)
                seq += 1
                s = j["samples_ts"]
                ef = os.path.join(ERRDIR, f"{RUN_ID}_seq{seq:02d}.txt")
                open(ef, "w", encoding="utf-8").write(err)
                fused = bool(re.search(r"resolve_fused_ops.*enabled", err, re.I))
                keep = [ln.strip() for ln in err.splitlines() if re.search(r"load_backend|n_ctx|resolve_fused_ops", ln)]
                f.write(json.dumps({"run_id": RUN_ID, "seq": seq, "block": b, "position": pos, "warmup": warm, "depth": d, "threads": t,
                                    "start": t0.isoformat(timespec="seconds"), "end": t1.isoformat(timespec="seconds"),
                                    "flash_attn": j.get("flash_attn"), "type_k": j.get("type_k"), "type_v": j.get("type_v"), "n_depth": j.get("n_depth"),
                                    "n_prompt": j.get("n_prompt"), "n_gen": j.get("n_gen"), "n_threads": j.get("n_threads"), "build_commit": j.get("build_commit"),
                                    "stderr_file": os.path.relpath(ef, ROOT).replace("\\", "/"), "flash_attn_resolved_in_stderr": fused, "stderr_key_lines": keep,
                                    "samples": s, "mean": st.mean(s), "median": st.median(s)}) + "\n")
                f.flush()
                print(seq, "block", b, "pos", pos, "warmup" if warm else "", d, "threads", t, "median", round(st.median(s), 2), "fused_line_in_stderr", fused, flush=True)

allrows = [r for r in (json.loads(l) for l in open(OUT, encoding="utf-8")) if r.get("run_id") == RUN_ID]
rows = [r for r in allrows if not r["warmup"]]
get = lambda d, t, key="median": [r[key] for r in rows if r["depth"] == d and r["threads"] == t]
md = ["### Phase 2 thread test: speed vs thread count (base flags, SmallThinker Q4_0, tg128)\n",
      f"Run id: {RUN_ID}. Official llama.cpp b13024 llama-bench, default flags, 3 repeats per launch. 3 blocks; every block has 10 cells (depth 2048 and depth 0 x threads 2, 4, 6, 8, plus depth 8192 at 4 and 8 threads) in random order, after a throwaway warm-up. Per-launch value = median of the 3 repeats.",
      "Only 3 blocks, so every number below rests on 3 launches. 3 blocks cannot show a small change. Treat the added time column as rough. No thread pinning was used, the clock speed can change with thread count, and the last KV chunk has a masked tail.\n",
      "| threads | context | launches | mean tok/s | median | SD | min to max | ms per token |", "|---|---|---|---|---|---|---|---|"]
for t in THREADS:
    for d in (2048, 0, 8192):
        v = get(d, t)
        if v:
            md.append(f"| {t} | {d} | {len(v)} | {st.mean(v):.2f} | {st.median(v):.2f} | {st.stdev(v) if len(v) > 1 else 0:.2f} | {min(v):.1f} to {max(v):.1f} | {1000/st.mean(v):.1f} |")
md += ["\n### Added time per token at 2048 (ms per token at 2048 minus ms per token at depth 0; calculated)\n",
       "This measures how much more threads cut the added time at 2048. It cannot tell compute from memory latency; that needs a cache-fit test or hardware counters. A latency limited kernel would also fall about 1 over threads, because the split-KV attention divides the KV positions by thread count, and the per-thread KV block may fit in L2 at 4 threads but not at 2.\n",
       "Added ms is computed inside each block (2048 launch minus depth 0 launch of the same block and thread count), then summarised over the 3 blocks.\n",
       "| threads | added ms block 1 | block 2 | block 3 | mean | SD | min to max | mean added ms times threads |", "|---|---|---|---|---|---|---|---|"]
for t in THREADS:
    adds = []
    for b in (1, 2, 3):
        a = [r["median"] for r in rows if r["block"] == b and r["depth"] == 2048 and r["threads"] == t]
        z = [r["median"] for r in rows if r["block"] == b and r["depth"] == 0 and r["threads"] == t]
        adds.append(1000 / a[0] - 1000 / z[0] if a and z else None)
    ok = [x for x in adds if x is not None]
    if ok:
        cell = lambda x: "-" if x is None else f"{x:+.1f}"
        md.append(f"| {t} | {cell(adds[0])} | {cell(adds[1])} | {cell(adds[2])} | {st.mean(ok):+.1f} | {st.stdev(ok) if len(ok) > 1 else 0:.1f} | {min(ok):+.1f} to {max(ok):+.1f} | {st.mean(ok)*t:.1f} |")
md += ["\nCaveat: the added time is a small difference of two larger numbers and depth 0 speed can be noisy at high thread counts. Weight steps also change with thread count, which is why the subtraction is needed.\n",
       "### Every launch (warm-ups marked)\n", "| seq | block | pos | warmup | threads | context | start | end | repeats | median | mean | flash_attn (request) | n_threads reported |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
for r in allrows:
    md.append(f"| {r['seq']} | {r['block']} | {r['position']} | {'yes' if r['warmup'] else ''} | {r['threads']} | {r['depth']} | {r['start']} | {r['end']} | {', '.join(f'{x:.1f}' for x in r['samples'])} | {r['median']:.2f} | {r['mean']:.2f} | {r['flash_attn']} | {r['n_threads']} |")
md.append("\nRaw per launch data: results/raw/phase2_threads_launches.jsonl (filter on the run_id above). stderr of each launch: results/raw/phase2_stderr/.")
open(MD, "w", encoding="utf-8").write("\n".join(md) + "\n")
print("\n".join(md))
