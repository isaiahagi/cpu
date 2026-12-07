"""Phase 3: blocked, randomized A/B speed runner for llama-bench (tokens per second, tg only).

One JSON spec describes the cells (model file, program, extra flags, environment variables) and the comparisons to make.
Design (same rules as phase 2): every launch is a separate program run. The run is split into blocks. At the start of each block
there is one throwaway warm-up launch per distinct (program, model) at the deepest depth. Then every (cell, depth) pair runs once in a
fresh random order. Per-launch value = median of the repeats (-r). Each comparison is declared in the spec BEFORE the run:
Welch 95 percent interval of the difference, exact Mann-Whitney p, and the project rule: "clear" only if the interval excludes zero AND
the two launch ranges do not overlap. The CPU load of the machine just before each launch is recorded so noisy launches can be seen.

spec example (JSON):
{ "name": "head", "threads": 4, "depths": [0, 2048], "blocks": 5, "reps": 3, "n_gen": 128, "seed": 11,
  "engine": "tools/llama.cpp-b13024/llama-bench.exe",
  "cells": [ {"id": "orig", "model": "models/SmallThinker-4B-A0.6B-Instruct.Q4_0.gguf"},
             {"id": "fa0",  "model": "models/SmallThinker-4B-A0.6B-Instruct.Q4_0.gguf", "args": ["-fa", "0"]},
             {"id": "gqa",  "engine": "tools/build/gqa/bin/llama-bench.exe", "model": "...", "env": {"GGML_FA_GQA": "1"}} ],
  "compare": [["orig", "fa0"], ["orig", "gqa"]] }
Cell fields: id, model, engine (optional, default spec engine), threads (optional), args (optional list), env (optional dict).

usage: speed_ab.py SPEC.json            run and write the report
       speed_ab.py SPEC.json report RUN_ID
       speed_ab.py SPEC.json plan        print the launch plan only
Writes results/raw/phase3_<name>_launches.jsonl and results/phase3_<name>.md.
"""
import datetime, json, os, random, statistics as st, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))  # session2/exp_topk -> project root
sys.path.insert(0, os.path.join(ROOT, "benchmarks", "phase2"))
import stats_helpers as sh

spec_path = sys.argv[1]
SPEC = json.load(open(spec_path, encoding="utf-8"))
MODE = sys.argv[2] if len(sys.argv) > 2 else "run"
NAME = SPEC["name"]
CELLS = {c["id"]: c for c in SPEC["cells"]}
DEPTHS = SPEC["depths"]
BLOCKS = SPEC.get("blocks", 5)
REPS = SPEC.get("reps", 3)
NGEN = SPEC.get("n_gen", 128)
THREADS = SPEC.get("threads", 4)
OUT = os.path.join(HERE, f"{NAME}_launches.jsonl")
MD = os.path.join(HERE, f"report_{NAME}.md")
RUN_ID = sys.argv[3] if MODE == "report" and len(sys.argv) > 3 else datetime.datetime.now().strftime(f"{NAME}%Y%m%dT%H%M%S")


def path(p):
    return p if os.path.isabs(p) else os.path.join(ROOT, p)


def cpu_load():
    try:
        r = subprocess.run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).LoadPercentage"], capture_output=True, text=True, timeout=20)
        return float(r.stdout.strip().splitlines()[0])
    except Exception:
        return None


def launch(cell, depth, reps):
    c = CELLS[cell]
    eng = path(c.get("engine", SPEC["engine"]))
    t = c.get("threads", THREADS)
    cmd = [eng, "-m", path(c["model"]), "-p", "0", "-n", str(NGEN), "-d", str(depth), "-t", str(t), "-r", str(reps), "-o", "json"] + c.get("args", [])
    env = dict(os.environ); env.update({k: str(v) for k, v in c.get("env", {}).items()})
    load = cpu_load()
    t0 = datetime.datetime.now()
    with tempfile.TemporaryFile("w+", encoding="utf-8", errors="replace") as fo, tempfile.TemporaryFile("w+", encoding="utf-8", errors="replace") as fe:
        r = subprocess.run(cmd, stdout=fo, stderr=fe, env=env)
        fo.seek(0); fe.seek(0)
        txt, err = fo.read(), fe.read()
        if r.returncode != 0 or not txt.strip():
            raise SystemExit(f"launch failed ({cell}, depth {depth}, code {r.returncode}): {err[-600:]}")
    # the effective GGML_FA_* switches (from the cell, or inherited from the parent shell) are recorded with every launch, so they show in the data
    return json.loads(txt)[0], t0, datetime.datetime.now(), load, {k: v for k, v in sorted(env.items()) if k.startswith("GGML_FA") or k.startswith("LLAMA_PRUNED")}


def cell_depths(c):
    return CELLS[c].get("depths", DEPTHS)  # a cell may list its own depths (slow models skip the long contexts)


def plan(rng):
    seq = []
    combos = [(c, d) for c in CELLS for d in cell_depths(c)]
    for b in range(1, BLOCKS + 1):
        warm = sorted({(CELLS[c].get("engine", SPEC["engine"]), CELLS[c]["model"]) for c in CELLS})
        for eng, model in warm:
            cell = next(c for c in CELLS if CELLS[c]["model"] == model and CELLS[c].get("engine", SPEC["engine"]) == eng)
            seq.append((b, 0, cell, max(cell_depths(cell)), True))
        order = combos[:]
        rng.shuffle(order)
        for p, (c, d) in enumerate(order, 1):
            seq.append((b, p, c, d, False))
    return seq


if MODE == "plan":
    pl = plan(random.Random(SPEC.get("seed", 11)))
    print(len(pl), "launches,", sum(1 for x in pl if not x[4]), "measured")
    for x in pl[:40]:
        print(x)
    raise SystemExit

if MODE == "run":
    rng = random.Random(SPEC.get("seed", 11))
    seqn = 0
    with open(OUT, "a", encoding="utf-8") as f:
        for (b, pos, cell, depth, warm) in plan(rng):
            j, t0, t1, load, fa_env = launch(cell, depth, 1 if warm else REPS)
            seqn += 1
            sm = j["samples_ts"]
            f.write(json.dumps({"run_id": RUN_ID, "seq": seqn, "block": b, "position": pos, "warmup": warm, "cell": cell, "depth": depth, "threads": CELLS[cell].get("threads", THREADS),
                                "engine": CELLS[cell].get("engine", SPEC["engine"]), "args": CELLS[cell].get("args", []), "fa_env": fa_env,
                                "start": t0.isoformat(timespec="seconds"), "end": t1.isoformat(timespec="seconds"), "cpu_load_before": load,
                                "flash_attn": j.get("flash_attn"), "type_k": j.get("type_k"), "type_v": j.get("type_v"), "n_depth": j.get("n_depth"), "n_threads": j.get("n_threads"),
                                "build_commit": j.get("build_commit"), "model_filename": os.path.basename(j.get("model_filename", "")), "samples": sm,
                                "mean": st.mean(sm), "median": st.median(sm)}) + "\n")
            f.flush()
            print(seqn, "block", b, "pos", pos, "WARM" if warm else "", cell, "d", depth, "median", round(st.median(sm), 2), "load", load, flush=True)

rows = [r for r in (json.loads(l) for l in open(OUT, encoding="utf-8")) if r.get("run_id") == RUN_ID]
meas = [r for r in rows if not r["warmup"]]
get = lambda c, d: [r["median"] for r in meas if r["cell"] == c and r["depth"] == d]
md = [f"### Phase 3 speed A/B: {NAME} (tokens per second, tg{NGEN})\n",
      f"Run id: {RUN_ID}. llama-bench, {REPS} repeats per launch, {BLOCKS} blocks. Each block: one throwaway warm-up per distinct (program, model) at the deepest depth, then every (cell, depth) once in random order (seed {SPEC.get('seed', 11)}). Per-launch value = median of the repeats.\n",
      "| cell | depth | launches | mean | median | SD | min to max | ms per token |", "|---|---|---|---|---|---|---|---|"]
for c in CELLS:
    for d in DEPTHS:
        v = get(c, d)
        if v:
            md.append(f"| {c} | {d} | {len(v)} | {st.mean(v):.2f} | {st.median(v):.2f} | {st.stdev(v) if len(v) > 1 else 0:.2f} | {min(v):.1f} to {max(v):.1f} | {1000 / st.mean(v):.2f} |")
md += ["\n### Comparisons (declared in the spec before the run)\n", "| depth | base | test | mean diff | percent of base | 95 percent interval (percent of base) | Mann-Whitney p | ranges | verdict |", "|---|---|---|---|---|---|---|---|---|"]
for d in DEPTHS:
    for a, b in SPEC.get("compare", []):
        x, y = get(a, d), get(b, d)
        if len(x) < 2 or len(y) < 2:
            continue
        diff, lo, hi, df = sh.welch(x, y)
        p = sh.mann_whitney_exact(x, y) if len(x) + len(y) <= 24 else float("nan")
        bm = st.mean(x)
        overlap = not (min(y) > max(x) or max(y) < min(x))
        clear = (lo > 0 or hi < 0) and not overlap
        md.append(f"| {d} | {a} | {b} | {diff:+.2f} | {100 * diff / bm:+.1f}% | {100 * lo / bm:+.1f}% to {100 * hi / bm:+.1f}% | {p:.3f} | {'overlap' if overlap else 'no overlap'} | {'clear' if clear else 'not clear'} |")
loads = [r["cpu_load_before"] for r in meas if r.get("cpu_load_before") is not None]
if loads:
    md.append(f"\nCPU load of the whole machine just before each measured launch (percent): median {st.median(loads):.0f}, max {max(loads):.0f}. Launches with load above 30: {[r['seq'] for r in meas if (r.get('cpu_load_before') or 0) > 30] or 'none'}.")
bad = [r["seq"] for r in rows if r["n_depth"] != r["depth"] or r["n_threads"] != r["threads"]]
md.append(f"Flag check: launches whose reported depth or thread count did not match the request: {bad if bad else 'none'}. flash_attn values seen: {sorted({str(r['flash_attn']) for r in rows})}. build_commit seen: {', '.join(sorted({str(r['build_commit']) for r in rows}))}. GGML_FA_* switches in effect (per launch, as recorded): {sorted({json.dumps(r.get('fa_env', 'not recorded'), sort_keys=True) for r in rows})}.\n")
md += ["### Every launch (warm-ups marked)\n", "| seq | block | pos | warmup | cell | depth | start | repeats | median | load |", "|---|---|---|---|---|---|---|---|---|---|"]
for r in rows:
    md.append(f"| {r['seq']} | {r['block']} | {r['position']} | {'yes' if r['warmup'] else ''} | {r['cell']} | {r['depth']} | {r['start']} | {', '.join(f'{x:.1f}' for x in r['samples'])} | {r['median']:.2f} | {r.get('cpu_load_before')} |")
md.append(f"\nRaw per launch data: session2/exp_prune/{NAME}_launches.jsonl (filter on the run id above).")
open(MD, "w", encoding="utf-8").write("\n".join(md) + "\n")
print("\n".join(md[:40]))
