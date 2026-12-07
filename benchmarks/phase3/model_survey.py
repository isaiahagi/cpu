"""Phase 3 model survey: speed of many models with one method.

Step 1 (thread sweep). For each model one llama-bench launch tests several thread counts at depth 0 (tg64, 2 repeats). The best count is used below.
Step 2. Writes a speed_ab spec (blocked, randomized, 3 blocks, 3 repeats per launch, depths 0 and 2048) with one cell per model and then runs
benchmarks/phase3/speed_ab.py on it. The same program, the same random-order rules and the same statistics as every other Phase 3 speed test.
Models that cannot be loaded are reported and skipped (a model that does not run is a result too).

usage: model_survey.py NAME ITEM1 ITEM2 ...
       ITEM = path.gguf[;depths=0,2048][;flags=-fa 0]     (paths relative to the project folder; slow models can be limited to depth 0 with ;depths=0)
"""
import json, os, re, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
ENG = os.path.join(ROOT, "tools", "llama.cpp-b13024", "llama-bench.exe")
THREADS = [4, 6, 8]   # 3 and 5 were never best in Paper 2; fewer settings keep the sweep of the slow 27B models short


def sweep(model):
    cmd = [ENG, "-m", os.path.join(ROOT, model), "-p", "0", "-n", "64", "-d", "0", "-t", ",".join(map(str, THREADS)), "-r", "2", "-o", "json"]
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode != 0 or not r.stdout.strip().startswith("["):
        return None, (r.stderr or r.stdout)[-300:]
    rows = json.loads(r.stdout)
    best = max(rows, key=lambda x: x["avg_ts"])
    return best["n_threads"], {x["n_threads"]: round(x["avg_ts"], 1) for x in rows}


def main():
    name = sys.argv[1]
    cells, report = [], []
    for item in sys.argv[2:]:
        parts = item.split(";")
        model = parts[0]
        opts = dict(p.split("=", 1) for p in parts[1:] if "=" in p)
        flags = opts.get("flags", "")
        depths = [int(x) for x in opts["depths"].split(",")] if "depths" in opts else None
        cid = re.sub(r"[^A-Za-z0-9._-]+", "-", os.path.basename(model).replace(".gguf", ""))
        t, info = sweep(model)
        if t is None:
            report.append(f"SKIPPED {cid}: could not run llama-bench ({info})")
            print(report[-1], flush=True)
            continue
        report.append(f"{cid}: thread sweep tok/s {info} -> best {t}")
        print(report[-1], flush=True)
        cell = {"id": cid, "model": model.replace("\\", "/"), "threads": t, "args": flags.split() if flags else []}
        if depths is not None:
            cell["depths"] = depths
        cells.append(cell)
    spec = {"name": name, "threads": 4, "depths": [0, 2048], "blocks": 3, "reps": 3, "n_gen": 128, "seed": 41,
            "engine": "tools/llama.cpp-b13024/llama-bench.exe", "cells": cells, "compare": []}
    sp = os.path.join(HERE, f"spec_{name}.json")
    json.dump(spec, open(sp, "w", encoding="utf-8"), indent=2)
    open(os.path.join(ROOT, "results", f"phase3_{name}_thread_sweep.md"), "w", encoding="utf-8").write(
        f"### Phase 3 {name}: thread sweep (tokens per second, tg64, depth 0, 2 repeats, one launch per model)\n\n" + "\n".join("- " + x for x in report) + "\n")
    if cells:
        subprocess.run([sys.executable, "-I", os.path.join(HERE, "speed_ab.py"), sp], cwd=ROOT)


main()
