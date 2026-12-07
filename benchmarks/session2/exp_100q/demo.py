"""Live demo for a screenshot: one real edit, speculation off then on. python -I demo.py"""
import json, os, subprocess, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
# reuse the confirm run's tasks, checker and paths without starting that run
SRC = (HERE / "confirm.py").read_text(encoding="utf-8")
ns = {"__file__": str(HERE / "confirm.py")}
exec(SRC[:SRC.rindex("\nmain()")], ns)

prompt, expected = ns["build_tasks"]()["rename_prompts"]
lines = expected.count("\n")
print()
print("  Qwen2.5-Coder-1.5B  |  CPU only: Ryzen 7 5700G  |  llama.cpp b13024")
print(f"  Task: rename a variable in a {lines}-line Python file and return the whole file")
rows = []
for i, (label, setting) in enumerate((("speculation OFF", "none"), ("n-gram speculation ON", "ngram")), 1):
    args = ns["SETTINGS"][setting][0]
    env = {k: v for k, v in os.environ.items() if k not in ("LLAMA_ARG_SPEC_TYPE", "LLAMA_ARG_REPACK")}
    env["LLAMA_ARG_SPEC_TYPE"] = args[1]
    print(f"\n  [{i}/2] {label} ...", flush=True)
    proc = subprocess.Popen([str(ns["SERVER"]), "-m", str(ns["MODELS"]["coder1.5b"]), "-t", "4", "-tb", "8", "-c", "16384",
                             "-np", "1", "--host", "127.0.0.1", "--port", str(ns["PORT"]), "--no-webui", "--jinja"] + args,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env)
    try:
        for _ in range(240):
            try:
                if ns["get"](f"http://127.0.0.1:{ns['PORT']}/health", timeout=2).get("status") == "ok":
                    break
            except Exception:
                time.sleep(0.5)
        start = time.perf_counter()
        r = ns["get"](f"http://127.0.0.1:{ns['PORT']}/v1/chat/completions", {
            "messages": [{"role": "user", "content": prompt}], "temperature": 0, "seed": 42,
            "max_tokens": 4000, "cache_prompt": False})
        wall = time.perf_counter() - start
    finally:
        proc.terminate()
        proc.wait(timeout=30)
    t = r["timings"]
    text = r["choices"][0]["message"]["content"]
    m = ns["re"].search(ns["FENCE"] + r"[a-z]*\n(.*?)(\n" + ns["FENCE"] + r"|\Z)", text, ns["re"].S)
    ok = ns["norm"](m.group(1) if m else text) == ns["norm"](expected)
    row = {"setting": setting, "tps": t["predicted_per_second"], "tokens": t["predicted_n"], "wall_s": wall, "exact": ok}
    rows.append(row)
    print(f"        {row['tps']:6.1f} tok/s writing   |   {row['tokens']} tokens in {wall:.1f} s total   |   "
          f"exact match: {'YES' if ok else 'NO'}", flush=True)

with open(HERE / "demo_runs.jsonl", "a", encoding="utf-8") as f:
    f.write(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M"), "rows": rows}) + "\n")
print()
print("  The catch:")
print("  - only for edits, where the answer repeats your file. Normal chat: about 34 tok/s")
print("  - this edit was picked because it comes out right. In a first pass over 6 edits,")
print("    4 ran over 100 tok/s but only 1 matched exactly")
print()
