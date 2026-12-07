"""Runs only the confirm cells that are missing after the run was stopped at the owner's request (about 13:00).
Same server settings, tasks and checker as confirm.py. Rows carry "resumed": true. Run: python -I resume.py"""
import json, os, random, subprocess, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = (HERE / "confirm.py").read_text(encoding="utf-8")
ns = {"__file__": str(HERE / "confirm.py")}
exec(SRC[:SRC.rindex("\nmain()")], ns)

out = HERE / "confirm"
rows = [json.loads(l) for l in open(out / "results.jsonl", encoding="utf-8")]
have = {(r["model"], r["setting"], r["block"], r["task"]) for r in rows}
tasks = ns["build_tasks"]()
cells = [(m, s, b) for m in ns["MODELS"] for s, (_, n) in ns["SETTINGS"].items() for b in range(1, n + 1)]
LOCK = ns["LOCK"]
if LOCK.exists() and time.time() - LOCK.stat().st_mtime < 10800:
    raise SystemExit("TIMING_LOCK held")
LOCK.write_text(f"TIMING session2 Qwen coder confirm resume, started {time.strftime('%Y-%m-%d %H:%M:%S')}, about 15 minutes\n",
                encoding="utf-8")
rng = random.Random(102)
FENCE, PORT, re, get, norm = ns["FENCE"], ns["PORT"], ns["re"], ns["get"], ns["norm"]
try:
    for model, setting, block in cells:
        todo = [t for t in tasks if (model, setting, block, t) not in have]
        if not todo:
            continue
        rng.shuffle(todo)
        args = ns["SETTINGS"][setting][0]
        env = {k: v for k, v in os.environ.items() if k not in ("LLAMA_ARG_SPEC_TYPE", "LLAMA_ARG_REPACK")}
        env["LLAMA_ARG_SPEC_TYPE"] = args[1]
        load = subprocess.run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).LoadPercentage"],
                              capture_output=True, text=True).stdout.strip()
        with open(out / f"{model}_{setting}_{block}_resumed.log", "w", encoding="utf-8") as log:
            proc = subprocess.Popen([str(ns["SERVER"]), "-m", str(ns["MODELS"][model]), "-t", "4", "-tb", "8", "-c", "16384",
                                     "-np", "1", "--host", "127.0.0.1", "--port", str(PORT), "--no-webui", "--jinja"] + args,
                                    stdout=log, stderr=subprocess.STDOUT, env=env)
            try:
                for _ in range(240):
                    try:
                        if get(f"http://127.0.0.1:{PORT}/health", timeout=2).get("status") == "ok":
                            break
                    except Exception:
                        time.sleep(0.5)
                for name in todo:
                    prompt, expected = tasks[name]
                    r = get(f"http://127.0.0.1:{PORT}/v1/chat/completions", {
                        "messages": [{"role": "user", "content": prompt}], "temperature": 0, "seed": 42,
                        "max_tokens": 4000, "cache_prompt": False})
                    t = r["timings"]
                    text = r["choices"][0]["message"].get("content") or ""
                    m = re.search(FENCE + r"[a-z]*\n(.*?)(\n" + FENCE + r"|\Z)", text, re.S)
                    row = {"model": model, "setting": setting, "block": block, "task": name, "load": load, "resumed": True,
                           "tps": t["predicted_per_second"], "tokens": t["predicted_n"], "prompt_tokens": t["prompt_n"],
                           "prompt_ms": t["prompt_ms"], "predicted_ms": t["predicted_ms"], "draft_n": t.get("draft_n", 0),
                           "accepted": t.get("draft_n_accepted", 0), "finish": r["choices"][0]["finish_reason"],
                           "correct": norm(m.group(1) if m else text) == norm(expected), "text": text}
                    with open(out / "results.jsonl", "a", encoding="utf-8") as f:
                        f.write(json.dumps(row) + "\n")
                    print(f"{model:9s} {setting:5s} b{block} {name:15s} {row['tps']:7.1f} tok/s correct={row['correct']}",
                          flush=True)
            finally:
                proc.terminate()
                proc.wait(timeout=30)
finally:
    LOCK.unlink(missing_ok=True)
