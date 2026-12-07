"""Confirm run for README.md. Run: python -I confirm.py"""
import json, os, random, re, subprocess, time, urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
SERVER = ROOT / "tools" / "llama.cpp-b13024" / "llama-server.exe"
LOCK = ROOT / "TIMING_LOCK.txt"
BLOBS = Path.home() / ".ollama" / "models" / "blobs"
MODELS = {"coder1.5b": BLOBS / "sha256-29d8c98fa6b098e200069bfb88b9508dc3e85586d20cba59f8dda9a808165104",
          "coder3b": BLOBS / "sha256-4a188102020e9c9530b687fd6400f775c45e90a0d7baafe65bd0a36963fbb7ba"}
SETTINGS = {"none": (["--spec-type", "none"], 1),
            "ngram": (["--spec-type", "ngram-simple", "--spec-ngram-simple-size-n", "8",
                       "--spec-ngram-simple-size-m", "128"], 3)}
PORT, FENCE = 18093, "`" * 3


def src(rel):
    return (HERE.parent / rel).read_text(encoding="utf-8-sig").replace("\r\n", "\n")


def word(old, new):
    return lambda c: re.sub(rf"\b{old}\b", new, c)


def swap(old, new):
    def f(c):
        assert c.count(old) == 1, old
        return c.replace(old, new)
    return f


FILES = {"checks": "exp_s3/checks.py", "confirm100": "exp_100/server_confirm.py", "s3window": "exp_s3/test_checks.py"}
TASKS = [
    ("blocks", "confirm100", "Change the number of blocks from 3 to 5.",
     swap("BLOCKS, PORT, MAX_TOKENS, THREADS = 3,", "BLOCKS, PORT, MAX_TOKENS, THREADS = 5,")),
    ("rename_prompts", "confirm100", "Rename the variable PROMPTS to ALL_PROMPTS everywhere it appears.", word("PROMPTS", "ALL_PROMPTS")),
    ("rename_extract", "checks", "Rename the function extract to extract_code everywhere it is used as a function name.",
     lambda c: re.sub(r"\bextract\(", "extract_code(", c)),
    ("rename_order", "checks", "Rename the variable ORDER to PROMPT_ORDER everywhere it appears.", word("ORDER", "PROMPT_ORDER")),
]


def build_tasks():
    tasks = list(TASKS)
    # two more tasks on the third file: a comment added at the top, and the first import line kept
    tasks.append(("add_comment", "s3window", "Add the line '# reviewed' as the very first line of the file.",
                  lambda c: "# reviewed\n" + c))
    tasks.append(("add_footer", "confirm100", "Add the line '# end of file' as the very last line of the file.",
                  lambda c: c.rstrip("\n") + "\n# end of file\n"))
    out = {}
    for name, f, task, change in tasks:
        code = src(FILES[f]).rstrip("\n") + "\n"
        expected = change(code)
        assert expected != code, name
        prompt = (f"{task} Change nothing else.\n\n{FENCE}python\n{code}{FENCE}\n"
                  "Output the complete file in one Python code block, with no explanation.")
        out[name] = (prompt, expected)
    return out


def norm(t):
    return "\n".join(line.rstrip() for line in t.strip().splitlines())


def get(url, body=None, timeout=900):
    req = urllib.request.Request(url, data=json.dumps(body).encode() if body else None,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def main():
    tasks = build_tasks()
    out = HERE / "confirm"
    out.mkdir(exist_ok=True)
    if (out / "results.jsonl").exists():
        raise SystemExit("results exist")
    if LOCK.exists() and "session2" not in LOCK.read_text(encoding="utf-8-sig") and time.time() - LOCK.stat().st_mtime < 10800:
        raise SystemExit("TIMING_LOCK held")
    LOCK.write_text(f"TIMING session2 Qwen coder confirm, started {time.strftime('%Y-%m-%d %H:%M:%S')}, about 35 minutes\n",
                    encoding="utf-8")
    rng = random.Random(101)
    try:
        runs = [(m, s, b) for m in MODELS for s, (_, n) in SETTINGS.items() for b in range(1, n + 1)]
        rng.shuffle(runs)
        for model, setting, block in runs:
            args = SETTINGS[setting][0]
            env = {k: v for k, v in os.environ.items() if k not in ("LLAMA_ARG_SPEC_TYPE", "LLAMA_ARG_REPACK")}
            env["LLAMA_ARG_SPEC_TYPE"] = args[1]
            load = subprocess.run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).LoadPercentage"],
                                  capture_output=True, text=True).stdout.strip()
            with open(out / f"{model}_{setting}_{block}.log", "w", encoding="utf-8") as log:
                proc = subprocess.Popen([str(SERVER), "-m", str(MODELS[model]), "-t", "4", "-tb", "8", "-c", "16384", "-np", "1",
                                         "--host", "127.0.0.1", "--port", str(PORT), "--no-webui", "--jinja"] + args,
                                        stdout=log, stderr=subprocess.STDOUT, env=env)
                try:
                    for _ in range(240):
                        if proc.poll() is not None:
                            raise RuntimeError("server exited")
                        try:
                            if get(f"http://127.0.0.1:{PORT}/health", timeout=2).get("status") == "ok":
                                break
                        except Exception:
                            time.sleep(0.5)
                    names = list(tasks)
                    rng.shuffle(names)
                    for name in names:
                        prompt, expected = tasks[name]
                        r = get(f"http://127.0.0.1:{PORT}/v1/chat/completions", {
                            "messages": [{"role": "user", "content": prompt}], "temperature": 0, "seed": 42,
                            "max_tokens": 4000, "cache_prompt": False})
                        t = r["timings"]
                        text = r["choices"][0]["message"].get("content") or ""
                        m = re.search(FENCE + r"[a-z]*\n(.*?)(\n" + FENCE + r"|\Z)", text, re.S)
                        row = {"model": model, "setting": setting, "block": block, "task": name, "load": load,
                               "tps": t["predicted_per_second"], "tokens": t["predicted_n"], "prompt_tokens": t["prompt_n"],
                               "prompt_ms": t["prompt_ms"], "predicted_ms": t["predicted_ms"], "draft_n": t.get("draft_n", 0),
                               "accepted": t.get("draft_n_accepted", 0), "finish": r["choices"][0]["finish_reason"],
                               "correct": norm(m.group(1) if m else text) == norm(expected), "text": text}
                        with open(out / "results.jsonl", "a", encoding="utf-8") as f:
                            f.write(json.dumps(row) + "\n")
                        print(f"{model:9s} {setting:5s} b{block} {name:15s} {row['tps']:7.1f} tok/s tokens={row['tokens']} "
                              f"correct={row['correct']}", flush=True)
                finally:
                    proc.terminate()
                    proc.wait(timeout=30)
    finally:
        LOCK.unlink(missing_ok=True)


main()
