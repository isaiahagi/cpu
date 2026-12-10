"""exp_targets/r1: combined generation speed of DeepSeek-R1-Distill-Qwen-1.5B in llama-server with N parallel clients (copy of
session2/exp_100/server_confirm.py; rules unchanged from that README, written before this data: a setting reaches 100 only if every
launch is >= 100.0 combined tokens/s; the per-request speed is printed next to it; combined speed is never called the speed of one
chat). Cells: the stock Q4_0 file (official program) at N = 1, 8, 16, and the lossless 91,349-row head (session2 build v4) at N = 16.
Run: python -I r1_parallel.py"""
import json, os, random, subprocess, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent.parent
SERVER = ROOT / "tools" / "llama.cpp-b13024" / "llama-server.exe"
LOCK = ROOT / "TIMING_LOCK.txt"
OUT = HERE / "confirm"
MODELS = {"r1_q40": ("tools/llama.cpp-b13024/llama-server.exe", "models/r1/deepseek-r1-distill-qwen-1.5b-q4_0.gguf"),
          "r1_p91": ("session2/build/prunedq3/bin/llama-server.exe", "session2/models_targets/r1-q40-p91349.gguf")}
CELLS = [("r1_q40", 1), ("r1_q40", 8), ("r1_q40", 16), ("r1_p91", 16)]
BLOCKS, PORT, MAX_TOKENS, THREADS = 2, 18092, 200, 8
TOPICS = ["how a refrigerator moves heat", "why the sky is blue", "how vaccines train the immune system",
          "how a car's differential works", "why bread rises", "how noise cancelling headphones work",
          "how a hash table stores keys", "why ice floats on water", "how GPS finds a position",
          "how a transistor switches", "why the seasons change", "how public key encryption works",
          "how a compiler turns code into a program", "why metals feel cold", "how tides happen",
          "how a jet engine produces thrust", "how a camera focuses light", "why onions make people cry",
          "how binary search works", "how rainbows form", "how a battery stores energy",
          "why airplanes can fly", "how DNS finds a website", "how plants turn light into sugar",
          "how a suspension bridge carries load", "why salt melts ice", "how a microwave heats food",
          "how garbage collection works in programming", "why stars twinkle", "how a piano makes sound",
          "how soap removes grease", "how a thermostat keeps a room warm"]
PROMPTS = [f"Explain in detail {t}." for t in TOPICS]


def get(url, body=None, timeout=600):
    req = urllib.request.Request(url, data=json.dumps(body).encode() if body else None,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def ask(prompt):
    r = get(f"http://127.0.0.1:{PORT}/v1/chat/completions", {
        "messages": [{"role": "user", "content": prompt}], "temperature": 0, "seed": 42,
        "max_tokens": MAX_TOKENS, "cache_prompt": False})
    t = r["timings"]
    msg = r["choices"][0]["message"]
    return {"prompt": prompt, "tokens": r["usage"]["completion_tokens"], "per_request_tps": t["predicted_per_second"],
            "finish": r["choices"][0]["finish_reason"], "text": msg.get("content") or "",
            "reasoning": msg.get("reasoning_content") or "", "draft_n": t.get("draft_n", 0)}


def cpu_load():
    out = subprocess.run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).LoadPercentage"],
                         capture_output=True, text=True).stdout.strip()
    return int(out) if out.isdigit() else None


def launch(block, model, n):
    env = {k: v for k, v in os.environ.items() if k not in ("LLAMA_ARG_SPEC_TYPE", "LLAMA_ARG_REPACK")}
    env["LLAMA_ARG_SPEC_TYPE"] = "none"
    load = cpu_load()
    with open(OUT / f"b{block}_{model}_n{n}.log", "w", encoding="utf-8") as log:
        proc = subprocess.Popen([str(ROOT / MODELS[model][0]), "-m", str(ROOT / MODELS[model][1]), "-t", str(THREADS),
                                 "-np", str(n), "-c", "16384", "--host", "127.0.0.1", "--port", str(PORT),
                                 "--no-webui", "--spec-type", "none"], stdout=log, stderr=subprocess.STDOUT, env=env)
        try:
            for _ in range(240):
                if proc.poll() is not None:
                    raise RuntimeError("server exited")
                try:
                    if get(f"http://127.0.0.1:{PORT}/health", timeout=2).get("status") == "ok":
                        break
                except Exception:
                    time.sleep(0.5)
            ask("Say hello.")  # warm-up, not counted
            start = time.perf_counter()
            with ThreadPoolExecutor(max_workers=n) as pool:
                answers = list(pool.map(ask, PROMPTS))
            wall = time.perf_counter() - start
        finally:
            proc.terminate()
            proc.wait(timeout=30)
    tokens = sum(a["tokens"] for a in answers)
    row = {"block": block, "model": model, "n": n, "cpu_load_before": load, "tokens": tokens, "wall_s": wall,
           "combined_tps": tokens / wall,
           "per_request_tps_mean": sum(a["per_request_tps"] for a in answers) / len(answers), "answers": answers}
    with open(OUT / "launches.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")
    print(f"block {block} {model:12s} n={n:2d} load={load} tokens={tokens} wall={wall:.1f}s "
          f"combined={row['combined_tps']:.1f} per_request={row['per_request_tps_mean']:.1f}", flush=True)


def main():
    if LOCK.exists() and time.time() - LOCK.stat().st_mtime < 3 * 3600:
        raise SystemExit("TIMING_LOCK held")
    OUT.mkdir(exist_ok=True)
    if (OUT / "launches.jsonl").exists():
        raise SystemExit("launches.jsonl exists; move it first")
    LOCK.write_text(f"TIMING session2 exp_targets R1 parallel requests, started {time.strftime('%Y-%m-%d %H:%M:%S')}, "
                    "about 25 minutes\n", encoding="utf-8")
    try:
        rng = random.Random(100)
        for block in range(1, BLOCKS + 1):
            cells = CELLS[:]
            rng.shuffle(cells)
            for model, n in cells:
                launch(block, model, n)
    finally:
        LOCK.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
