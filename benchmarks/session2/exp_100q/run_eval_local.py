r"""Quality harness: GSM8K (reasoning), HumanEval (coding), IFEval (instruction following).

Starts llama-server for one model, sends greedy (temperature 0) chat requests in parallel slots,
scores locally, and appends one JSON line per item (resumable). No training, no custom engine.
The server inherits the environment of this script; since 2026-12-07 the meta file records every LLAMA_ and GGML_ variable
(for example LLAMA_ARG_SPEC_TYPE, which switches on n-gram self-speculation in llama-server; see docs/HOW_WE_MEASURE.md).

Fixed item order: GSM8K and IFEval use a seeded shuffle (seed 0) so the first N items form a
reproducible subset that can be extended later; HumanEval uses all 164 tasks in file order.

Example:
  .venv\Scripts\python benchmarks\quality\run_eval.py --engine-dir tools\llama.cpp-b13024 ^
     --model models\Qwen3.5-2B-Q4_K_M.gguf --name qwen3.5-2b-q4km --n-gsm8k 100 --n-ifeval 100 --slots 6
"""
import argparse, concurrent.futures as cf, datetime, json, os, random, re, subprocess, sys, tempfile, textwrap, time, urllib.request

PROJECT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
HERE = os.path.join(PROJECT, "benchmarks", "quality")  # local copy: data and checker from the project, output here
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "quality")
sys.path.insert(0, HERE)


def load(name):
    return [json.loads(l) for l in open(os.path.join(HERE, "data", name), encoding="utf-8")]


def post(url, body, timeout=3600):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


class Server:
    def __init__(self, a):
        exe = os.path.join(a.engine_dir, "llama-server.exe")
        self.port = a.port
        self.cmd = [exe, "-m", a.model, "-c", str(a.ctx_per_slot * a.slots), "-np", str(a.slots), "-t", str(a.threads),
                    "-tb", str(a.threads), "--port", str(a.port), "--host", "127.0.0.1", "--no-webui"] + a.server_args.split()
        self.log = open(os.path.join(ROOT, "results", "raw", f"quality_{a.name}_server.log"), "a", encoding="utf-8")
        self.proc = subprocess.Popen(self.cmd, stdout=self.log, stderr=self.log)
        for _ in range(600):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout=2) as r:
                    if r.status == 200:
                        return
            except Exception:
                time.sleep(1)
            if self.proc.poll() is not None:
                raise RuntimeError("llama-server exited early; see log")
        raise RuntimeError("llama-server not ready")

    def chat(self, prompt, max_tokens, no_think):
        body = {"messages": [{"role": "user", "content": prompt}], "temperature": 0, "top_k": 1, "max_tokens": max_tokens,
                "stream": False, "cache_prompt": True}
        if no_think:
            body["chat_template_kwargs"] = {"enable_thinking": False}
        j = post(f"http://127.0.0.1:{self.port}/v1/chat/completions", body)
        ch = j["choices"][0]
        return ch["message"].get("content") or "", ch.get("finish_reason"), j.get("usage", {})

    def stop(self):
        self.proc.terminate()
        try:
            self.proc.wait(20)
        except Exception:
            self.proc.kill()


# ---------------- scorers ----------------
NUM = re.compile(r"-?\d[\d,]*\.?\d*")


def gsm_pred(text):
    m = re.findall(r"final answer\s*[:=]?\s*\**\s*\$?\s*(-?\d[\d,]*\.?\d*)", text, flags=re.I)
    cand = m[-1] if m else (NUM.findall(text)[-1] if NUM.findall(text) else None)
    if cand is None:
        return None
    try:
        return float(cand.replace(",", "").rstrip("."))
    except ValueError:
        return None


def gsm_gold(ans):
    return float(ans.split("####")[-1].strip().replace(",", ""))


GUARD = textwrap.dedent('''
    import os, shutil, subprocess, builtins, sys
    for _n in ("system","remove","unlink","rmdir","removedirs","rename","renames","replace","kill","fork","putenv","chdir","chmod","chown"):
        if hasattr(os, _n): setattr(os, _n, None)
    shutil.rmtree = None; shutil.move = None; shutil.copy = None; subprocess.Popen = None
    builtins.exit = None; builtins.quit = None
''')


def code_from(text):
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.S)
    if blocks:
        for b in blocks:
            if "def " in b:
                return b
        return blocks[0]
    return text


def run_humaneval(item, text, py):
    code = code_from(text)
    header = "\n".join(l for l in item["prompt"].splitlines() if l.startswith(("import ", "from ")))
    if f"def {item['entry_point']}" in code:
        prog = header + "\n" + code
    else:
        prog = item["prompt"] + code
    full = GUARD + "\n" + prog + "\n\n" + item["test"] + f"\n\ncheck({item['entry_point']})\n"
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "t.py")
        open(p, "w", encoding="utf-8").write(full)
        try:
            r = subprocess.run([py, "-I", p], cwd=d, capture_output=True, text=True, timeout=15)
            return r.returncode == 0, (r.stderr or "")[-300:]
        except subprocess.TimeoutExpired:
            return False, "timeout"


def done_idx(path):
    s = set()
    if os.path.exists(path):
        for l in open(path, encoding="utf-8"):
            try:
                s.add(json.loads(l)["idx"])
            except Exception:
                pass
    return s


def drive(name, items, make_prompt, max_tokens, score, srv, a, out_path, workers):
    have = done_idx(out_path)
    todo = [(i, it) for i, it in enumerate(items) if i not in have]
    t0 = time.time(); toks = 0

    def one(pair):
        i, it = pair
        t = time.time()
        text, fin, usage = srv.chat(make_prompt(it), max_tokens, a.no_think)
        ok, extra = score(it, text)
        return {"idx": i, "ok": bool(ok), "finish": fin, "completion_tokens": usage.get("completion_tokens"),
                "prompt_tokens": usage.get("prompt_tokens"), "secs": round(time.time() - t, 1), "text": text, "extra": extra}

    with cf.ThreadPoolExecutor(workers) as ex, open(out_path, "a", encoding="utf-8") as f:
        futs = [ex.submit(one, p) for p in todo]
        for k, fu in enumerate(cf.as_completed(futs), 1):
            r = fu.result(); toks += r["completion_tokens"] or 0
            f.write(json.dumps(r, ensure_ascii=False) + "\n"); f.flush()
            if k % 10 == 0 or k == len(todo):
                el = time.time() - t0
                print(f"[{name}] {k}/{len(todo)} done, {toks/el:.1f} gen tok/s aggregate, {el/60:.1f} min", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine-dir", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--tasks", default="gsm8k,humaneval,ifeval")
    ap.add_argument("--n-gsm8k", type=int, default=100)
    ap.add_argument("--n-ifeval", type=int, default=100)
    ap.add_argument("--n-humaneval", type=int, default=164)
    ap.add_argument("--slots", type=int, default=6)
    ap.add_argument("--ctx-per-slot", type=int, default=4096)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--port", type=int, default=8085)
    ap.add_argument("--no-think", action="store_true", help="send chat_template_kwargs enable_thinking=false")
    ap.add_argument("--server-args", default="")
    a = ap.parse_args()
    a.model = os.path.abspath(a.model)
    raw = os.path.join(ROOT, "results", "raw"); os.makedirs(raw, exist_ok=True)
    py = os.path.join(PROJECT, ".venv", "Scripts", "python.exe")
    tasks = a.tasks.split(",")

    gsm = load("gsm8k_test.jsonl"); rnd = random.Random(0); order = list(range(len(gsm))); rnd.shuffle(order)
    gsm = [gsm[i] for i in order][: a.n_gsm8k]
    he = load("humaneval.jsonl")[: a.n_humaneval]
    ife = load("ifeval.jsonl"); order = list(range(len(ife))); random.Random(0).shuffle(order)
    ife = [ife[i] for i in order][: a.n_ifeval]

    srv = Server(a)
    # environment switches that change what the engine does (the server inherits this environment); runs made before this line was added have no "env" key
    env = {k: v for k, v in sorted(os.environ.items()) if k.startswith(("LLAMA_", "GGML_"))}
    meta = {"date": datetime.datetime.now().isoformat(timespec="seconds"), "model": a.model, "cmd": srv.cmd, "no_think": a.no_think, "env": env}
    json.dump(meta, open(os.path.join(raw, f"quality_{a.name}_meta.json"), "w"), indent=1)
    try:
        if "gsm8k" in tasks:
            drive("gsm8k", gsm, lambda it: "Solve the following math problem. Think step by step, then finish with a line of the form "
                  "'Final answer: <number>'.\n\nQuestion: " + it["question"], 1024,
                  lambda it, t: (gsm_pred(t) is not None and abs(gsm_pred(t) - gsm_gold(it["answer"])) < 1e-4, None),
                  srv, a, os.path.join(raw, f"quality_{a.name}_gsm8k.jsonl"), a.slots)
        if "humaneval" in tasks:
            drive("humaneval", he, lambda it: "Complete the following Python function. Reply with the complete function in a single "
                  "```python code block and nothing else.\n\n" + it["prompt"], 768,
                  lambda it, t: run_humaneval(it, t, py), srv, a, os.path.join(raw, f"quality_{a.name}_humaneval.jsonl"), a.slots)
        if "ifeval" in tasks:
            from instruction_following_eval import evaluation_lib as el

            def score_if(it, text):
                inp = el.InputExample(key=it["key"], instruction_id_list=it["instruction_id_list"], prompt=it["prompt"],
                                      kwargs=it["kwargs"])
                s = el.test_instruction_following_strict(inp, {it["prompt"]: text})
                l = el.test_instruction_following_loose(inp, {it["prompt"]: text})
                return s.follow_all_instructions, {"strict_ids": s.follow_instruction_list, "loose_ids": l.follow_instruction_list,
                                                    "loose_all": l.follow_all_instructions}

            drive("ifeval", ife, lambda it: it["prompt"], 1280, score_if, srv, a,
                  os.path.join(raw, f"quality_{a.name}_ifeval.jsonl"), a.slots)
    finally:
        srv.stop()


if __name__ == "__main__":
    main()
