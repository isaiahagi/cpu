"""Probe: single-request speed of a Qwen model with n-gram self-speculation on edit work. python -I spec_probe.py MODEL TAG [SETTING...]"""
import difflib, json, os, re, subprocess, sys, time, urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
SERVER = ROOT / "tools" / "llama.cpp-b13024" / "llama-server.exe"
PORT = 18092
SRC = (HERE.parent / "exp_100" / "server_confirm.py").read_text(encoding="utf-8")
CODE = SRC[SRC.index("def get(url"):]  # the functions of that script
FENCE = "`" * 3


def edit_prompt(task):
    return f"{task}\n\n{FENCE}python\n{CODE}{FENCE}\nOutput the complete code in one Python code block, with no explanation."


PROMPTS = {
    "rename": (edit_prompt("In the code below, rename the variable PORT to SERVER_PORT everywhere. Change nothing else."),
               re.sub(r"\bPORT\b", "SERVER_PORT", CODE)),
    "timeout": (edit_prompt("In the code below, change the default timeout of get() from 600 to 900. Change nothing else."),
                CODE.replace("timeout=600", "timeout=900")),
    "chat": ("Explain in detail how a refrigerator moves heat.", None),
}
SETTINGS = {
    "simple_n8_m128": ["--spec-type", "ngram-simple", "--spec-ngram-simple-size-n", "8", "--spec-ngram-simple-size-m", "128"],
    "none": ["--spec-type", "none"],
    "simple_n8_m64": ["--spec-type", "ngram-simple", "--spec-ngram-simple-size-n", "8", "--spec-ngram-simple-size-m", "64"],
    "simple_n12_m48": ["--spec-type", "ngram-simple", "--spec-ngram-simple-size-n", "12", "--spec-ngram-simple-size-m", "48"],
    "mod_n24_m64": ["--spec-type", "ngram-mod", "--spec-ngram-mod-n-match", "24", "--spec-ngram-mod-n-max", "64",
                    "--spec-ngram-mod-n-min", "48"],
    "mod_n8_m64": ["--spec-type", "ngram-mod", "--spec-ngram-mod-n-match", "8", "--spec-ngram-mod-n-max", "64",
                   "--spec-ngram-mod-n-min", "16"],
}


def get(url, body=None, timeout=900):
    req = urllib.request.Request(url, data=json.dumps(body).encode() if body else None,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def extract(text):
    m = re.search(FENCE + r"[a-z]*\n(.*?)(" + FENCE + r"|\Z)", text, re.S)
    return m.group(1) if m else text


def main():
    model, tag, names = sys.argv[1], sys.argv[2], sys.argv[3:] or list(SETTINGS)
    out = HERE / "spec"
    out.mkdir(exist_ok=True)
    for name in names:
        args = SETTINGS[name]
        env = {k: v for k, v in os.environ.items() if k not in ("LLAMA_ARG_SPEC_TYPE", "LLAMA_ARG_REPACK")}
        env["LLAMA_ARG_SPEC_TYPE"] = args[1]
        with open(out / f"{tag}_{name}.log", "w", encoding="utf-8") as log:
            proc = subprocess.Popen([str(SERVER), "-m", model, "-t", "4", "-tb", "8", "-c", "8192", "-np", "1",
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
                for pname, (prompt, expected) in PROMPTS.items():
                    r = get(f"http://127.0.0.1:{PORT}/v1/chat/completions", {
                        "messages": [{"role": "user", "content": prompt}], "temperature": 0, "seed": 42,
                        "max_tokens": 200 if expected is None else 1400, "cache_prompt": False,
                        "chat_template_kwargs": {"enable_thinking": False}})
                    t = r["timings"]
                    text = r["choices"][0]["message"].get("content") or ""
                    exact = None if expected is None else extract(text).strip() == expected.strip()
                    ratio = None if expected is None else difflib.SequenceMatcher(None, extract(text), expected).ratio()
                    row = {"model": tag, "setting": name, "prompt": pname, "tps": t["predicted_per_second"],
                           "tokens": t["predicted_n"], "prompt_tokens": t["prompt_n"], "draft_n": t.get("draft_n", 0),
                           "accepted": t.get("draft_n_accepted", 0), "exact": exact, "similarity": ratio,
                           "finish": r["choices"][0]["finish_reason"], "text": text}
                    with open(out / "results.jsonl", "a", encoding="utf-8") as f:
                        f.write(json.dumps(row) + "\n")
                    print(f"{tag:8s} {name:15s} {pname:8s} {row['tps']:7.1f} tok/s  tokens={row['tokens']} "
                          f"accepted={row['accepted']}/{row['draft_n']} exact={exact} sim={ratio and round(ratio, 4)}",
                          flush=True)
            finally:
                proc.terminate()
                proc.wait(timeout=30)


main()
