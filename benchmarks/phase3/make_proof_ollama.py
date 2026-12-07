"""Phase 3: proof that Ollama can run a model on the CPU only, from a real run.

On the PC we tested, Ollama put every layer on the integrated graphics chip (Vulkan) because the environment variable OLLAMA_IGPU_ENABLE is set to 1 there (with it unset, Ollama
drops the integrated GPU; see results/proof/ollama-igpu-log-lines.txt). This script asks the local
Ollama server for one answer with the option num_gpu = 0, which keeps every layer on the CPU. It keeps what the server returns (load time,
token counts, durations) and the lines the server wrote to its log while loading the model (they say where the weights were placed).
The image is a RENDERING of the raw record, not a screenshot of a window; the raw record sits next to it.
Paths with the PC user name are replaced before anything is written.

The model must already exist in Ollama (`ollama list`). The script does not download or create anything; the model is unloaded again afterwards.

usage: make_proof_ollama.py LABEL OLLAMA_MODEL_NAME [threads] [n_predict]
writes: results/proof/LABEL.log.txt  and  results/proof/LABEL.svg
"""
import datetime, html, json, os, re, sys, time, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
OUT = os.path.join(ROOT, "results", "proof")
LOG = os.path.join(os.environ.get("LOCALAPPDATA", ""), "Ollama", "server.log")
URL = "http://127.0.0.1:11434/api/generate"
PROMPT = "Explain in two sentences why memory bandwidth limits how fast a language model can write text on a CPU."


def clean(t):
    t = re.sub(r"[A-Za-z]:(\\\\|\\|/)Users(\\\\|\\|/)[^\\/\s\"']+", "<home>", t, flags=re.I)
    for var, rep in (("USERNAME", "user"), ("COMPUTERNAME", "pc")):
        name = os.environ.get(var, "")
        if len(name) >= 3:
            t = re.sub(re.escape(name), rep, t, flags=re.I)
    return t


def main():
    label, model = sys.argv[1], sys.argv[2]
    threads = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    n = int(sys.argv[4]) if len(sys.argv) > 4 else 96
    os.makedirs(OUT, exist_ok=True)
    start_size = os.path.getsize(LOG) if os.path.exists(LOG) else 0
    options = {"num_gpu": 0, "num_thread": threads, "num_predict": n, "temperature": 0}
    body = json.dumps({"model": model, "prompt": PROMPT, "stream": False, "options": options, "keep_alive": 0}).encode()
    t0 = datetime.datetime.now()
    req = urllib.request.Request(URL, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as r:
        resp = json.loads(r.read().decode("utf-8"))
    time.sleep(2)  # let the server flush its log
    new = ""
    if os.path.exists(LOG):
        with open(LOG, "rb") as f:
            f.seek(start_size)
            new = f.read().decode("utf-8", errors="replace")
    pats = [r"inference compute", r"load_backend", r"no usable GPU", r"load_tensors", r"offload", r"model buffer", r"llama_context: (n_ctx|n_batch)\s", r"starting runner", r"num_gpu", r"layers\.", r"runner.*(started|CPU)"]
    keep = [clean(re.sub(r"^time=\S+ level=\w+ source=\S+ msg=", "", ln).strip()) for ln in new.splitlines() if any(re.search(p, ln) for p in pats)]
    ev, ed = resp.get("eval_count", 0), resp.get("eval_duration", 1)
    pe, pd = resp.get("prompt_eval_count", 0), resp.get("prompt_eval_duration", 1)
    rate = ev / (ed / 1e9) if ed else float("nan")
    prate = pe / (pd / 1e9) if pd else float("nan")
    summary = [f"load_duration   = {resp.get('load_duration', 0) / 1e9:.2f} s", f"prompt eval     = {pe} tokens in {pd / 1e9:.2f} s ({prate:.1f} tokens per second)",
               f"eval (decode)   = {ev} tokens in {ed / 1e9:.2f} s ({rate:.2f} tokens per second)", f"total_duration  = {resp.get('total_duration', 0) / 1e9:.2f} s"]
    shown = f"POST /api/generate model={model} options={json.dumps(options)} keep_alive=0"
    raw = [f"# run {t0.isoformat(timespec='seconds')}  Ollama (local server)", "$ " + shown, "", "---- lines the server wrote to its log while loading (filtered) ----"] + keep + ["",
           "---- numbers returned by the server ----"] + summary + ["", "---- text the model wrote ----", clean(resp.get("response", "")).strip(), "",
           "---- all server log lines of this run (cleaned) ----", clean(new).rstrip(), ""]
    open(os.path.join(OUT, label + ".log.txt"), "w", encoding="utf-8").write("\n".join(raw))
    gen = " ".join(clean(resp.get("response", "")).split())
    lines = ["$ " + shown, ""] + keep[:12] + ["", "--- generated text ---"] + [gen[i:i + 112] for i in range(0, min(len(gen), 560), 112)] + [""] + summary
    w, fs, lh = 118, 13, 18
    h = 24 + lh * len(lines) + 16
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{int(w * 7.9)}" height="{h}" viewBox="0 0 {int(w * 7.9)} {h}" font-family="Consolas, Menlo, monospace" font-size="{fs}">',
           '<rect width="100%" height="100%" rx="8" fill="#0d1117"/><rect width="100%" height="22" rx="8" fill="#161b22"/>',
           '<circle cx="14" cy="11" r="5" fill="#ff5f56"/><circle cx="32" cy="11" r="5" fill="#ffbd2e"/><circle cx="50" cy="11" r="5" fill="#27c93f"/>',
           f'<text x="70" y="15" fill="#8b949e" font-size="11">{html.escape(label)} - Ollama, CPU only (num_gpu 0) - rendered from results/proof/{html.escape(label)}.log.txt</text>']
    for i, ln in enumerate(lines):
        col = "#7ee787" if ln.startswith("$") else ("#79c0ff" if ln.startswith("---") else ("#ffa657" if "tokens per second" in ln else "#c9d1d9"))
        svg.append(f'<text x="12" y="{40 + i * lh}" fill="{col}" xml:space="preserve">{html.escape(ln[:w + 20])}</text>')
    svg.append("</svg>")
    open(os.path.join(OUT, label + ".svg"), "w", encoding="utf-8").write("\n".join(svg))
    print(label, "| decode tok/s from the server:", round(rate, 2), "| log lines kept:", len(keep), "| files:", label + ".log.txt, " + label + ".svg")


main()
