"""Phase 3: proof that a model really loads and runs on the CPU only, from a real run.

Runs the official llama.cpp b13024 llama-completion (CPU build, no GPU) on one model with one prompt, keeps the COMPLETE raw log
(command, loading messages, generated text, timing summary) and also writes an SVG image that shows the most important lines of that
log in a terminal style. The image is a RENDERING of the raw log, not a screenshot of a window; the raw log sits next to it.
Paths with the PC user name are replaced before anything is written.

usage: make_proof.py LABEL MODEL.gguf [threads] [n_predict] [extra llama-completion args ...]
writes: results/proof/LABEL.log.txt  and  results/proof/LABEL.svg
"""
import html, os, re, subprocess, sys, datetime

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
ENG = os.path.join(ROOT, "tools", "llama.cpp-b13024", "llama-completion.exe")
OUT = os.path.join(ROOT, "results", "proof")
PROMPT = "Explain in two sentences why memory bandwidth limits how fast a language model can write text on a CPU."


def clean(t):
    t = re.sub(r"[A-Za-z]:(\\\\|\\|/)Users(\\\\|\\|/)[^\\/\s\"']+(\\\\|\\|/)Downloads(\\\\|\\|/)crack-the-cpu", "<project>", t, flags=re.I)
    t = re.sub(r"[A-Za-z]:(\\\\|\\|/)Users(\\\\|\\|/)[^\\/\s\"']+", "<home>", t, flags=re.I)
    # bare user name and computer name of whoever runs this script (taken from the environment, never written in this file)
    for var, rep in (("USERNAME", "user"), ("COMPUTERNAME", "pc")):
        name = os.environ.get(var, "")
        if len(name) >= 3:
            t = re.sub(re.escape(name), rep, t, flags=re.I)
    return t


def main():
    label, model = sys.argv[1], sys.argv[2]
    threads = sys.argv[3] if len(sys.argv) > 3 else "4"
    n = sys.argv[4] if len(sys.argv) > 4 else "96"
    extra = sys.argv[5:]
    os.makedirs(OUT, exist_ok=True)
    cmd = [ENG, "-m", model, "-p", PROMPT, "-n", n, "-t", threads, "-no-cnv", "--temp", "0", "-ngl", "0", "--no-display-prompt"] + extra
    t0 = datetime.datetime.now()
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    err, out = clean(r.stderr), clean(r.stdout)
    shown_cmd = "llama-completion -m " + os.path.basename(model) + " -p \"" + PROMPT + "\" -n " + n + " -t " + threads + " -ngl 0 --temp 0 " + " ".join(extra)
    raw = [f"# run {t0.isoformat(timespec='seconds')}  exit code {r.returncode}", "$ " + shown_cmd.strip(), "", "---- messages printed while loading and running (stderr) ----", err.rstrip(), "", "---- text the model wrote (stdout) ----", out.rstrip(), ""]
    open(os.path.join(OUT, label + ".log.txt"), "w", encoding="utf-8").write("\n".join(raw))
    # pick the lines that matter for a short picture
    keep = []
    pats = [r"system_info", r"print_info: (arch|model type|model params|file type|file size|n_layer|n_expert)", r"load_tensors: .*CPU", r"offloaded \d+/\d+ layers", r"llama_context: (n_ctx|n_batch)\s",
            r"llama_perf_(sampler|context)_print", r"eval time", r"prompt eval time", r"total time", r"tokens per second"]
    for ln in err.splitlines():
        if any(re.search(p, ln) for p in pats):
            keep.append(re.sub(r"^\s*\d+\.\d+\.\d+\.\d+\s+[A-Z]\s+", "", ln).strip())
    gen = " ".join(out.split())
    lines = ["$ " + shown_cmd.strip(), ""] + keep[:14] + ["", "--- generated text ---"] + [gen[i:i + 112] for i in range(0, min(len(gen), 560), 112)] + [""] + [k for k in keep[14:] if "eval time" in k or "total time" in k or "tokens per second" in k][:4]
    w = 118
    fs, lh = 13, 18
    h = 24 + lh * len(lines) + 16
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{int(w * 7.9)}" height="{h}" viewBox="0 0 {int(w * 7.9)} {h}" font-family="Consolas, Menlo, monospace" font-size="{fs}">',
           f'<rect width="100%" height="100%" rx="8" fill="#0d1117"/><rect width="100%" height="22" rx="8" fill="#161b22"/>',
           '<circle cx="14" cy="11" r="5" fill="#ff5f56"/><circle cx="32" cy="11" r="5" fill="#ffbd2e"/><circle cx="50" cy="11" r="5" fill="#27c93f"/>',
           f'<text x="70" y="15" fill="#8b949e" font-size="11">{html.escape(label)} - CPU only (-ngl 0) - rendered from results/proof/{html.escape(label)}.log.txt</text>']
    for i, ln in enumerate(lines):
        col = "#7ee787" if ln.startswith("$") else ("#79c0ff" if ln.startswith("---") else ("#ffa657" if ("tokens per second" in ln or "eval time" in ln) else "#c9d1d9"))
        svg.append(f'<text x="12" y="{40 + i * lh}" fill="{col}" xml:space="preserve">{html.escape(ln[:w + 20])}</text>')
    svg.append("</svg>")
    open(os.path.join(OUT, label + ".svg"), "w", encoding="utf-8").write("\n".join(svg))
    m = re.search(r"eval time =.*?([\d.]+) tokens per second", err.split("prompt eval time")[-1]) if "prompt eval time" in err else None
    print(label, "exit", r.returncode, "| decode tok/s from the log:", m.group(1) if m else "not found", "| files:", label + ".log.txt, " + label + ".svg")


main()
