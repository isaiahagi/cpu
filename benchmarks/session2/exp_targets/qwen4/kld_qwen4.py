"""Phase 3: how much does a model change shift the model's answers? (KL divergence and top-1 agreement)

Method (llama.cpp's own tool): llama-perplexity first runs the BASELINE model over a fixed text and saves its logits
(--kl-divergence-base). Then it runs a CHANGED model (smaller output head, other build, other setting) over the same text and compares
the two probability distributions for every token: mean KL divergence, its percentiles, and how often both models rank the same token first
("same top p"). Lower KL is closer to the baseline. KL divergence is deterministic for one text, so it needs no repeat runs, but it is
measured on a limited text, so each mean has a standard error that the tool prints.

The text is built from public data we already have (GSM8K, IFEval, HumanEval prompts, llama.cpp docs and our own papers) by build_text().

usage: kld_compare.py text                              build the text file once
       kld_compare.py base MODEL.gguf [TAG]             save baseline logits for MODEL (TAG names the logits file)
       kld_compare.py cmp  MODEL.gguf TAG [LABEL] [-- extra llama-perplexity args]   compare MODEL against baseline logits TAG
Results are appended to results/raw/phase3_kld.jsonl and printed.
"""
import json, os, random, re, subprocess, sys, datetime

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))   # exp_targets/qwen4 copy
PPL = os.environ.get("KLD_ENGINE") or os.path.join(ROOT, "tools", "llama.cpp-b13024", "llama-perplexity.exe")  # KLD_ENGINE: another llama-perplexity program (for example the kernel build)
TEXT = os.path.join(ROOT, "models", "variants", "kld_text.txt")
LOGDIR = os.path.join(ROOT, "models", "variants")
OUT = os.path.join(HERE, "kld_qwen4.jsonl")
CHUNKS = 12   # exp_q35: half the text (the 248,320-token vocabulary makes the base logits 3 GB at 12 chunks)
CTX = 512


def build_text():
    rng = random.Random(7)
    segs = []
    q = os.path.join(ROOT, "benchmarks", "quality", "data")
    with open(os.path.join(q, "gsm8k_test.jsonl"), encoding="utf-8") as f:
        for i, l in enumerate(f):
            if i >= 120: break
            d = json.loads(l); segs.append("Question: " + d["question"].strip() + "\nAnswer: " + d["answer"].strip())
    with open(os.path.join(q, "ifeval.jsonl"), encoding="utf-8") as f:
        for i, l in enumerate(f):
            if i >= 120: break
            segs.append("Instruction: " + json.loads(l)["prompt"].strip())
    with open(os.path.join(q, "humaneval.jsonl"), encoding="utf-8") as f:
        for i, l in enumerate(f):
            if i >= 40: break
            d = json.loads(l); segs.append(d["prompt"].rstrip() + "\n" + d["canonical_solution"].rstrip())
    docs = [os.path.join(ROOT, "tools", "src", "llama.cpp-b13024", "docs", n) for n in ("speculative.md", "build.md")]
    docs += [os.path.join(ROOT, "papers", n) for n in sorted(os.listdir(os.path.join(ROOT, "papers"))) if n.endswith(".md")]
    for p in docs:
        t = open(p, encoding="utf-8", errors="replace").read()
        paras = [x.strip() for x in re.split(r"\n\s*\n", t) if len(x.strip()) > 200]
        segs += paras[:60]
    rng.shuffle(segs)
    os.makedirs(os.path.dirname(TEXT), exist_ok=True)
    open(TEXT, "w", encoding="utf-8").write("\n\n".join(segs) + "\n")
    print("text:", len(segs), "segments,", os.path.getsize(TEXT) // 1024, "KB ->", os.path.relpath(TEXT, ROOT))


def run(model, extra, mode, tag):
    base_file = os.path.join(LOGDIR, f"kld_base_{tag}.bin")
    cmd = [PPL, "-m", model, "-f", TEXT, "-c", str(CTX), "-b", str(CTX), "--chunks", str(CHUNKS), "-t", "8"]
    cmd += (["--kl-divergence-base", base_file] if mode == "base" else ["--kl-divergence-base", base_file, "--kl-divergence"]) + extra
    t0 = datetime.datetime.now()
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    txt = r.stdout + "\n" + r.stderr
    if r.returncode != 0:
        print(txt[-2500:]); raise SystemExit("llama-perplexity failed")
    return txt, (datetime.datetime.now() - t0).total_seconds()


def parse(txt):
    res = {}
    pats = {"mean_kld": r"Mean\s+KLD:\s+([\d.eE+-]+)\s+±\s+([\d.eE+-]+)", "median_kld": r"Median\s+KLD:\s+([\d.eE+-]+)", "p99_kld": r"99\.0%\s+KLD:\s+([\d.eE+-]+)",
            "p999_kld": r"99\.9%\s+KLD:\s+([\d.eE+-]+)", "max_kld": r"Maximum KLD:\s+([\d.eE+-]+)", "same_top_p": r"Same top p:\s+([\d.]+)\s+±\s+([\d.]+)",
            "rms_dp": r"RMS Δp\s*:\s+([\d.]+)\s+±\s+([\d.]+)", "ppl_q": r"Mean PPL\(Q\)\s*:\s+([\d.]+)\s+±\s+([\d.]+)", "ppl_base": r"Mean PPL\(base\)\s*:\s+([\d.]+)\s+±\s+([\d.]+)"}
    for k, p in pats.items():
        m = re.search(p, txt)
        if m:
            res[k] = [float(x) for x in m.groups()] if len(m.groups()) > 1 else float(m.group(1))
    return res


def main():
    a = sys.argv[1:]
    if not a: print(__doc__); return
    if a[0] == "text":
        build_text(); return
    extra = a[a.index("--") + 1:] if "--" in a else []
    a = a[:a.index("--")] if "--" in a else a
    if a[0] == "base":
        model = os.path.abspath(a[1]); tag = a[2] if len(a) > 2 else "default"
        txt, secs = run(model, extra, "base", tag)
        print(f"baseline saved for tag {tag} in {secs:.0f} s"); print("\n".join(txt.splitlines()[-12:]))
    elif a[0] == "cmp":
        model = os.path.abspath(a[1]); tag = a[2]; label = a[3] if len(a) > 3 else os.path.basename(model)
        txt, secs = run(model, extra, "cmp", tag)
        r = parse(txt)
        rec = {"time": datetime.datetime.now().isoformat(timespec="seconds"), "label": label, "model": os.path.basename(model), "tag": tag, "extra": extra,
               "engine": os.path.relpath(PPL, ROOT) if PPL.startswith(ROOT) else os.path.basename(PPL), "env": {k: v for k, v in os.environ.items() if k.startswith(("GGML_FA_", "LLAMA_PRUNED", "LLAMA_EXPERT"))},
               "chunks": CHUNKS, "ctx": CTX, "seconds": round(secs), **r}
        open(OUT, "a", encoding="utf-8").write(json.dumps(rec) + "\n")
        print(json.dumps(rec, indent=1))
    else:
        print(__doc__)


main()
