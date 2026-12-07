"""Phase 3, track C, step 1: how much more does it cost to run a batch of N tokens than 1 token?

Speculative decoding guesses several tokens ahead and checks them all in one pass of the model. That pass reads the
weights once, but it does more math, and for a mixture-of-experts model it may touch more experts. This script measures
the cost of an N-token pass, with logits computed for all N tokens (as a check needs), at a very short context.

Tool: official llama.cpp b13024 llama-batched-bench. It decodes N parallel sequences, one token each per step, with logits
for every token. Each step is therefore an N-token batch. The tokens are random, so for MoE models the experts chosen
are probably less alike than in real text. The result is an upper bound on the cost for MoE models (label it so).
Context depth here is only 16 to 64 tokens, so attention cost is negligible: this is the weight-side cost.

Design: 3 blocks. In each block every model is run once in random order (seed 31). One launch = one program run with the
list of N values 1,2,3,4,5,6,8 repeated twice, after one throwaway N=1 warm-up row. Step time = t_tg / n_steps.
Per launch and N the value is the mean of its two rows. Report: per model, per N, the mean over launches, min to max,
the cost ratio c(N) = step(N) / step(1), and the best-case speedup N / c(N) (every guessed token accepted).
Then the calculated speedup for acceptance probability a per guessed token: E[tokens] = (1 - a^N) / (1 - a), speedup = E[tokens] / c(N).
Writes results/raw/phase3_verify_launches.jsonl and results/phase3_verify_curve.md.

usage: verify_curve.py            run and write the report
       verify_curve.py report [run_id]
"""
import datetime, json, os, random, statistics as st, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
ENG = os.path.join(ROOT, "tools", "llama.cpp-b13024", "llama-batched-bench.exe")
MODELS = {  # name: (file, threads) threads = best count from paper 2 or from the Phase 3 survey
    "smallthinker-4b-a0.6b-q4_0": ("SmallThinker-4B-A0.6B-Instruct.Q4_0.gguf", 4),   # mixture of experts, 4 of 32 experts per token
    "lfm2.5-8b-a1b-q4_0": ("LFM2.5-8B-A1B-Q4_0.gguf", 4),                           # mixture of experts
    "ling-3.0-tiny-q4km": ("Ling-3.0-tiny-Q4_K_M.gguf", 6),                          # mixture of experts
    "llama3.2-3b-q4km": ("Llama-3.2-3B-Instruct-Q4_K_M.gguf", 5),                    # dense
    "qwen3-4b-q4km": ("Qwen3-4B-Instruct-Q4_K_M.gguf", 6),                           # dense
}
NS = [1, 2, 3, 4, 5, 6, 8]
PL_LIST = [1] + NS + NS  # first 1 is the throwaway warm-up row
NPP, NTG = 16, 48
BLOCKS = 3
OUT = os.path.join(ROOT, "results", "raw", "phase3_verify_launches.jsonl")
MD = os.path.join(ROOT, "results", "phase3_verify_curve.md")
REPORT_ONLY = len(sys.argv) > 1 and sys.argv[1] == "report"
RUN_ID = sys.argv[2] if REPORT_ONLY and len(sys.argv) > 2 else datetime.datetime.now().strftime("ver%Y%m%dT%H%M%S")


def launch(model):
    fn, t = MODELS[model]
    cmd = [ENG, "-m", os.path.join(ROOT, "models", fn), "-c", "1024", "-b", "2048", "-ub", "512", "-npp", str(NPP), "-ntg", str(NTG),
           "-npl", ",".join(map(str, PL_LIST)), "-t", str(t), "--output-format", "jsonl"]
    t0 = datetime.datetime.now()
    with tempfile.TemporaryFile("w+", encoding="utf-8", errors="replace") as fo, tempfile.TemporaryFile("w+", encoding="utf-8", errors="replace") as fe:
        r = subprocess.run(cmd, stdout=fo, stderr=fe)
        fo.seek(0); fe.seek(0)
        txt, err = fo.read(), fe.read()
        if r.returncode != 0:
            raise SystemExit(f"launch failed ({model}, code {r.returncode}): {err[-500:]}")
    rows = [json.loads(l) for l in txt.splitlines() if l.strip().startswith("{")]
    return rows, t0, datetime.datetime.now()


if not REPORT_ONLY:
    rng = random.Random(31)
    seq = 0
    with open(OUT, "a", encoding="utf-8") as f:
        for b in range(1, BLOCKS + 1):
            order = list(MODELS)
            rng.shuffle(order)
            for pos, m in enumerate(order, 1):
                rows, t0, t1 = launch(m)
                seq += 1
                f.write(json.dumps({"run_id": RUN_ID, "seq": seq, "block": b, "position": pos, "model": m, "threads": MODELS[m][1], "npp": NPP, "ntg": NTG,
                                    "start": t0.isoformat(timespec="seconds"), "end": t1.isoformat(timespec="seconds"),
                                    "rows": [{"pl": r["pl"], "t_tg": r["t_tg"], "n_kv": r["n_kv"], "flash_attn": r.get("flash_attn"), "n_threads": r.get("n_threads")} for r in rows]}) + "\n")
                f.flush()
                step1 = [1000 * r["t_tg"] / NTG for r in rows[1:] if r["pl"] == 1]
                print(seq, "block", b, "pos", pos, m, "N=1 step ms", [round(x, 1) for x in step1], flush=True)

allrows = [r for r in (json.loads(l) for l in open(OUT, encoding="utf-8")) if r.get("run_id") == RUN_ID]
md = [f"### Phase 3 check cost: time of one step that processes N tokens (logits for all N), at a very short context\n",
      f"Run id: {RUN_ID}. Official llama.cpp b13024 llama-batched-bench, N parallel sequences with random tokens, {NTG} steps per row, prompt {NPP} tokens. "
      "Per launch each N is measured twice (mean used) after a throwaway warm-up row. Blocks: " + str(BLOCKS) + ", model order shuffled in each block.",
      "Random tokens: for the MoE model (SmallThinker) the experts chosen for the N tokens are probably less alike than in real text, so its cost here is likely an upper bound.\n"]
for m in MODELS:
    rs = [r for r in allrows if r["model"] == m]
    if not rs:
        continue
    per = {n: [] for n in NS}
    for r in rs:
        for n in NS:
            v = [1000 * x["t_tg"] / r["ntg"] for x in r["rows"][1:] if x["pl"] == n]
            if v:
                per[n].append(st.mean(v))
    base = st.mean(per[1])
    md.append(f"#### {m} ({len(rs)} launches, {MODELS[m][1]} threads)\n")
    md.append("| N | step ms (mean) | min to max | c(N) = step(N) / step(1) | best case speedup N / c(N) | speedup if each guess is right with prob 0.6 | 0.8 | 0.9 |")
    md.append("|---|---|---|---|---|---|---|---|")
    for n in NS:
        v = per[n]
        c = st.mean(v) / base
        sp = lambda a: ((1 - a ** n) / (1 - a)) / c
        md.append(f"| {n} | {st.mean(v):.1f} | {min(v):.1f} to {max(v):.1f} | {c:.2f} | {n / c:.2f} | {sp(0.6):.2f} | {sp(0.8):.2f} | {sp(0.9):.2f} |")
    md.append("")
md.append("The speedup columns are CALCULATED from the measured c(N) and an assumed chance that each guessed token is accepted (guesses assumed independent). They ignore the cost of making the guesses.")
md.append("\nRaw per launch data: results/raw/phase3_verify_launches.jsonl (filter on the run id above).")
open(MD, "w", encoding="utf-8").write("\n".join(md) + "\n")
print("\n".join(md))
