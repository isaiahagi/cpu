"""Counts the draft steps of llama-server's n-gram self-speculation in the server logs of the question-answering runs.

A Windows user variable on the test PC (LLAMA_ARG_SPEC_TYPE=ngram-simple) switched the drafter on for every llama-server run
(see docs/HOW_WE_MEASURE.md). llama-server prints one line per finished request that had a draft step, for example
"draft acceptance = 0.129 (    4 accepted /    31 generated), mean len =  5.00". This script sums those lines per run and also
adds up the tokens the run wrote (the completion_tokens of the answer files), so the share of tokens that came from accepted drafts can be read off.

The server logs (results/raw/quality_<run>_server.log) are not published because they hold local file paths;
the totals are in results/raw/quality_draft_counts.json. A run without a log in the folder is skipped.

usage: python benchmarks/phase3/draft_counts.py
"""
import glob, json, os, re

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
RAW = os.path.join(ROOT, "results", "raw")
PAT = re.compile(r"\(\s*(\d+) accepted /\s*(\d+) generated\)")
TASKS = ("gsm8k", "humaneval", "ifeval")

out = {}
for path in sorted(glob.glob(os.path.join(RAW, "quality_*_server.log"))):
    run = os.path.basename(path)[len("quality_"):-len("_server.log")]
    n = acc = gen = 0
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            m = PAT.search(line)
            if m:
                n += 1
                acc += int(m.group(1))
                gen += int(m.group(2))
    written, answers = 0, 0
    for t in TASKS:
        fp = os.path.join(RAW, f"quality_{run}_{t}.jsonl")
        if os.path.exists(fp):
            with open(fp, encoding="utf-8") as f:
                for line in f:
                    r = json.loads(line)
                    written += int(r.get("completion_tokens") or 0)
                    answers += 1
    out[run] = {"answers": answers, "requests_with_a_draft_step": n, "draft_tokens_generated": gen, "draft_tokens_accepted": acc,
                "tokens_written": written, "accepted_share_of_tokens_written": round(acc / written, 4) if written else None}

with open(os.path.join(RAW, "quality_draft_counts.json"), "w", encoding="utf-8", newline="\n") as f:
    json.dump(out, f, indent=1)
    f.write("\n")
for run, v in out.items():
    print(run, v)
