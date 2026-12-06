"""Compare two quality runs of the same model on the same items (default flags vs flash attention off).
usage: accuracy_compare.py <name_default> <name_other> [N]     (file names results/raw/quality_<name>_<task>.jsonl)
Writes results/phase2_accuracy_fa0.md. Items are paired by idx; only the first N items of each task are used (default 30).
Paired test: exact two-sided McNemar (binomial on the questions where exactly one run is right). Also counts identical output text.
Stdlib only.
"""
import json, math, os, sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
RAW = os.path.join(ROOT, "results", "raw")
A, B = sys.argv[1], sys.argv[2]
N = int(sys.argv[3]) if len(sys.argv) > 3 else 30
OUTMD = os.path.join(ROOT, "results", "phase2_accuracy_fa0.md")
EXTRA = sys.argv[4:]  # optional extra names to also compare against A (control runs)


def load(name, task):
    d = {}
    p = os.path.join(RAW, f"quality_{name}_{task}.jsonl")
    for l in open(p, encoding="utf-8"):
        r = json.loads(l)
        if r["idx"] < N:
            d[r["idx"]] = r
    return d


def mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(0, k + 1)) / 2 ** n * 2
    return min(1.0, p)


def compare(a_name, b_name, label):
    rows = [f"| task | n paired | {a_name} correct | {b_name} correct | only {a_name} right | only {b_name} right | both right | both wrong | McNemar exact p | identical output text | truncated ({a_name} / {b_name}) | mean tokens ({a_name} / {b_name}) |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for task in ("gsm8k", "humaneval", "ifeval"):
        da, db = load(a_name, task), load(b_name, task)
        idx = sorted(set(da) & set(db))
        oa = [da[i]["ok"] for i in idx]
        ob = [db[i]["ok"] for i in idx]
        only_a = sum(1 for x, y in zip(oa, ob) if x and not y)
        only_b = sum(1 for x, y in zip(oa, ob) if y and not x)
        both = sum(1 for x, y in zip(oa, ob) if x and y)
        neither = len(idx) - only_a - only_b - both
        same = sum(1 for i in idx if da[i]["text"] == db[i]["text"])
        ta = sum(1 for i in idx if da[i]["finish"] == "length")
        tb = sum(1 for i in idx if db[i]["finish"] == "length")
        ma = sum((da[i]["completion_tokens"] or 0) for i in idx) / max(1, len(idx))
        mb = sum((db[i]["completion_tokens"] or 0) for i in idx) / max(1, len(idx))
        rows.append(f"| {task} | {len(idx)} | {sum(oa)} | {sum(ob)} | {only_a} | {only_b} | {both} | {neither} | {mcnemar(only_a, only_b):.3f} | {same} of {len(idx)} | {ta} / {tb} | {ma:.0f} / {mb:.0f} |")
        if task == "ifeval":
            la = sum(1 for i in idx if da[i]["extra"]["loose_all"])
            lb = sum(1 for i in idx if db[i]["extra"]["loose_all"])
            rows.append(f"| ifeval (loose, prompt level) | {len(idx)} | {la} | {lb} | | | | | | | | |")
    return [f"#### {label}\n"] + rows + [""]

md = ["### Phase 2 accuracy check: flash attention off vs default (SmallThinker-4B-A0.6B Q4_0, greedy, same harness)\n",
      f"Same items and same harness as the existing default run (first {N} items of each task in the fixed order, 6 slots, 8 threads, no thinking flag). Only the server flag -fa off differs. Scores use the harness scorers: GSM8K final number match, HumanEval pass on the unit tests, IFEval strict prompt level (loose shown on its own row).",
      "With 30 items per task a difference of one or two questions is well within chance. The McNemar test only uses the questions where exactly one run is right. Identical text counts show how often the two runs produced exactly the same answer text (parallel slots can make greedy outputs differ slightly even with the same flags, so a control run with identical flags is the fair baseline when it is available).\n"]
md += compare(A, B, f"{B} compared with {A}")
for c in EXTRA:
    md += compare(A, c, f"control: {c} compared with {A} (same flags as the default run, repeated)")
open(OUTMD, "w", encoding="utf-8").write("\n".join(md) + "\n")
print("\n".join(md))
