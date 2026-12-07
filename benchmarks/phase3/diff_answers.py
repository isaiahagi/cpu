"""Compares the answers of two quality runs question by question (same questions, same harness).

For each of GSM8K, HumanEval and IFEval it prints: how many answer texts are identical, how many questions went from right to wrong ("worse") and from
wrong to right ("better") with their question numbers, and then the exact two-sided sign test on the two counts summed over the three tests.
A run is the set of files results/raw/quality_<name>_<task>.jsonl written by benchmarks/quality/run_eval.py.

usage: diff_answers.py BASE_NAME TEST_NAME [TEST_NAME ...]
example: diff_answers.py smallthinker-4b-a0.6b-q4_0 smallthinker-4b-a0.6b-q4_0_ctl smallthinker-4b-a0.6b-q4_0_fa0 smallthinker-head-q5k smallthinker-head-q4k smallthinker-prune65k
"""
import json, math, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.abspath(os.path.join(HERE, "..", "..", "results", "raw"))
TASKS = ("gsm8k", "humaneval", "ifeval")


def load(name, task):
    d = {}
    with open(os.path.join(RAW, f"quality_{name}_{task}.jsonl"), encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            d[r["idx"]] = r
    return d


def sign_test(worse, better):
    n = worse + better
    if n == 0:
        return 1.0
    k = min(worse, better)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def main():
    base, tests = sys.argv[1], sys.argv[2:]
    for test in tests:
        same, worse, better = [], 0, 0
        print(f"== {test} against {base}")
        for task in TASKS:
            a, b = load(base, task), load(test, task)
            ids = sorted(set(a) & set(b))
            same.append(sum(1 for i in ids if a[i]["text"] == b[i]["text"]))
            w = [i for i in ids if a[i]["ok"] and not b[i]["ok"]]
            g = [i for i in ids if not a[i]["ok"] and b[i]["ok"]]
            worse += len(w)
            better += len(g)
            print(f"   {task}: right {sum(a[i]['ok'] for i in ids)} -> {sum(b[i]['ok'] for i in ids)} of {len(ids)}; identical text {same[-1]}; worse {w}; better {g}")
        print(f"   identical text (math / code / instructions): {same[0]} / {same[1]} / {same[2]} of 30; worse {worse}, better {better}; exact sign test p = {sign_test(worse, better):.3f}")


main()
