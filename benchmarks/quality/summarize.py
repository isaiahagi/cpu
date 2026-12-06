"""Summarise quality results (markdown to stdout). Stdlib only.

Per model and task: n scored, accuracy, Wilson 95% interval, truncated outputs (finish_reason=length), mean completion tokens.
IFEval: prompt-level and instruction-level accuracy, strict and loose (official Google definitions).
Pilot runs (name starts with 'pilot') are ignored.
"""
import glob, json, math, os, statistics as st, sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RAW = os.path.join(ROOT, "results", "raw")
ORDER = ["bonsai2-2b-q2_0", "bitnet-2b4t-tq2_0", "qwen3.5-2b-q4km", "bonsai2-4b-q2_0", "smallthinker-4b-a0.6b-q4_0",
         "llama3.2-3b-q4km", "qwen3-4b-inst-q4km", "qwen3.5-4b-q4km"]


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"),) * 2
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


# usage: summarize.py [N]   -> only the first N items of each task's fixed order (idx < N); no argument = everything completed
LIMIT = int(sys.argv[1]) if len(sys.argv) > 1 else None


def rows(model, task):
    p = os.path.join(RAW, f"quality_{model}_{task}.jsonl")
    if not os.path.exists(p):
        return []
    seen = {}
    for l in open(p, encoding="utf-8"):
        try:
            r = json.loads(l)
            seen[r["idx"]] = r
        except Exception:
            pass
    return [seen[i] for i in sorted(seen) if LIMIT is None or i < LIMIT]


def cell(rs):
    if not rs:
        return "pending"
    k = sum(r["ok"] for r in rs); n = len(rs)
    lo, hi = wilson(k, n)
    tr = sum(1 for r in rs if r["finish"] == "length")
    done = [r for r in rs if r["finish"] != "length"]
    kd = sum(r["ok"] for r in done)
    comp = f", {100*kd/len(done):.0f}% of the {len(done)} completed" if done else ""
    return f"{100*k/n:.1f}% ({k}/{n}) [{100*lo:.0f}-{100*hi:.0f}] trunc {tr}{comp}"


print("| model | GSM8K (reasoning) | HumanEval pass@1 (coding) | IFEval prompt-level strict |")
print("|---|---|---|---|")
for m in ORDER:
    print(f"| {m} | {cell(rows(m,'gsm8k'))} | {cell(rows(m,'humaneval'))} | {cell(rows(m,'ifeval'))} |")
print("\n(accuracy, correct/n, [Wilson 95% interval, %], trunc = outputs cut by the token limit and scored as-is)")

print("\nIFEval detail:\n")
print("| model | n | prompt strict | prompt loose | instruction strict | instruction loose |")
print("|---|---|---|---|---|---|")
for m in ORDER:
    rs = rows(m, "ifeval")
    if not rs:
        print(f"| {m} | 0 | pending | | | |")
        continue
    ps = sum(r["ok"] for r in rs) / len(rs)
    pl = sum(1 for r in rs if r["extra"] and r["extra"].get("loose_all")) / len(rs)
    si = [x for r in rs for x in (r["extra"] or {}).get("strict_ids", [])]
    li = [x for r in rs for x in (r["extra"] or {}).get("loose_ids", [])]
    print(f"| {m} | {len(rs)} | {100*ps:.1f}% | {100*pl:.1f}% | {100*sum(si)/max(1,len(si)):.1f}% | {100*sum(li)/max(1,len(li)):.1f}% |")

print("\nGeneration length and wall time:\n")
print("| model | task | n | mean completion tokens | median | mean secs/item (6 parallel slots) |")
print("|---|---|---|---|---|---|")
for m in ORDER:
    for t in ("gsm8k", "humaneval", "ifeval"):
        rs = rows(m, t)
        if rs:
            ct = [r["completion_tokens"] or 0 for r in rs]
            print(f"| {m} | {t} | {len(rs)} | {st.mean(ct):.0f} | {st.median(ct):.0f} | {st.mean(r['secs'] for r in rs):.0f} |")
