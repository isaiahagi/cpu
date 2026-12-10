"""Summarise chat_runs.jsonl by the rules in README.md (rule G, rule L, speed ratios). usage: analyze_chat.py RUN_ID"""
import json, os, statistics as st, sys
sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
run = sys.argv[1]
R = [json.loads(l) for l in open(os.path.join(HERE, 'chat_runs.jsonl'), encoding='utf-8')]
R = [r for r in R if r['run'] == run]
cfgs = []
for r in R:
    if r['config'] not in cfgs: cfgs.append(r['config'])
by = {c: [r for r in R if r['config'] == c] for c in cfgs}
print(f'run {run}: {len(R)} replies; machine load before each reply: median {st.median(r["load_before"] for r in R)}%, max {max(r["load_before"] for r in R)}%, replies above 30%: {sum(r["load_before"] > 30 for r in R)}')
print('\n| config | replies | mean tok/s | round means | min | max | replies >= 60 | draft accepted | rule G (>= 60) |')
print('|---|---|---|---|---|---|---|---|---|')
for c in cfgs:
    xs = [r['tps'] for r in by[c]]
    rm = [st.mean(r['tps'] for r in by[c] if r['round'] == k) for k in sorted({r['round'] for r in by[c]})]
    dn = sum(r['draft_n'] or 0 for r in by[c]); da = sum(r['draft_acc'] or 0 for r in by[c])
    acc = f'{da}/{dn} ({100*da/dn:.0f}%)' if dn else '-'
    g = 'PASS' if st.mean(xs) >= 60 and min(rm) >= 60 else 'no'
    print(f'| {c} | {len(xs)} | {st.mean(xs):.1f} | {", ".join(f"{m:.1f}" for m in rm)} | {min(xs):.1f} | {max(xs):.1f} | {sum(x >= 60 for x in xs)}/{len(xs)} | {acc} | {g} |')
def ratio(a, b):
    k = {(r['round'], r['prompt']): r['tps'] for r in by[a]}
    rs = [r['tps'] / k[(r['round'], r['prompt'])] for r in by[b] if (r['round'], r['prompt']) in k]
    return st.mean(rs), min(rs), max(rs), len(rs)
print('\nSpeed ratios (same prompt, same round):')
for a, b in [('08_stock', '08_p65'), ('08_stock', '08_p65_mtp1'), ('08_p65', '08_p65_mtp1'), ('08_stock', '08_p122'), ('08_stock', '08_p122_mtp1'), ('08_p122', '08_p122_mtp1'),
             ('4b_stock', '4b_stock_mtp3'), ('4b_stock', '4b_p65_mtp3'), ('4b_stock_mtp3', '4b_p65_mtp3')]:
    if a in by and b in by:
        m, lo, hi, n = ratio(a, b); print(f'  {b} / {a}: x{m:.3f} (range x{lo:.3f} to x{hi:.3f}, n={n})')
print('\nSame reply text (rule L and head checks), per (round, prompt):')
def same(a, b):
    k = {(r['round'], r['prompt']): r['reply'] for r in by[a]}
    pairs = [(r['reply'], k[(r['round'], r['prompt'])], r['prompt']) for r in by[b] if (r['round'], r['prompt']) in k]
    diff = []
    for x, y, p in pairs:
        if x != y:
            i = next((j for j in range(min(len(x), len(y))) if x[j] != y[j]), min(len(x), len(y)))
            diff.append((p, i, y[max(0, i-25):i+25].replace('\n', '\\n'), x[max(0, i-25):i+25].replace('\n', '\\n')))
    return len(pairs) - len(diff), len(pairs), diff
for a, b in [('08_p65', '08_p65_mtp1'), ('08_p122', '08_p122_mtp1'), ('4b_stock', '4b_stock_mtp3'), ('08_stock', '08_p65'), ('08_stock', '08_p122'), ('4b_stock', '4b_p65_mtp3'), ('08_stock', '08_stock')]:
    if a in by and b in by:
        s, n, d = same(a, b); print(f'  {b} vs {a}: {s}/{n} identical')
        seen = set()
        for p, i, ya, xb in d:
            if p in seen: continue
            seen.add(p); print(f'     prompt {p}: first difference at char {i}: [{a}] ...{ya}...  [{b}] ...{xb}...')
# stability across rounds of the same config
print('\nSame config, rounds identical?')
for c in cfgs:
    by_p = {}
    for r in by[c]: by_p.setdefault(r['prompt'], set()).add(r['reply'])
    print(f'  {c}: prompts with one text across rounds: {sum(len(v) == 1 for v in by_p.values())}/{len(by_p)}')
