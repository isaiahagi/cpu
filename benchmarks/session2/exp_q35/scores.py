"""30-question scores (correct of the first 30 items per task, 'ok' field written by run_eval_local.py). usage: scores.py NAME..."""
import json, os, sys
RAW = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'exp_100q', 'quality', 'results', 'raw')
print('| model | GSM8K (math) | HumanEval (code) | IFEval (instructions) | total of 90 | stopped at the length limit |')
print('|---|---|---|---|---|---|')
for name in sys.argv[1:]:
    row = []; tot = 0; full = True; cut = 0
    for task in ('gsm8k', 'humaneval', 'ifeval'):
        p = os.path.join(RAW, f'quality_{name}_{task}.jsonl')
        if not os.path.exists(p): row.append('-'); full = False; continue
        items = {}
        for l in open(p, encoding='utf-8'):
            d = json.loads(l); items[d['idx']] = d
        n = len(items); ok = sum(bool(d.get('ok')) for d in items.values()); cut += sum(d.get('finish') == 'length' for d in items.values())
        row.append(f'{ok}/{n}'); tot += ok; full &= n == 30
    print(f'| {name} | ' + ' | '.join(row) + f' | {tot if full else "incomplete"} | {cut} |')
