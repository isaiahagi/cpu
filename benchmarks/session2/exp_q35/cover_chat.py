"""Q2: share of the stock models' greedy chat tokens (T2 replies, re-tokenized with llama-tokenize) that each kept list contains,
and the share of replies with at least one token outside the list (greedy text would change there, at the latest).
usage: cover_chat.py RUN_ID"""
import json, os, re, subprocess, sys, tempfile
sys.stdout.reconfigure(encoding='utf-8')
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
TOK = os.path.join(ROOT, 'tools', 'llama.cpp-b13024', 'llama-tokenize.exe')
VOC = os.path.join(ROOT, 'models', 'qwen35_mtp', 'Qwen3.5-0.8B-Q4_0.gguf')
run = sys.argv[1]
R = [json.loads(l) for l in open(os.path.join(HERE, 'chat_runs.jsonl'), encoding='utf-8')]
keeps = {n: {int(l) for l in open(os.path.join(HERE, f'keep3_{f}.txt')) if l.strip() and not l.startswith('#')} for n, f in (('65536', 65536), ('98304', 98304), ('121929', 131072))}
for cfg in ('08_stock', '4b_stock'):
    reps = {r['prompt']: r['reply'] for r in R if r['run'] == run and r['config'] == cfg and r['round'] == 0}
    tot = {n: [0, 0, 0] for n in keeps}; ntok = 0; missed = {n: [] for n in keeps}
    for p, txt in sorted(reps.items()):
        with tempfile.NamedTemporaryFile('w', suffix='.txt', delete=False, encoding='utf-8') as f: f.write(txt); fn = f.name
        out = subprocess.run([TOK, '-m', VOC, '-f', fn, '--ids', '--log-disable', '--no-bos'], capture_output=True, text=True, encoding='utf-8', errors='replace').stdout
        os.unlink(fn)
        ids = [int(x) for x in re.search(r'\[([\d,\s]*)\]', out).group(1).split(',') if x.strip()]
        ntok += len(ids)
        for n, k in keeps.items():
            miss = [i for i in ids if i not in k]
            tot[n][0] += len(ids) - len(miss); tot[n][1] += bool(miss); tot[n][2] += 1
            missed[n] += miss
    print(f'{cfg}: {ntok} tokens in {len(reps)} replies')
    for n in keeps:
        print(f'  list {n}: {100*tot[n][0]/ntok:.2f}% of tokens kept; replies with a dropped token: {tot[n][1]}/{tot[n][2]}; distinct dropped ids: {len(set(missed[n]))}')
