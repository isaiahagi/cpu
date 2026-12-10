"""[exp_100b copy for Qwen2.5-0.5B-Instruct] Kept lists for a pruned head: the exp_list3 v3 recipe (build_keep3.py), AutoMapper-free from the
start (the C# domain is exp_list3/corpus/cs_noAutoMapper.txt), with R1's own tokenizer. Writes r1keep/counts3.json and
r1keep/keep3_<N>.txt. usage: build_keep_r1.py count | keep N...   (session2 venv, -I)"""
import importlib.util, json, os, re, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__)); S2 = os.path.dirname(HERE); ROOT = os.path.dirname(S2)
spec = importlib.util.spec_from_file_location('b3', os.path.join(S2, 'exp_list3', 'build_keep3.py'))
b3 = importlib.util.module_from_spec(spec); spec.loader.exec_module(b3)
VOCAB = os.path.join(ROOT, 'models', 'qwen25_05b', 'qwen2.5-0.5b-instruct-q4_0.gguf')
OUT = os.path.join(HERE, 'q25keep')
b3.MODEL = VOCAB; b3.bk.MODEL = VOCAB; b3.HERE = OUT
def count():
    res = {}
    for k in b3.DOMAINS:
        if k in ('chat', 'python', 'ccode'): p = os.path.join(b3.OLD, k + '.txt')
        elif k == 'cs': p = os.path.join(b3.CORP, 'cs_noAutoMapper.txt')
        else: p = os.path.join(b3.CORP, k + '.txt')
        r = subprocess.run([b3.TOK, '-m', VOCAB, '-f', p, '--ids', '--log-disable'], capture_output=True, text=True, encoding='utf-8', errors='replace')
        ids = [int(x) for x in re.search(r'\[([\d,\s]*)\]', r.stdout).group(1).split(',') if x.strip()]
        c = {}
        for i in ids: c[i] = c.get(i, 0) + 1
        res[k] = {'n': len(ids), 'counts': c}; print(k, len(ids), 'tokens,', len(c), 'distinct', flush=True)
    json.dump(res, open(os.path.join(OUT, 'counts3.json'), 'w'))
if __name__ == '__main__':
    if sys.argv[1] == 'count': count()
    elif sys.argv[1] == 'keep': b3.keep([int(x) for x in sys.argv[2:]])
