"""Kept lists for a pruned Qwen3.5 output head: the exp_list3 v3 recipe (build_keep3.py) unchanged, with the Qwen3.5 vocabulary
(248,320 tokens) instead of SmallThinker's. Same 19 corpora, same protected classes, same frequency fill.
Writes counts3.json and keep3_<N>.txt into this folder (exp_q35).
usage: build_keep_q35.py count | keep N... | classes
Run with the session2 venv and -I."""
import importlib.util, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
S2 = os.path.dirname(HERE); ROOT = os.path.dirname(S2)
spec = importlib.util.spec_from_file_location('b3', os.path.join(S2, 'exp_list3', 'build_keep3.py'))
b3 = importlib.util.module_from_spec(spec); spec.loader.exec_module(b3)
VOCAB_MODEL = os.path.join(ROOT, 'models', 'Qwen3.5-2B-Q4_K_M.gguf')   # same tokenizer as Qwen3.5-0.8B (checked separately)
b3.MODEL = VOCAB_MODEL; b3.bk.MODEL = VOCAB_MODEL; b3.HERE = HERE
if __name__ == '__main__':
    a = sys.argv[1:]
    if a[0] == 'count': b3.count()
    elif a[0] == 'keep': b3.keep([int(x) for x in a[1:]])
    elif a[0] == 'classes':
        _, _, _, P1, P2, P3, P5, _ = b3.classes(); print('P1', len(P1), 'P2', len(P2), 'P3', len(P3), 'P5', len(P5), 'union', len(P1 | P2 | P3 | P5))


def noam(sizes):
    """AutoMapper-free variant (the published one): recount only the C# domain from exp_list3/corpus/cs_noAutoMapper.txt,
    keep every other domain's counts, write noam/counts3.json and noam/keep3_<N>.txt."""
    import json, re, subprocess
    out = os.path.join(HERE, 'noam'); os.makedirs(out, exist_ok=True)
    res = json.load(open(os.path.join(HERE, 'counts3.json')))
    r = subprocess.run([b3.TOK, '-m', VOCAB_MODEL, '-f', os.path.join(S2, 'exp_list3', 'corpus', 'cs_noAutoMapper.txt'), '--ids', '--log-disable'],
                       capture_output=True, text=True, encoding='utf-8', errors='replace')
    ids = [int(x) for x in re.search(r'\[([\d,\s]*)\]', r.stdout).group(1).split(',') if x.strip()]
    c = {}
    for i in ids: c[i] = c.get(i, 0) + 1
    res['cs'] = {'n': len(ids), 'counts': c}
    print('cs (no AutoMapper)', len(ids), 'tokens,', len(c), 'distinct')
    json.dump(res, open(os.path.join(out, 'counts3.json'), 'w'))
    b3.HERE = out; b3.keep(sizes)


if __name__ == '__main__' and sys.argv[1] == 'noam':
    noam([int(x) for x in sys.argv[2:]])
