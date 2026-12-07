"""Post-hoc check (not a timing run; written after S1b): which tokens of the S1 prompts and answers lie outside the kept set of the
pruned file (metadata pruned_head.ids), i.e. tokens the program cannot output with the pruned head on. Tokenizes with the official
b13024 llama-tokenize (vocabulary only) on the original file. Reads launches.jsonl, writes check_kept.md.
usage: python -I check_kept.py CONFIRM_RUN_ID"""
import io, json, os, struct, subprocess, sys, tempfile
sys.stdout.reconfigure(encoding='utf-8')
show = lambda t: t.replace('Ġ', '␣').replace('Ċ', '\\n').replace('|', '\\|').replace('`', "'")  # byte-level BPE marks: leading space, newline

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
TOK = os.path.join(ROOT, 'tools', 'llama.cpp-b13024', 'llama-tokenize.exe')
MODEL = os.path.join(ROOT, 'models', 'SmallThinker-4B-A0.6B-Instruct.Q4_0.gguf')
PRUNED = os.path.join(ROOT, 'session2', 'models_prune', 'st-prune2-65536.gguf')
PTYPES = ['code', 'refactor', 'luau', 'json_edit', 'summary', 'essay']
B_RUN = sys.argv[1]
T = {0: 'B', 1: 'b', 2: 'H', 3: 'h', 4: 'I', 5: 'i', 6: 'f', 7: '?', 10: 'Q', 11: 'q', 12: 'd'}

def read_key(path, key):
    rd = lambda f, fmt: struct.unpack('<' + fmt, f.read(struct.calcsize('<' + fmt)))[0]
    rstr = lambda f: f.read(rd(f, 'Q')).decode('utf-8', 'replace')
    def rval(f, t):
        if t in T:
            return rd(f, T[t])
        if t == 8:
            return rstr(f)
        if t == 9:
            et, n = rd(f, 'I'), rd(f, 'Q')
            if et == 8:
                return [rstr(f) for _ in range(n)]
            return list(struct.unpack('<%d%s' % (n, T[et]), f.read(struct.calcsize(T[et]) * n)))
        raise ValueError(t)
    with open(path, 'rb') as f:
        assert f.read(4) == b'GGUF'
        rd(f, 'I'); rd(f, 'Q'); nkv = rd(f, 'Q')
        for _ in range(nkv):
            k = rstr(f); t = rd(f, 'I'); v = rval(f, t)
            if k == key:
                return v
    raise KeyError(key)

def tokenize(text, tmp):
    p = os.path.join(tmp, 't.txt')
    io.open(p, 'w', encoding='utf-8', newline='').write(text)
    r = subprocess.run([TOK, '-m', MODEL, '-f', p, '--ids', '--no-bos', '--log-disable'], capture_output=True, text=True, encoding='utf-8', errors='replace')
    line = [l for l in r.stdout.splitlines() if l.strip().startswith('[')][-1]
    return json.loads(line)

kept = set(read_key(PRUNED, 'pruned_head.ids'))
VOCAB = read_key(MODEL, 'tokenizer.ggml.tokens')
prompts = json.load(io.open(os.path.join(HERE, 'prompts.json'), encoding='utf-8'))
rows = [json.loads(l) for l in io.open(os.path.join(HERE, 'launches.jsonl'), encoding='utf-8')]
reqs = [dict(q, cell=r['cell']) for r in rows if r['run_id'] == B_RUN for q in r.get('requests', [])]
md = ['# Tokens outside the pruned file\'s kept set (check_kept.py)\n',
      'Kept set: metadata `pruned_head.ids` of `st-prune2-65536.gguf`, %d ids; vocabulary %d tokens. Tokenizer: official b13024 `llama-tokenize`, original file, no BOS, raw text (no chat template).\n' % (len(kept), len(VOCAB)),
      'In token strings, ␣ marks a leading space (the tokenizer\'s byte-level space mark).\n',
      '| prompt type | prompt tokens | outside kept set | official none answer tokens (S1b) | outside kept set | examples outside (answer) |', '|---|---|---|---|---|---|']
with tempfile.TemporaryDirectory() as tmp:
    for p in PTYPES:
        pid = tokenize(prompts[p], tmp)
        ans = next(q['text'] for q in reqs if q['cell'] == 'none' and q['prompt_type'] == p)
        aid = tokenize(ans, tmp)
        po = [i for i in pid if i not in kept]
        ao = [i for i in aid if i not in kept]
        ex = sorted({VOCAB[i] for i in ao})[:8]
        md.append('| %s | %d | %d (%.1f%%) | %d | %d (%.1f%%) | %s |' % (p, len(pid), len(po), 100 * len(po) / len(pid), len(aid), len(ao), 100 * len(ao) / len(aid),
                  ', '.join('`%s`' % show(e) for e in ex) or '-'))
    md.append('\nSingle strings from the luau prompt (ids, and whether each is kept):\n')
    for s in ['"Coins"', 'Coins', 'leaderstats', 'FindFirstChild', 'lastTouch']:
        ids = tokenize(s, tmp)
        md.append('- %s: %s' % (s, ', '.join('%d `%s` (%s)' % (i, show(VOCAB[i]), 'kept' if i in kept else 'NOT kept') for i in ids)))
text = '\n'.join(md) + '\n'
io.open(os.path.join(HERE, 'check_kept.md'), 'w', encoding='utf-8', newline='\n').write(text)
print(text)
