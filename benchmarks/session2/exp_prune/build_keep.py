"""Choose which output-head rows (token ids) a pruned head keeps, from token counts on text that is NOT part of the test data.

Domains (each counted separately, then combined so that every domain's common tokens get in):
  chat   - instruction/response English (Alpaca and Dolly, downloaded into corpus/)
  math   - GSM8K TRAIN split (the KL text uses the TEST split; disjoint)
  python - the Python standard library sources of the local Python install
  ccode  - llama.cpp b13024 sources (.c .cpp .h .md .py), without docs/speculative.md and docs/build.md (those two are in the KL text)
Score of a token = max over domains of (count in domain / tokens in domain). Kept set for size N = all control/special tokens
+ the 256 single-byte tokens (so any text can still be spelled) + the best-scoring tokens until N ids are reached.
Tokenisation: llama-tokenize b13024 with the SmallThinker vocabulary (vocab only).
usage: build_keep.py prepare     (writes corpus/*.txt from the sources)
       build_keep.py count       (tokenises and writes counts.json)
       build_keep.py keep N...   (writes keep_<N>.txt)"""
import glob, json, os, re, struct, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
MODEL = os.path.join(ROOT, 'models', 'SmallThinker-4B-A0.6B-Instruct.Q4_0.gguf')
TOK = os.path.join(ROOT, 'tools', 'llama.cpp-b13024', 'llama-tokenize.exe')
CORP = os.path.join(HERE, 'corpus')
DL = os.path.join(HERE, 'downloads')
LIMIT = 24 * 1024 * 1024   # bytes of text per domain (keeps tokenising fast)


def gguf_vocab(path):
    """token strings and token types (full arrays)."""
    def rd(f, fmt): return struct.unpack('<' + fmt, f.read(struct.calcsize('<' + fmt)))[0]
    def rstr(f): n = rd(f, 'Q'); return f.read(n).decode('utf-8', 'replace')
    T = {0: 'B', 1: 'b', 2: 'H', 3: 'h', 4: 'I', 5: 'i', 6: 'f', 7: '?', 10: 'Q', 11: 'q', 12: 'd'}
    out = {}
    with open(path, 'rb') as f:
        assert f.read(4) == b'GGUF'; rd(f, 'I'); rd(f, 'Q'); nkv = rd(f, 'Q')
        for _ in range(nkv):
            k = rstr(f); t = rd(f, 'I')
            if t == 9:
                et = rd(f, 'I'); n = rd(f, 'Q')
                if et == 8: v = [rstr(f) for _ in range(n)]
                else: sz = struct.calcsize(T[et]); v = list(struct.unpack('<%d%s' % (n, T[et]), f.read(sz * n)))
            elif t == 8: v = rstr(f)
            else: v = rd(f, T[t])
            if k in ('tokenizer.ggml.tokens', 'tokenizer.ggml.token_type'): out[k] = v
    return out['tokenizer.ggml.tokens'], out['tokenizer.ggml.token_type']


def bytes_to_unicode():
    bs = list(range(ord('!'), ord('~') + 1)) + list(range(ord('¡'), ord('¬') + 1)) + list(range(ord('®'), ord('ÿ') + 1))
    cs = bs[:]; n = 0
    for b in range(256):
        if b not in bs: bs.append(b); cs.append(256 + n); n += 1
    return {chr(c) for c in cs}


def read_capped(files, limit):
    parts, total = [], 0
    for p in files:
        try: t = open(p, encoding='utf-8', errors='replace').read()
        except OSError: continue
        parts.append(t); total += len(t.encode('utf-8'))
        if total >= limit: break
    return '\n\n'.join(parts)


def prepare():
    os.makedirs(CORP, exist_ok=True)
    chat = []
    for d in json.load(open(os.path.join(DL, 'alpaca_data.json'), encoding='utf-8')):
        chat.append((d['instruction'] + '\n' + d.get('input', '')).strip() + '\n\n' + d['output'].strip())
    for l in open(os.path.join(DL, 'databricks-dolly-15k.jsonl'), encoding='utf-8'):
        d = json.loads(l); chat.append((d['instruction'] + '\n' + d.get('context', '')).strip() + '\n\n' + d['response'].strip())
    math = []
    for l in open(os.path.join(DL, 'gsm8k_train.jsonl'), encoding='utf-8'):
        d = json.loads(l); math.append(d['question'].strip() + '\n' + d['answer'].strip())
    pyfiles = sorted(glob.glob(os.path.join(sys.base_prefix, 'Lib', '*.py')) + glob.glob(os.path.join(sys.base_prefix, 'Lib', '*', '*.py')))
    src = os.path.join(ROOT, 'tools', 'src', 'llama.cpp-b13024')
    excl = {os.path.normcase(os.path.join(src, 'docs', n)) for n in ('speculative.md', 'build.md')}
    cfiles = sorted(p for ext in ('c', 'cpp', 'h', 'md', 'py') for p in glob.glob(os.path.join(src, '**', '*.' + ext), recursive=True)
                    if os.path.normcase(p) not in excl)
    docs = {'chat': '\n\n'.join(chat), 'math': '\n\n'.join(math), 'python': read_capped(pyfiles, LIMIT), 'ccode': read_capped(cfiles, LIMIT)}
    for k, v in docs.items():
        v = v.encode('utf-8')[:LIMIT].decode('utf-8', 'ignore')
        open(os.path.join(CORP, k + '.txt'), 'w', encoding='utf-8').write(v)
        print(k, len(v.encode('utf-8')) // 1024, 'KB')


def count():
    res = {}
    for k in ('chat', 'math', 'python', 'ccode'):
        r = subprocess.run([TOK, '-m', MODEL, '-f', os.path.join(CORP, k + '.txt'), '--ids', '--log-disable'], capture_output=True, text=True, encoding='utf-8', errors='replace')
        m = re.search(r'\[([\d,\s]*)\]', r.stdout)
        if not m: raise SystemExit(f'tokenize failed for {k}: {r.stderr[-500:]}')
        ids = [int(x) for x in m.group(1).split(',') if x.strip()]
        c = {}
        for i in ids: c[i] = c.get(i, 0) + 1
        res[k] = {'n': len(ids), 'counts': c}
        print(k, len(ids), 'tokens,', len(c), 'distinct')
    json.dump(res, open(os.path.join(HERE, 'counts.json'), 'w'))


def token_bytes():
    """raw bytes of every token (byte-level BPE decode), None if a token is not byte-level text."""
    toks, types = gguf_vocab(MODEL)
    bs = list(range(ord('!'), ord('~') + 1)) + list(range(ord('¡'), ord('¬') + 1)) + list(range(ord('®'), ord('ÿ') + 1))
    cs = bs[:]; n = 0
    for b in range(256):
        if b not in bs: bs.append(b); cs.append(256 + n); n += 1
    dec = {chr(c): b for b, c in zip(bs, cs)}
    out = []
    for s in toks:
        try: out.append(bytes(dec[ch] for ch in s))
        except KeyError: out.append(None)
    return toks, types, out


def keep(sizes, prefix='keep', force_punct=False, ascii_all=False):
    """force_punct (revision v2, 00:59, AFTER seeing that list v1 missed whitespace/punctuation runs such as '  \\n\\n' and
    ']\\n\\n' in the gen set): also force every ASCII token that has no letter or digit (5,856 tokens).
    ascii_all: keep every pure-ASCII token (no frequency ranking; sizes ignored)."""
    toks, types, tb = token_bytes()
    byteset = bytes_to_unicode()
    forced = {i for i, t in enumerate(types) if t != 1}                       # 1 = normal; control, user-defined, unknown, unused, byte
    forced |= {i for i, s in enumerate(toks) if len(s) == 1 and s in byteset}  # single-byte tokens
    if force_punct or ascii_all:
        forced |= {i for i, b in enumerate(tb) if types[i] == 1 and b is not None and all(x < 128 for x in b) and not any(chr(x).isalnum() for x in b)}
    if ascii_all:
        kept = forced | {i for i, b in enumerate(tb) if types[i] == 1 and b is not None and all(x < 128 for x in b)}
        with open(os.path.join(HERE, f'{prefix}_ascii.txt'), 'w', encoding='utf-8') as f:
            f.write(f'# {len(kept)} ids: special + single byte + every pure-ASCII token\n')
            for i in sorted(kept): f.write(f'{i}\n')
        print('keep ascii ->', len(kept)); return
    res = json.load(open(os.path.join(HERE, 'counts.json')))
    score = {}
    for k, d in res.items():
        for i, c in d['counts'].items():
            score[int(i)] = max(score.get(int(i), 0.0), c / d['n'])
    ranked = sorted(score, key=lambda i: -score[i])
    print('vocab', len(toks), 'forced', len(forced), 'seen in corpus', len(score))
    for N in sizes:
        kept = set(forced)
        for i in ranked:
            if len(kept) >= N: break
            kept.add(i)
        with open(os.path.join(HERE, f'{prefix}_{N}.txt'), 'w', encoding='utf-8') as f:
            f.write(f'# {len(kept)} ids: {len(forced)} forced (special + single byte) + best by max-domain frequency\n')
            for i in sorted(kept): f.write(f'{i}\n')
        print('keep', N, '->', len(kept))


if __name__ == '__main__':
    a = sys.argv[1:]
    if a[0] == 'prepare': prepare()
    elif a[0] == 'count': count()
    elif a[0] == 'keep': keep([int(x) for x in a[1:]])
    elif a[0] == 'keep2': keep([int(x) for x in a[1:]], prefix='keep2', force_punct=True)
    elif a[0] == 'ascii': keep([], prefix='keep2', ascii_all=True)
