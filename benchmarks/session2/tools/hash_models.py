"""SHA256 of every model file session2 made, plus its source, and for the one-field patches (gguf_set_u32.py) a full byte
compare against the source: the list of differing byte offsets must be exactly the one uint32 field.
Writes session2/MODEL_HASHES.md (relative paths only). usage: python -I hash_models.py"""
import hashlib, os

S2 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(S2)
SRC_ORIG = 'models/SmallThinker-4B-A0.6B-Instruct.Q4_0.gguf'
SRC_Q40 = 'models/variants/SmallThinker-4B-A0.6B-head-q4_0.gguf'
FILES = [('session2/models_topk/st-k3.gguf', SRC_ORIG, 'set_u32 smallthinker.expert_used_count 4 -> 3'),
         ('session2/models_topk/st-k2.gguf', SRC_ORIG, 'set_u32 smallthinker.expert_used_count 4 -> 2'),
         ('session2/models_topk/st-q40head-k3.gguf', SRC_Q40, 'set_u32 smallthinker.expert_used_count 4 -> 3'),
         ('session2/models_topk/st-q40head-k2.gguf', SRC_Q40, 'set_u32 smallthinker.expert_used_count 4 -> 2'),
         ('session2/models_prune/st-prune2-65536.gguf', SRC_ORIG, 'gguf_add_pruned_head.py, keep2_65536.txt (header grows; original tensor bytes unchanged)'),
         ('session2/models_prune/st-prune32768.gguf', SRC_ORIG, 'gguf_add_pruned_head.py, keep_32768.txt (list v1)')]
CH = 64 * 1024 * 1024


def sha(p):
    h = hashlib.sha256()
    with open(os.path.join(ROOT, p), 'rb') as f:
        while True:
            b = f.read(CH)
            if not b: break
            h.update(b)
    return h.hexdigest()


def diff_offsets(a, b, limit=16):
    out = []
    with open(os.path.join(ROOT, a), 'rb') as fa, open(os.path.join(ROOT, b), 'rb') as fb:
        off = 0
        while True:
            x, y = fa.read(CH), fb.read(CH)
            if not x and not y: break
            if x != y:
                n = min(len(x), len(y))
                out += [off + i for i in range(n) if x[i] != y[i]][:limit]
                if len(x) != len(y): out.append(('length', len(x), len(y)))
            off += len(x)
            if len(out) >= limit: break
    return out


lines = ['# SHA256 of the model files made by session2 (and their sources)', '',
         'Computed by `session2/tools/hash_models.py`. Paths relative to the project folder. These files are not for publishing.', '',
         '| file | bytes | SHA256 | made from | how | bytes that differ from the source |', '|---|---|---|---|---|---|']
cache = {}
for p, src, how in FILES:
    for q in (p, src):
        if q not in cache: cache[q] = sha(q); print(q, cache[q], flush=True)
    d = diff_offsets(p, src) if how.startswith('set_u32') else 'n/a (different layout; checks printed by the tool at creation)'
    lines.append(f'| `{p}` | {os.path.getsize(os.path.join(ROOT, p))} | `{cache[p]}` | `{src}` | {how} | {d} |')
lines += ['', '| source | bytes | SHA256 |', '|---|---|---|']
for s in (SRC_ORIG, SRC_Q40): lines.append(f'| `{s}` | {os.path.getsize(os.path.join(ROOT, s))} | `{cache[s]}` |')
open(os.path.join(S2, 'MODEL_HASHES.md'), 'w', encoding='utf-8').write('\n'.join(lines) + '\n')
print('written MODEL_HASHES.md')
