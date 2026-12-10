import hashlib, sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'exp_prune'))
import build_keep as bk
for p in sys.argv[1:]:
    toks, types = bk.gguf_vocab(p)
    print(hashlib.sha256(('\x00'.join(toks) + repr(types)).encode()).hexdigest()[:16], len(toks), os.path.basename(p))
