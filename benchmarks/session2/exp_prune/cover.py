"""Offline quality bound of a pruned output head (no model run): reads ref.bin written by session2/exp_head/headlab.exe
(per position: the reference model's top-64 token ids and logits, log-sum-exp over the full vocabulary, the next token, source, position).
For each kept-id list it reports, over ALL positions of each data set (the lists are built from other text, so every position is held out):
  top1_in   share of positions whose reference top token is kept   -> greedy output identical at that step
  top40_in  share whose reference top-40 tokens are all kept       -> default sampler output identical at that step (top-k 40 runs first)
  mass_out  mean reference probability on dropped tokens, counting only the top-64 (a lower bound of the true dropped mass)
  next_in   share of the actual next tokens that are kept (text set: the real text; gen set: the greedy token, equal to top1)
usage: cover.py DATA_DIR[,DATA_DIR...] KEEP.txt [KEEP.txt ...]"""
import math, os, struct, sys

TOPN = 64
REC = TOPN * 8 + 16


def load_keep(p):
    return {int(l.split('#')[0]) for l in open(p, encoding='utf-8') if l.split('#')[0].strip()}


def main():
    dirs = sys.argv[1].split(',')
    keeps = [(os.path.basename(p), load_keep(p)) for p in sys.argv[2:]]
    for d in dirs:
        raw = open(os.path.join(d, 'ref.bin'), 'rb').read()
        n = len(raw) // REC
        stats = {k: [0, 0, 0.0, 0, 0.0] for k, _ in keeps}
        worst = {k: 0.0 for k, _ in keeps}
        for r in range(n):
            o = r * REC
            ids = struct.unpack_from('<64i', raw, o); lg = struct.unpack_from('<64f', raw, o + 256)
            lse, nxt = struct.unpack_from('<fi', raw, o + 512)
            p = [math.exp(x - lse) for x in lg]
            for k, K in keeps:
                s = stats[k]
                s[0] += ids[0] in K
                s[1] += all(i in K for i in ids[:40])
                mo = sum(pi for i, pi in zip(ids, p) if i not in K)
                s[2] += mo; worst[k] = max(worst[k], mo)
                s[3] += nxt in K
        for k, K in keeps:
            s = stats[k]
            print(f'COVER set={os.path.basename(os.path.normpath(d))} keep={k} n_kept={len(K)} positions={n} top1_in={s[0] / n:.5f} top40_in={s[1] / n:.5f} '
                  f'mass_out_mean={s[2] / n:.2e} mass_out_max={worst[k]:.3f} next_in={s[3] / n:.5f}')


main()
