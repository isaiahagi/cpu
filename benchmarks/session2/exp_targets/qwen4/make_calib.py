"""Calibration text for counting Qwen4's expert use: slices of corpora that are NOT in any test set
(Alpaca+Dolly chat, Python stdlib, llama.cpp sources, GSM8K TRAIN, Leipzig English news). No GSM8K test, HumanEval or IFEval text.
usage: make_calib.py OUT.txt [KB_PER_SOURCE]"""
import os, sys
S2 = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC = [('exp_prune', 'chat.txt'), ('exp_prune', 'python.txt'), ('exp_prune', 'ccode.txt'), ('exp_prune', 'math.txt'), ('exp_list3', 'eng.txt')]
kb = int(sys.argv[2]) if len(sys.argv) > 2 else 20
parts = []
for d, f in SRC:
    t = open(os.path.join(S2, d, 'corpus', f), encoding='utf-8', errors='replace').read()
    mid = len(t) // 3                       # a slice from the middle, not the file head
    parts.append(t[mid:mid + kb * 1024])
open(sys.argv[1], 'w', encoding='utf-8').write('\n\n'.join(parts))
print('wrote', sum(len(p) for p in parts), 'chars from', len(SRC), 'sources')
