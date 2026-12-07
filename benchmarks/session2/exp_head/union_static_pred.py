"""Union of the static 65k pruned-head list and the authors' predictor (z > 0): does the predictor catch the static list's misses,
and how many extra rows does it add per token? Same file handling as powerinfer_pred.py (raw storages, no unpickling).
usage: union_static_pred.py PT_FILE KEEP.txt DATA_DIR[,DATA_DIR...]"""
import os, sys, zipfile
import numpy as np
TOPN, REC, D, V = 64, 528, 1536, 151936
z = zipfile.ZipFile(sys.argv[1]); pre = [n for n in z.namelist() if n.endswith('/data.pkl')][0][:-len('data.pkl')]
fc1 = np.frombuffer(z.read(pre + 'data/0'), dtype='<f4').reshape(128, D); fc2 = np.frombuffer(z.read(pre + 'data/1'), dtype='<f4').reshape(V, 128)
keep = np.zeros(V, bool)
for l in open(sys.argv[2]):
    if l.strip() and not l.startswith('#'): keep[int(l)] = True
for d in sys.argv[3].split(','):
    raw = np.fromfile(os.path.join(d, 'ref.bin'), dtype=np.uint8); n = raw.size // REC; rec = raw[:n * REC].reshape(n, REC)
    ids = rec[:, :256].copy().view('<i4').reshape(n, TOPN)
    H = np.fromfile(os.path.join(d, 'hidden.f32'), dtype='<f4')[:n * D].reshape(n, D)
    s_in = keep[ids[:, 0]]; u_in = s_in.copy(); extra = np.zeros(n)
    for a in range(0, n, 512):
        b = min(n, a + 512); Z = (H[a:b] @ fc1.T) @ fc2.T; pos = Z > 0
        extra[a:b] = (pos & ~keep[None, :]).sum(1)
        u_in[a:b] |= pos[np.arange(b - a), ids[a:b, 0]]
    print(f'UNION set={os.path.basename(os.path.normpath(d))} n={n} static_top1_in={s_in.mean():.5f} union_top1_in={u_in.mean():.5f} '
          f'extra_rows_mean={extra.mean():.0f} median={np.median(extra):.0f} p95={np.percentile(extra, 95):.0f} extra_MB_mean={extra.mean() * 1260 / 1e6:.1f} (+11.0 MB predictor)')
