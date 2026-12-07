"""Offline test of the SmallThinker authors' trained head predictor (model_lm_head.pt from huggingface.co/PowerInfer/
SmallThinker-4BA0.6B-Instruct, downloaded 2026-12-07 with the owner's approval) on our own dumps.
The file is a PyTorch zip. It is NOT unpickled: the pickle was only disassembled (pickletools) to read the layout:
fc1.weight = storage 0, shape (128, 1536), fp32; fc2.weight = storage 1, shape (151936, 128), fp32; little endian; no biases.
Predictor (READ IN SOURCE, research/smallthinker_runtime.md): z = fc2 . (fc1 . h), h = final-norm hidden state; a vocab row is
computed exactly only if z > 0, every other logit is set to 0 (their kernel quantises h to Q8_0 and both factors to Q4_0; here
fp32 is used, so this is the predictor's best case).
Reports per data set (all positions; the predictor was trained by its authors on other data):
  active rows per token (mean, median, p95) and bytes (active rows x 1260 B for our Q6_K head, + 11 MB predictor at Q4_0)
  top1_in / top40_in / mass_in for the z > 0 rule
  and the predictor used as a ranking proxy: share of positions whose top-1 / all top-40 are among the m highest z
usage: powerinfer_pred.py PT_FILE DATA_DIR[,DATA_DIR...]"""
import os, sys, zipfile
import numpy as np

TOPN, REC, D, V = 64, 528, 1536, 151936
MS = [1024, 2048, 4096, 8192, 16384, 32768]


def main():
    z = zipfile.ZipFile(sys.argv[1])
    pre = [n for n in z.namelist() if n.endswith('/data.pkl')][0][:-len('data.pkl')]
    assert z.read(pre + 'byteorder') == b'little'
    fc1 = np.frombuffer(z.read(pre + 'data/0'), dtype='<f4').reshape(128, D)
    fc2 = np.frombuffer(z.read(pre + 'data/1'), dtype='<f4').reshape(V, 128)
    print(f'fc1 {fc1.shape} |fc1| {np.linalg.norm(fc1):.3f}  fc2 {fc2.shape} |fc2| {np.linalg.norm(fc2):.3f}')
    pred_mb = (128 * D + V * 128) / 32 * 18 / 1e6
    for d in sys.argv[2].split(','):
        raw = np.fromfile(os.path.join(d, 'ref.bin'), dtype=np.uint8)
        n = raw.size // REC
        rec = raw[:n * REC].reshape(n, REC)
        ids = rec[:, :256].copy().view('<i4').reshape(n, TOPN)
        lg = rec[:, 256:512].copy().view('<f4').reshape(n, TOPN)
        lse = rec[:, 512:516].copy().view('<f4').reshape(n)
        H = np.fromfile(os.path.join(d, 'hidden.f32'), dtype='<f4')[:n * D].reshape(n, D)
        p = np.exp(lg - lse[:, None])
        act = np.zeros(n); t1 = np.zeros(n, bool); t40 = np.zeros(n, bool); mass = np.zeros(n)
        r1 = np.zeros(n, np.int64); r40 = np.zeros(n, np.int64)
        for a in range(0, n, 256):
            b = min(n, a + 256)
            Z = (H[a:b] @ fc1.T) @ fc2.T                      # (chunk, V)
            pos = Z > 0
            act[a:b] = pos.sum(1)
            rows = np.arange(b - a)[:, None]
            zt = Z[rows, ids[a:b]]                            # z of the reference top-64
            on = zt > 0
            t1[a:b] = on[:, 0]; t40[a:b] = on[:, :40].all(1); mass[a:b] = (p[a:b] * on).sum(1)
            # rank of each reference id under z: rows with a strictly larger z
            Zs = np.sort(Z, axis=1)                           # ascending
            for k in range(b - a):
                rk = V - np.searchsorted(Zs[k], zt[k], side='right')
                r1[a + k] = rk[0]; r40[a + k] = rk[:40].max()
        name = os.path.basename(os.path.normpath(d))
        print(f'PRED set={name} n={n} active_rows mean={act.mean():.0f} median={np.median(act):.0f} p95={np.percentile(act, 95):.0f} '
              f'head_MB_mean={act.mean() * 1260 / 1e6 + pred_mb:.1f} (predictor {pred_mb:.1f} MB at Q4_0)')
        print(f'PRED set={name} rule z>0: top1_in={t1.mean():.5f} top40_in={t40.mean():.5f} mass_in={mass.mean():.5f}')
        for m in MS:
            print(f'PRED set={name} rank-proxy m={m} head_MB={pred_mb + m * 1260 / 1e6:.1f} top1_in={(r1 < m).mean():.5f} top40_in={(r40 < m).mean():.5f}')


main()
