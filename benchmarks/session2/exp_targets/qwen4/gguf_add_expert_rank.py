"""Add per-layer expert ranks (by use) to a copy of the FIRST part of a split GGUF, for the session2 patch v4 (LLAMA_EXPERT_KEEP).
The ranks come from a llama-imatrix GGUF: tensor "blk.N.ffn_down_exps.weight.counts" (F32, one count per expert) is the number of
tokens routed to each expert. For each layer N with counts, a new tensor "blk.N.exp_probs_b.bias" (F32 [n_expert]) holds the
expert's rank (0 = most used; ties broken by expert index). Every original tensor keeps its bytes and its offset inside the data
section; the header grows and "split.tensors.count" grows by the number of added tensors. The second part is not touched: put a
hard link to it next to the new first part.
usage: gguf_add_expert_rank.py SPLIT1.gguf IMATRIX.gguf OUT_SPLIT1.gguf [RANKS.json]   (stdlib only, run with -I)"""
import hashlib, json, os, struct, sys

T = {0: 'B', 1: 'b', 2: 'H', 3: 'h', 4: 'I', 5: 'i', 6: 'f', 7: '?', 10: 'Q', 11: 'q', 12: 'd'}


def rd(f, fmt): return struct.unpack('<' + fmt, f.read(struct.calcsize('<' + fmt)))[0]
def rstr(f): n = rd(f, 'Q'); return f.read(n).decode('utf-8', 'replace')


def skipval(f, t):
    if t in T: rd(f, T[t]); return
    if t == 8: rstr(f); return
    et = rd(f, 'I'); n = rd(f, 'Q')
    if et == 8:
        for _ in range(n): rstr(f)
    else: f.read(struct.calcsize(T[et]) * n)


def layout(path):
    """header layout: kv bytes, positions of chosen keys' values, tensor infos, data start"""
    pos = {}
    with open(path, 'rb') as f:
        assert f.read(4) == b'GGUF'; ver = rd(f, 'I'); nt = rd(f, 'Q'); nkv = rd(f, 'Q')
        kv_start = f.tell(); align = 32
        for _ in range(nkv):
            k = rstr(f); t = rd(f, 'I')
            pos[k] = (f.tell(), t)
            if k == 'general.alignment': align = rd(f, T[t]); continue
            skipval(f, t)
        kv_end = f.tell()
        ts = []
        for _ in range(nt):
            name = rstr(f); nd = rd(f, 'I'); dims = [rd(f, 'Q') for _ in range(nd)]; tt = rd(f, 'I'); off = rd(f, 'Q')
            ts.append((name, dims, tt, off))
        ti_end = f.tell()
    data_start = (ti_end + align - 1) // align * align
    return ver, nt, nkv, kv_start, kv_end, ti_end, align, ts, data_start, pos


def read_f32(path, name):
    ver, nt, nkv, kv_start, kv_end, ti_end, align, ts, data_start, pos = layout(path)
    for n, dims, tt, off in ts:
        if n == name:
            assert tt == 0, (name, tt)
            cnt = 1
            for d in dims: cnt *= d
            with open(path, 'rb') as f:
                f.seek(data_start + off); return list(struct.unpack('<%df' % cnt, f.read(4 * cnt)))
    return None


def main():
    src, imat, dst = sys.argv[1:4]
    ranks_out = sys.argv[4] if len(sys.argv) > 4 else None
    ver, nt, nkv, kv_start, kv_end, ti_end, align, ts, data_start, pos = layout(src)
    n_layers = max(int(n.split('.')[1]) for n, *_ in ts if n.startswith('blk.')) + 1
    added, ranks = [], {}
    for il in range(n_layers):
        c = read_f32(imat, f'blk.{il}.ffn_down_exps.weight.counts')
        if c is None: continue
        order = sorted(range(len(c)), key=lambda e: (-c[e], e))
        rank = [0.0] * len(c)
        for r, e in enumerate(order): rank[e] = float(r)
        added.append((f'blk.{il}.exp_probs_b.bias', rank)); ranks[il] = {'counts': c, 'order': order}
    assert added, 'no expert counts found in the imatrix file'
    n_exp = len(added[0][1])
    names = {n for n, *_ in ts}
    assert all(n not in names for n, _ in added)
    src_size = os.path.getsize(src); data_size = src_size - data_start
    with open(src, 'rb') as f:
        f.seek(kv_start); kv_raw = bytearray(f.read(kv_end - kv_start))
        f.seek(kv_end); ti_raw = f.read(ti_end - kv_end)
    # bump split.tensors.count (if present) by the number of added tensors
    if 'split.tensors.count' in pos:
        p, t = pos['split.tensors.count']; fmt = '<' + T[t]; sz = struct.calcsize(fmt)
        old = struct.unpack(fmt, kv_raw[p - kv_start:p - kv_start + sz])[0]
        kv_raw[p - kv_start:p - kv_start + sz] = struct.pack(fmt, old + len(added))
        print(f'split.tensors.count {old} -> {old + len(added)}')
    def wstr(s): b = s.encode('utf-8'); return struct.pack('<Q', len(b)) + b
    offs, cur = [], (data_size + align - 1) // align * align
    for _ in added:
        offs.append(cur); cur = (cur + 4 * n_exp + align - 1) // align * align
    hdr = b'GGUF' + struct.pack('<IQQ', ver, nt + len(added), nkv) + bytes(kv_raw) + ti_raw
    for (name, _), off in zip(added, offs):
        hdr += wstr(name) + struct.pack('<I', 1) + struct.pack('<Q', n_exp) + struct.pack('<IQ', 0, off)
    new_data_start = (len(hdr) + align - 1) // align * align
    hdr += b'\0' * (new_data_start - len(hdr))
    with open(src, 'rb') as f, open(dst, 'wb') as g:
        g.write(hdr); f.seek(data_start); left = data_size
        while left:
            b = f.read(min(left, 1 << 24)); g.write(b); left -= len(b)
        pos_now = data_size
        for (name, rank), off in zip(added, offs):
            g.write(b'\0' * (off - pos_now)); g.write(struct.pack('<%df' % n_exp, *rank)); pos_now = off + 4 * n_exp
    # checks: every original tensor at the same offset with the same first bytes; the ranks read back
    _, nt2, _, _, _, _, _, ts2, ds2, _ = layout(dst)
    assert nt2 == nt + len(added) and ds2 == new_data_start
    t2 = {n: (d, tt, o) for n, d, tt, o in ts2}
    with open(src, 'rb') as f, open(dst, 'rb') as g:
        for n, d, tt, o in ts:
            assert t2[n] == (d, tt, o), n
            f.seek(data_start + o); g.seek(ds2 + o); assert f.read(64) == g.read(64), n
    for name, rank in added:
        assert read_f32(dst, name) == rank, name
    if ranks_out: json.dump(ranks, open(ranks_out, 'w'))
    print(f'{os.path.basename(dst)}: added {len(added)} rank tensors ({n_exp} experts each); tensors {nt} -> {nt + len(added)}; checks passed')


main()
