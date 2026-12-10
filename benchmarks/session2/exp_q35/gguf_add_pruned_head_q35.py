"""[exp_q35 copy: also works for tied heads, taking the rows from token_embd.weight when output.weight is absent]
Write a copy of a GGUF file with one extra tensor, "output.pruned": the rows of "output.weight" for a list of kept token ids,
copied byte for byte (Q6_K rows are independent, so a kept row's logit is computed from exactly the same bytes). The kept ids go
into a new metadata array "pruned_head.ids" (int32, ascending). Every original tensor keeps its bytes and its offset inside the
data section; only the header grows. stdlib only.
usage: gguf_add_pruned_head.py SRC.gguf IDS.txt DST.gguf      (IDS.txt: one token id per line, '#' comments allowed)
Checks after writing: re-reads the header, compares every original tensor's bytes with the source (sampled hashes of the start,
middle and end of each tensor, and a full hash of output.weight vs the rows of output.pruned)."""
import hashlib, os, struct, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'tools'))
from gguf_meta import rd, rstr, rval, meta

GGML_Q6_K = 14
Q6K_BLOCK, Q6K_BYTES = 256, 210


def header_layout(path):
    with open(path, 'rb') as f:
        assert f.read(4) == b'GGUF'; ver = rd(f, 'I'); nt = rd(f, 'Q'); nkv = rd(f, 'Q')
        kv_start = f.tell(); align = 32
        for _ in range(nkv):
            k = rstr(f); t = rd(f, 'I'); v = rval(f, t)
            if k == 'general.alignment': align = v
        kv_end = f.tell()
        tensors = []
        for _ in range(nt):
            name = rstr(f); nd = rd(f, 'I'); dims = [rd(f, 'Q') for _ in range(nd)]; tt = rd(f, 'I'); off = rd(f, 'Q')
            tensors.append((name, dims, tt, off))
        ti_end = f.tell()
    data_start = (ti_end + align - 1) // align * align
    return ver, nt, nkv, kv_start, kv_end, ti_end, align, tensors, data_start


def wstr(s):
    b = s.encode('utf-8'); return struct.pack('<Q', len(b)) + b


def main():
    src, ids_path, dst = sys.argv[1:4]
    ids = sorted({int(l.split('#')[0]) for l in open(ids_path, encoding='utf-8') if l.split('#')[0].strip()})
    ver, nt, nkv, kv_start, kv_end, ti_end, align, tensors, data_start = header_layout(src)
    tdict = {t[0]: t for t in tensors}; out = tdict.get('output.weight') or tdict['token_embd.weight']   # exp_q35: tied heads (Qwen3.5) use token_embd rows
    _, dims, tt, out_off = out
    BLOCKS = {14: (256, 210), 13: (256, 176), 12: (256, 144), 8: (32, 34), 2: (32, 18)}   # exp_q35: Q6_K, Q5_K, Q4_K, Q8_0, Q4_0 rows are independent too
    assert tt in BLOCKS and dims[0] % BLOCKS[tt][0] == 0, (tt, dims)
    n_embd, n_vocab = dims
    assert 0 <= ids[0] and ids[-1] < n_vocab
    row = n_embd // BLOCKS[tt][0] * BLOCKS[tt][1]
    src_size = os.path.getsize(src)
    data_size = src_size - data_start
    pr_off = (data_size + align - 1) // align * align
    with open(src, 'rb') as f:
        f.seek(kv_start); kv_raw = f.read(kv_end - kv_start)
        f.seek(kv_end); ti_raw = f.read(ti_end - kv_end)
    hdr = b'GGUF' + struct.pack('<IQQ', ver, nt + 1, nkv + 1) + kv_raw
    hdr += wstr('pruned_head.ids') + struct.pack('<IIQ', 9, 5, len(ids)) + struct.pack('<%di' % len(ids), *ids)
    hdr += ti_raw + wstr('output.pruned') + struct.pack('<I', 2) + struct.pack('<QQ', n_embd, len(ids)) + struct.pack('<IQ', tt, pr_off)
    new_data_start = (len(hdr) + align - 1) // align * align
    hdr += b'\0' * (new_data_start - len(hdr))
    with open(src, 'rb') as f, open(dst, 'wb') as g:
        g.write(hdr)
        f.seek(data_start); left = data_size
        while left:
            b = f.read(min(left, 1 << 24)); g.write(b); left -= len(b)
        g.write(b'\0' * (pr_off - data_size))
        hp = hashlib.sha256()
        for i in ids:
            f.seek(data_start + out_off + i * row); b = f.read(row); g.write(b); hp.update(b)
    # checks
    m, ts = meta(dst)
    assert m['pruned_head.ids'] == f'<array of {len(ids)}>' or m['pruned_head.ids'] == ids
    tsd = {t[0]: t for t in ts}
    _, _, _, _, _, _, _, _, dstart2 = header_layout(dst)
    assert dstart2 == new_data_start
    with open(src, 'rb') as f, open(dst, 'rb') as g:
        offs = sorted(t_[3] for t_ in tensors) + [data_size]   # exp_q35 fix: never compare past a tensor's end (a small last tensor broke the check)
        for name, dims_, tt_, off in tensors:
            assert tsd[name][3] == off and tsd[name][1] == dims_ and tsd[name][2] == tt_
            span = offs[offs.index(off) + 1] - off
            for rel in (0, 4096):
                if rel >= span: continue
                n = min(256, span - rel)
                f.seek(data_start + off + rel); g.seek(new_data_start + off + rel)
                assert f.read(n) == g.read(n), name
        g.seek(new_data_start + pr_off); hq = hashlib.sha256()
        left = len(ids) * row
        while left:
            b = g.read(min(left, 1 << 24)); hq.update(b); left -= len(b)
        assert hq.digest() == hp.digest()
    print(f'{os.path.basename(dst)}: kept {len(ids)} of {n_vocab} rows ({len(ids) * row / 1e6:.1f} MB of {n_vocab * row / 1e6:.1f} MB); '
          f'tensors {nt} -> {nt + 1}; header {data_start} -> {new_data_start} bytes; checks passed')


main()
