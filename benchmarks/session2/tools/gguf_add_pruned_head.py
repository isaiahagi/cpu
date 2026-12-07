"""Write a copy of a GGUF file with one extra tensor, "output.pruned": the rows of "output.weight" for a list of kept token ids,
copied byte for byte (Q6_K rows are independent, so a kept row's logit is computed from exactly the same bytes). The kept ids go
into a new metadata array "pruned_head.ids" (int32, ascending). Every original tensor keeps its bytes and its offset inside the
data section; only the header grows. stdlib only.
usage: gguf_add_pruned_head.py SRC.gguf IDS.txt DST.gguf      (IDS.txt: one token id per line, '#' comments allowed)
Checks after writing: re-reads the header, compares 256 bytes at offsets 0 and 4096 of each original tensor with the source,
and compares a SHA256 of the kept rows read from the source with a SHA256 of output.pruned as written.
[Docstring corrected for the publication package to match the code; the code is unchanged.]"""
import hashlib, os, struct, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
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
    out = {t[0]: t for t in tensors}['output.weight']
    _, dims, tt, out_off = out
    assert tt == GGML_Q6_K and dims[0] % Q6K_BLOCK == 0, (tt, dims)
    n_embd, n_vocab = dims
    assert 0 <= ids[0] and ids[-1] < n_vocab
    row = n_embd // Q6K_BLOCK * Q6K_BYTES
    src_size = os.path.getsize(src)
    data_size = src_size - data_start
    pr_off = (data_size + align - 1) // align * align
    with open(src, 'rb') as f:
        f.seek(kv_start); kv_raw = f.read(kv_end - kv_start)
        f.seek(kv_end); ti_raw = f.read(ti_end - kv_end)
    hdr = b'GGUF' + struct.pack('<IQQ', ver, nt + 1, nkv + 1) + kv_raw
    hdr += wstr('pruned_head.ids') + struct.pack('<IIQ', 9, 5, len(ids)) + struct.pack('<%di' % len(ids), *ids)
    hdr += ti_raw + wstr('output.pruned') + struct.pack('<I', 2) + struct.pack('<QQ', n_embd, len(ids)) + struct.pack('<IQ', GGML_Q6_K, pr_off)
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
        for name, dims_, tt_, off in tensors:
            assert tsd[name][3] == off and tsd[name][1] == dims_ and tsd[name][2] == tt_
            for rel in (0, 4096):
                f.seek(data_start + off + rel); g.seek(new_data_start + off + rel)
                assert f.read(256) == g.read(256), name
        g.seek(new_data_start + pr_off); hq = hashlib.sha256()
        left = len(ids) * row
        while left:
            b = g.read(min(left, 1 << 24)); hq.update(b); left -= len(b)
        assert hq.digest() == hp.digest()
    print(f'{os.path.basename(dst)}: kept {len(ids)} of {n_vocab} rows ({len(ids) * row / 1e6:.1f} MB of {n_vocab * row / 1e6:.1f} MB); '
          f'tensors {nt} -> {nt + 1}; header {data_start} -> {new_data_start} bytes; checks passed')


main()
