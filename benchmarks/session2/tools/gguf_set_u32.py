"""Copy a GGUF file and change ONE uint32 metadata value in place (same length, so every other byte stays identical).
usage: gguf_set_u32.py SRC.gguf DST.gguf KEY VALUE
After writing, it re-reads DST and checks: the key has the new value, and SRC and DST differ in exactly the 4 bytes of that value."""
import os, shutil, struct, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gguf_meta import rd, rstr, rval, meta


def value_offset(path, key):
    with open(path, 'rb') as f:
        assert f.read(4) == b'GGUF'; rd(f, 'I'); rd(f, 'Q'); nkv = rd(f, 'Q')
        for _ in range(nkv):
            k = rstr(f); t = rd(f, 'I')
            if k == key:
                if t != 4: raise SystemExit(f'{key} has type {t}, not uint32')
                return f.tell()
            rval(f, t)
    raise SystemExit(f'{key} not found')


src, dst, key, val = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
off = value_offset(src, key)
shutil.copyfile(src, dst)
with open(dst, 'r+b') as f:
    f.seek(off); old = struct.unpack('<I', f.read(4))[0]; f.seek(off); f.write(struct.pack('<I', val))
assert meta(dst)[0][key] == val
# byte comparison (chunked): exactly the 4 value bytes may differ
diff = 0; pos = 0
with open(src, 'rb') as a, open(dst, 'rb') as b:
    while True:
        x = a.read(1 << 24); y = b.read(1 << 24)
        if not x and not y: break
        if x != y:
            for i in range(min(len(x), len(y))):
                if x[i] != y[i]:
                    if not (off <= pos + i < off + 4): raise SystemExit(f'unexpected difference at byte {pos + i}')
                    diff += 1
        pos += len(x)
assert os.path.getsize(src) == os.path.getsize(dst)
print(f'{os.path.basename(dst)}: {key} {old} -> {val} at byte {off}; bytes differing from source: {diff} (all inside the value)')
