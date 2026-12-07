"""Print GGUF metadata keys (stdlib only, reads the header, not the tensors). usage: gguf_meta.py FILE.gguf [KEY]"""
import struct, sys
T = {0:'B',1:'b',2:'H',3:'h',4:'I',5:'i',6:'f',7:'?',10:'Q',11:'q',12:'d'}
def rd(f, fmt): return struct.unpack('<'+fmt, f.read(struct.calcsize('<'+fmt)))[0]
def rstr(f): n = rd(f,'Q'); return f.read(n).decode('utf-8','replace')
def rval(f, t):
    if t in T: return rd(f, T[t])
    if t == 8: return rstr(f)
    if t == 9:
        et = rd(f,'I'); n = rd(f,'Q')
        if et == 8: return [rstr(f) for _ in range(n)] if n < 64 else (f'<{n} strings>', [rstr(f) for _ in range(n)][:0])
        if et in T:
            sz = struct.calcsize(T[et]); data = f.read(sz*n)
            return list(struct.unpack('<%d%s' % (n, T[et]), data)) if n <= 64 else f'<array of {n}>'
        raise ValueError(et)
    raise ValueError(t)
def meta(path):
    out = {}; tensors = []
    with open(path,'rb') as f:
        assert f.read(4) == b'GGUF'; ver = rd(f,'I'); nt = rd(f,'Q'); nkv = rd(f,'Q')
        for _ in range(nkv):
            k = rstr(f); t = rd(f,'I'); out[k] = rval(f, t)
        for _ in range(nt):
            name = rstr(f); nd = rd(f,'I'); dims = [rd(f,'Q') for _ in range(nd)]; tt = rd(f,'I'); off = rd(f,'Q')
            tensors.append((name, dims, tt, off))
    return out, tensors
if __name__ == '__main__':
    m, ts = meta(sys.argv[1])
    if len(sys.argv) > 2:
        v = m.get(sys.argv[2]); print(v if isinstance(v,str) else repr(v))
    else:
        for k,v in m.items():
            s = repr(v); print(k, '=', s[:200])
        print('tensors', len(ts))
