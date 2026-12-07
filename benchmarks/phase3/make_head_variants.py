"""Phase 3, track B: make copies of the SmallThinker GGUF where ONLY the output head (output.weight) is stored with fewer bits.

SmallThinker's output head is 191 MB of the roughly 545 MB read for every token (35 percent). In the original file it is Q6_K.
We re-quantize only that tensor (llama-quantize --allow-requantize --output-tensor-type TYPE ... Q4_0). Every other tensor is already Q4_0
or F32, and llama-quantize copies a tensor unchanged when its type already matches the target type. This script PROVES that by hashing every
tensor's bytes in the original and in each variant and listing any difference besides output.weight.

Note: the new head is made from the already-quantized Q6_K values, not from the 16-bit original, so its error is a bit larger than a
head quantized directly from 16-bit would have. (We do not have the 16-bit weights.)

usage: make_head_variants.py            make q5_k, q4_k, q4_0 variants in models/variants/
"""
import hashlib, os, struct, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
SRC = os.path.join(ROOT, "models", "SmallThinker-4B-A0.6B-Instruct.Q4_0.gguf")
OUTDIR = os.path.join(ROOT, "models", "variants")
QUANT = os.path.join(ROOT, "tools", "llama.cpp-b13024", "llama-quantize.exe")
VARIANTS = ["q5_k", "q4_k", "q4_0"]


def rd(f, fmt):
    return struct.unpack("<" + fmt, f.read(struct.calcsize(fmt)))[0]


def rstr(f):
    return f.read(rd(f, "Q")).decode("utf-8", "replace")


def skip_val(f, t):
    sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    if t in sizes:
        f.seek(sizes[t], 1)
    elif t == 8:
        n = rd(f, "Q"); f.seek(n, 1)
    elif t == 9:
        et = rd(f, "I"); n = rd(f, "Q")
        for _ in range(n):
            skip_val(f, et)
    else:
        raise ValueError(t)


def tensor_table(path):
    """returns {name: (type, dims, offset, nbytes)} and the data start. nbytes = next offset - offset (last one: to end of file)."""
    with open(path, "rb") as f:
        assert f.read(4) == b"GGUF"
        rd(f, "I"); nt = rd(f, "Q"); nkv = rd(f, "Q")
        align = 32
        for _ in range(nkv):
            k = rstr(f); t = rd(f, "I")
            if k == "general.alignment":
                align = rd(f, "I")
            else:
                skip_val(f, t)
        infos = []
        for _ in range(nt):
            name = rstr(f); nd = rd(f, "I"); dims = [rd(f, "Q") for _ in range(nd)]
            ty = rd(f, "I"); off = rd(f, "Q")
            infos.append((name, ty, dims, off))
        pos = f.tell()
        data_start = (pos + align - 1) // align * align
    size = os.path.getsize(path)
    order = sorted(infos, key=lambda x: x[3])
    out = {}
    for i, (name, ty, dims, off) in enumerate(order):
        nxt = order[i + 1][3] if i + 1 < len(order) else size - data_start
        out[name] = (ty, dims, data_start + off, nxt - off)
    return out


def hash_tensors(path, table):
    h = {}
    with open(path, "rb") as f:
        for name, (ty, dims, off, n) in table.items():
            f.seek(off)
            m = hashlib.sha256()
            left = n
            while left > 0:
                b = f.read(min(left, 64 << 20))
                if not b:
                    break
                m.update(b); left -= len(b)
            h[name] = m.hexdigest()
    return h


def main():
    os.makedirs(OUTDIR, exist_ok=True)
    t0 = tensor_table(SRC)
    h0 = hash_tensors(SRC, t0)
    print("original: tensors", len(t0), "output.weight bytes", t0["output.weight"][3])
    for v in VARIANTS:
        out = os.path.join(OUTDIR, f"SmallThinker-4B-A0.6B-head-{v}.gguf")
        if not os.path.exists(out):
            cmd = [QUANT, "--allow-requantize", "--output-tensor-type", v, SRC, out, "Q4_0"]
            print("running:", " ".join(os.path.relpath(c, ROOT) if os.path.isabs(c) else c for c in cmd), flush=True)
            r = subprocess.run(cmd, capture_output=True, text=True)
            if r.returncode != 0:
                print(r.stdout[-1500:], r.stderr[-1500:]); raise SystemExit("llama-quantize failed")
        t1 = tensor_table(out)
        h1 = hash_tensors(out, t1)
        diff = [n for n in t0 if n not in t1 or h0[n] != h1.get(n)]
        extra = [n for n in t1 if n not in t0]
        print(f"variant {v}: file {os.path.getsize(out)/1e6:.1f} MB, output.weight {t1['output.weight'][3]/1e6:.1f} MB (type id {t1['output.weight'][0]}), "
              f"tensors differing from original: {diff}, extra tensors: {extra}")
        if diff != ["output.weight"]:
            print("WARNING: a tensor other than output.weight changed. Do not use this variant for a head-only comparison.")


main()
