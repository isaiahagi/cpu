"""Minimal GGUF metadata reader (stdlib only): prints architecture hyper-parameters and tensor-type byte totals.

Used to compute per-token KV-cache bytes and active-weight bytes analytically (a THEORETICAL estimate,
reported separately from measurements).

Usage: python gguf_meta.py model.gguf [--json]
"""
import json, struct, sys

T = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}


def rd(f, fmt):
    n = struct.calcsize(fmt)
    return struct.unpack("<" + fmt, f.read(n))[0]


def rstr(f):
    n = rd(f, "Q")
    return f.read(n).decode("utf-8", "replace")


def rval(f, t):
    if t in T:
        return rd(f, T[t])
    if t == 8:
        return rstr(f)
    if t == 9:
        et = rd(f, "I"); n = rd(f, "Q")
        out = [rval(f, et) for _ in range(n)] if n <= 64 else None
        if out is None:  # large arrays (vocab etc.): skip contents
            for _ in range(n):
                rval(f, et)
        return out if out is not None else f"<array {n}>"
    raise ValueError(f"bad type {t}")


# bytes per element-block for common ggml types: (block_size, bytes_per_block)
GGML = {0: (1, 4), 1: (1, 2), 2: (32, 18), 3: (32, 20), 6: (32, 22), 7: (32, 24), 8: (32, 34), 10: (256, 84), 11: (256, 110),
        12: (256, 144), 13: (256, 176), 14: (256, 210), 15: (256, 292), 30: (1, 2)}
NAMES = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K",
         14: "Q6_K", 15: "Q8_K", 30: "BF16"}


def read(path):
    with open(path, "rb") as f:
        assert f.read(4) == b"GGUF"
        ver = rd(f, "I"); nt = rd(f, "Q"); nkv = rd(f, "Q")
        kv = {}
        for _ in range(nkv):
            k = rstr(f); t = rd(f, "I"); kv[k] = rval(f, t)
        tens = []
        for _ in range(nt):
            name = rstr(f); nd = rd(f, "I"); dims = [rd(f, "Q") for _ in range(nd)]
            ty = rd(f, "I"); off = rd(f, "Q")
            tens.append((name, dims, ty))
    return ver, kv, tens


def main():
    p = sys.argv[1]
    ver, kv, tens = read(p)
    arch = kv.get("general.architecture")
    g = lambda s: kv.get(f"{arch}.{s}")
    info = {"file": p, "gguf_version": ver, "arch": arch, "name": kv.get("general.name"),
            "n_layer": g("block_count"), "n_embd": g("embedding_length"), "n_head": g("attention.head_count"),
            "n_head_kv": g("attention.head_count_kv"), "key_length": g("attention.key_length"), "value_length": g("attention.value_length"),
            "n_ff": g("feed_forward_length"), "expert_count": g("expert_count"), "expert_used_count": g("expert_used_count"),
            "expert_ff": g("expert_feed_forward_length"), "context_length": g("context_length"),
            "sliding_window": g("attention.sliding_window"), "n_vocab_tokens": None}
    by_type = {}
    total = 0
    for name, dims, ty in tens:
        n = 1
        for d in dims:
            n *= d
        bs, bb = GGML.get(ty, (1, 0))
        b = n // bs * bb
        total += b
        by_type[NAMES.get(ty, f"type{ty}")] = by_type.get(NAMES.get(ty, f"type{ty}"), 0) + b
    info["tensor_bytes_by_type"] = by_type
    info["tensor_bytes_total"] = total
    if "--json" in sys.argv:
        print(json.dumps(info, indent=1, default=str))
    else:
        for k, v in info.items():
            print(f"{k:22s} {v}")


if __name__ == "__main__":
    main()
