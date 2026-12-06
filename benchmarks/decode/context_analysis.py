"""THEORETICAL vs MEASURED context cost (tg128, depth 0 -> 2048). Prints markdown.

Measured: extra seconds per generated token at depth 2048 = 1/tps(2048) - 1/tps(0)   (same thread count, from results/raw).
Theoretical: KV bytes read per token at depth D (f16 K and V, full-attention layers only) divided by an assumed
streaming bandwidth (default = measured 3-thread sustained read, 41.7 GB/s).
Ratio = measured / theoretical  (>1 means attention at depth is slower than pure KV streaming would be).

Architecture numbers come from the GGUF headers (benchmarks/decode/gguf_meta.py). Qwen3.5-family layers use a
hybrid pattern: 1 full-attention layer per `full_attention_interval` layers; the rest are linear-attention (no KV growth).
"""
import glob, json, os, statistics as st, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
import gguf_meta as g

BW = float(sys.argv[1]) if len(sys.argv) > 1 else 41.7e9
D = 2048
FILES = {
    "llama3.2-3b-q4km": "Llama-3.2-3B-Instruct-Q4_K_M.gguf", "qwen3-4b-inst-q4km": "Qwen3-4B-Instruct-Q4_K_M.gguf",
    "qwen3.5-4b-q4km": "Qwen3.5-4B-Q4_K_M.gguf", "qwen3.5-2b-q4km": "Qwen3.5-2B-Q4_K_M.gguf",
    "smallthinker-4b-a0.6b-q4_0": "SmallThinker-4B-A0.6B-Instruct.Q4_0.gguf", "bonsai2-4b-q2_0": "Ternary-Bonsai-2-4B-Q2_0.gguf",
    "bonsai2-2b-q2_0": "Ternary-Bonsai-2-2B-Q2_0.gguf", "bitnet-2b4t-tq2_0": "bitnet-b1.58-2B-4T-TQ2_0.gguf"}


def means(name):
    out = {}
    for l in open(os.path.join(ROOT, "results", "raw", f"speed_{name}_main.jsonl"), encoding="utf-8"):
        r = json.loads(l)
        if r["n_gen"] == 128:
            out[(r["n_threads"], r.get("n_depth", 0))] = st.mean(r["samples_ts"])
    return out


print(f"(assumed streaming bandwidth {BW/1e9:.1f} GB/s; KV in f16; depth {D})\n")
print("| model | thr | full-attn layers | KV heads x head_dim | KV bytes/position | KV MB @2048 | measured extra ms/token | theoretical KV-stream ms | ratio | us per position-layer | implied KV GB/s |")
print("|---|---|---|---|---|---|---|---|---|---|---|")
for name, fn in FILES.items():
    ver, kv, tens = g.read(os.path.join(ROOT, "models", fn))
    a = kv["general.architecture"]
    nl = kv[f"{a}.block_count"]; nkv = kv[f"{a}.attention.head_count_kv"]
    hd = kv.get(f"{a}.attention.key_length") or kv[f"{a}.embedding_length"] // kv[f"{a}.attention.head_count"]
    vd = kv.get(f"{a}.attention.value_length") or hd
    interval = kv.get(f"{a}.full_attention_interval")
    fl = nl // interval if interval else nl
    per_pos = fl * nkv * (hd + vd) * 2
    m = means(name)
    for t in sorted({k[0] for k in m}):
        if (t, 0) not in m or (t, D) not in m:
            continue
        extra = 1 / m[(t, D)] - 1 / m[(t, 0)]
        theo = per_pos * D / BW
        us_pl = extra / (D * fl) * 1e6
        implied = per_pos * D / extra / 1e9
        print(f"| {name} | {t} | {fl}/{nl} | {nkv}x{hd} | {per_pos:,} | {per_pos*D/1e6:.0f} | {extra*1e3:.1f} | {theo*1e3:.2f} | {extra/theo:.1f}x | {us_pl:.3f} | {implied:.1f} |")
