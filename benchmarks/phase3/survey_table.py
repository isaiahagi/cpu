"""Phase 3: turns the launches of a survey run (model_survey.py -> speed_ab.py) into one summary table.

For each model (cell) and context length: the mean of the launch medians (tokens per second), the lowest and the highest launch, and the number of
launches. Also the thread count used, the file size and the share of launches that ran while the machine load was above 30 percent.
usage: survey_table.py NAME [RUN_ID]     (reads results/raw/phase3_NAME_launches.jsonl and benchmarks/phase3/spec_NAME.json; writes results/phase3_NAME_table.md)
"""
import glob, json, os, re, statistics as st, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
name = sys.argv[1]
spec = json.load(open(os.path.join(HERE, f"spec_{name}.json"), encoding="utf-8"))
rows = [json.loads(l) for l in open(os.path.join(ROOT, "results", "raw", f"phase3_{name}_launches.jsonl"), encoding="utf-8")]
run = sys.argv[2] if len(sys.argv) > 2 else rows[-1]["run_id"]
rows = [r for r in rows if r["run_id"] == run and not r["warmup"]]
# what each file is (from the model cards, not checked by us)
KIND = {"SmallThinker": "mixture of experts (4B weights, 0.6B read per token)", "LFM2.5-8B-A1B": "mixture of experts (8.5B weights, about 1.7B read per token)",
        "Ling-3.0-tiny": "mixture of experts (7.9B weights, about 1.1B read per token)", "LFM3-1.7B": "dense, 1.7B",
        "DeepSeek-R1-Distill-Qwen-1.5B": "dense, 1.5B (distilled reasoning model)", "gemma-4-E2B": "dense with lookup tables (5.1B stored, about 2.3B used)",
        "DeepSeek-R1-0528-Qwen3-8B": "dense, 8B (distilled reasoning model)", "Ternary-Bonsai-2.5-27B": "dense ternary, 27B",
        "Inkling-2-Mini": "mixture of experts (26.4B weights, 3.4B active, some layers run 3 times)",
        "Qwen4-35B-A3B": "mixture of experts (35B weights, about 3B active, plus a 20B lookup table), 2 file parts",
        "Ternary-Bonsai-2-2B": "dense ternary, 2B", "Ternary-Bonsai-2-4B": "dense ternary, 4B", "bitnet": "dense ternary, 2B (community file that prints nonsense, see paper 2)",
        "Qwen3.5-2B": "dense, 2B", "Qwen3.5-4B": "dense, 4B", "Llama-3.2-3B": "dense, 3B", "Qwen3-4B-Instruct": "dense, 4B"}
out = [f"### Phase 3 survey table: {name} (run {run}; tokens per second; official llama.cpp b13024, CPU only)\n",
       f"{spec['blocks']} blocks, {spec['reps']} repeats per launch, tg{spec['n_gen']}. Value = mean of the launch medians, with the lowest to the highest launch in brackets.\n",
       "| model | what it is (model card, not checked by us) | file (GiB) | threads | empty chat | 2048 tokens of chat | launches above 30% load |", "|---|---|---|---|---|---|---|"]
for c in spec["cells"]:
    cid = c["id"]
    mine = [r for r in rows if r["cell"] == cid]
    if not mine:
        out.append(f"| {cid} | | | {c['threads']} | not measured | not measured | |")
        continue
    path = os.path.join(ROOT, c["model"])
    parts = [path]
    m = re.search(r"-\d{5}-of-(\d{5})\.gguf$", path)
    if m:   # a model stored in several files (name-00001-of-00002.gguf): count all parts
        parts = sorted(glob.glob(re.sub(r"-\d{5}-of-" + m.group(1), "-*-of-" + m.group(1), path)))
    size = sum(os.path.getsize(p) for p in parts) / 2**30
    kind = next((v for k, v in KIND.items() if cid.startswith(k)), "")
    cols = []
    for d in (0, 2048):
        v = [r["median"] for r in mine if r["depth"] == d]
        cols.append(f"{st.mean(v):.1f} ({min(v):.1f} to {max(v):.1f}; {len(v)} launches)" if v else "not measured")
    busy = sum(1 for r in mine if (r.get("cpu_load_before") or 0) > 30)
    out.append(f"| {cid} | {kind} | {size:.2f} | {c['threads']} | {cols[0]} | {cols[1]} | {busy} of {len(mine)} |")
open(os.path.join(ROOT, "results", f"phase3_{name}_table.md"), "w", encoding="utf-8", newline="\n").write("\n".join(out) + "\n")
print("\n".join(out))
