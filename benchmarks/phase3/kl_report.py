"""Phase 3: one rule for every answer-shift (KL divergence) result, applied by a script so the verdicts cannot drift.

Reads results/raw/phase3_kld.jsonl (labels that start with "gq-": same text, same 24 x 512 pieces, same program, one token per batch, same reference)
and writes results/phase3_kl_controls.md.

The noise level is measured by the thread-count controls (stock attention code with 4 and with 3 threads against the 8-thread reference).
THE RULE (chosen after seeing the controls, and written here so that it is applied the same way to every row):
  a change is "inside the noise level" if BOTH
    (1) its mean KL divergence is not above  (the larger control mean) + 2 x (that control's standard error),
    (2) its median KL divergence is not above 1.5 x (the larger control median).
  Otherwise it is "above the noise level" and we say which of the two failed.
The mean catches a few tokens that move a lot, the median catches many tokens that all move a little.
"""
import json, os

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
rows = {}
for l in open(os.path.join(ROOT, "results", "raw", "phase3_kld.jsonl"), encoding="utf-8"):
    r = json.loads(l)
    if r["label"].startswith("gq-"):
        rows[r["label"]] = r
CONTROLS = ["gq-stock-t4", "gq-stock-t3"]
ctl = [rows[c] for c in CONTROLS if c in rows]
big = max(ctl, key=lambda r: r["mean_kld"][0])
mean_limit = big["mean_kld"][0] + 2 * big["mean_kld"][1]
median_limit = 1.5 * max(r["median_kld"] for r in ctl)
ORDER = [("gq-stock-t4", "stock attention, 4 threads", "control"), ("gq-stock-t3", "stock attention, 3 threads", "control"),
         ("gq-new-t8", "new kernel, 8 threads", "change"), ("gq-new-t4", "new kernel, 4 threads", "change"),
         ("gq-fa-off-t8", "flash attention off, 8 threads", "change"),
         ("gq-head-q5k", "output head stored as Q5_K (5.5 bits), stock attention", "change"),
         ("gq-head-q4k", "output head stored as Q4_K (4.5 bits), stock attention", "change"),
         ("gq-head-q40", "output head stored as Q4_0 (4.5 bits), stock attention", "change")]
out = ["### Phase 3: one rule for every answer-shift result, on one common text (measured)\n",
       "SmallThinker-4B-A0.6B Q4_0. Every row was measured the same way: the same 12,288-token text (24 pieces of 512 tokens, the second half of each piece scored, 6,144 scored tokens), the same program (`tools/build/gqa`, llama.cpp b13024 with the kernel patch, stock attention unless the row says otherwise), one token per batch (like real generation) and the same reference: the stock attention code with 8 threads. KL divergence is how far the next-token probabilities moved from the reference (0 = identical); \"same top\" is how often both pick the same most likely token. Tools: `benchmarks/phase3/kld_controls.ps1`, `kld_head_decode.ps1`, `kld_compare.py`; raw data `results/raw/phase3_kld.jsonl` (labels starting `gq-`).\n",
       "| row | what changed | mean KL (+/- SE) | median KL | 99.9th percentile | same top (%) | verdict |", "|---|---|---|---|---|---|---|"]
for label, what, kind in ORDER:
    if label not in rows:
        out.append(f"| {label} | {what} | not run | | | | |")
        continue
    r = rows[label]
    m, se = r["mean_kld"]
    if kind == "control":
        verdict = "control (defines the noise level)"
    else:
        fails = []
        if m > mean_limit:
            fails.append("mean")
        if r["median_kld"] > median_limit:
            fails.append("median")
        verdict = "inside the noise level" if not fails else "above the noise level (" + " and ".join(fails) + (", by a wide margin" if m > 2 * mean_limit else ", only slightly" if (m <= 1.2 * mean_limit and r["median_kld"] <= 1.2 * median_limit) else "") + ")"
    out.append(f"| {label} | {what} | {m:.5f} +/- {se:.5f} | {r['median_kld']:.5f} | {r['p999_kld']:.3f} | {r['same_top_p'][0]:.2f} +/- {r['same_top_p'][1]:.2f} | {verdict} |")
out += ["",
        f"The noise level, from the two controls: mean KL {min(r['mean_kld'][0] for r in ctl):.4f} to {max(r['mean_kld'][0] for r in ctl):.4f}, median {min(r['median_kld'] for r in ctl):.5f} to {max(r['median_kld'] for r in ctl):.5f}. The limits of the rule are therefore mean KL {mean_limit:.5f} (larger control mean plus two standard errors) and median KL {median_limit:.5f} (1.5 times the larger control median).",
        "",
        "How to read this, and what it does not show:",
        "- The rule was chosen after we saw the controls. It is a way to apply the same yardstick to every row, not a proof. Two controls (3 and 4 threads) is a small base for a noise level.",
        "- \"Inside the noise level\" means this test cannot tell the change from the model's own run-to-run noise. It does not prove that nothing changed.",
        "- The likely reason for the noise (not tested) is that SmallThinker picks 4 of 32 experts per token, so a tiny rounding difference can change a close choice. We have not counted such changes.",
        "- An output-head change cannot change which experts a token uses (the head is the last step), so its shift is a real change of the model's output, not noise. The head rows say how large that change is compared with the noise, not that it is harmless.",
        "- One model, one text, 6,144 scored tokens."]
open(os.path.join(ROOT, "results", "phase3_kl_controls.md"), "w", encoding="utf-8").write("\n".join(out) + "\n")
print("\n".join(out))
