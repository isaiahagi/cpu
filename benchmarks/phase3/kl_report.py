"""Phase 3: one rule for every answer-shift (KL divergence) result, applied by a script so the verdicts cannot drift.

Reads results/raw/phase3_kld.jsonl (labels that start with "gq-": same text, same 24 x 512 pieces, same program, one token per batch, same reference)
and writes results/phase3_kl_controls.md.

The noise level is measured by the thread-count controls (stock attention code with 4 and with 3 threads against the 8-thread reference).
THE RULE. It was written down after we had seen the results of every row it judges except the three final head rows (whose values we knew from an
earlier run), and the flash-attention-off result was already in hand when the two thresholds were picked. It is a way to apply one yardstick to
every row, not a rule fixed before the data:
  a change is "inside the noise level" if BOTH
    (1) its mean KL divergence is not above  (the larger control mean) + 2 x (that control's standard error),
    (2) its median KL divergence is not above 1.5 x (the larger control median).
  Otherwise it is "above the noise level" and we say which of the two failed.
Because borderline verdicts depend on those choices, two sensitivity limits are printed next to the rule: three standard errors instead of two, and the
limit built on the smaller control instead of the larger one. A row that goes over the rule only slightly (or whose mean flips with the smaller control)
is described as "at the edge of the noise level".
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
small = min(ctl, key=lambda r: r["mean_kld"][0])
mean_limit = big["mean_kld"][0] + 2 * big["mean_kld"][1]
mean_limit3 = big["mean_kld"][0] + 3 * big["mean_kld"][1]          # sensitivity: three standard errors
mean_limit_small = small["mean_kld"][0] + 2 * small["mean_kld"][1]  # sensitivity: built on the smaller control
median_limit = 1.5 * max(r["median_kld"] for r in ctl)
ORDER = [("gq-stock-t4", "stock attention, 4 threads", "control"), ("gq-stock-t3", "stock attention, 3 threads", "control"),
         ("gq-new-t8", "new kernel, 8 threads", "change"), ("gq-new-t4", "new kernel, 4 threads", "change"),
         ("gq-fa-off-t8", "flash attention off, 8 threads", "change"),
         ("gq-head-q5k", "output head stored as Q5_K (5.5 bits), stock attention", "change"),
         ("gq-head-q4k", "output head stored as Q4_K (4.5 bits), stock attention", "change"),
         ("gq-head-q40", "output head stored as Q4_0 (4.5 bits), stock attention", "change")]


def verdict(r):
    m, med = r["mean_kld"][0], r["median_kld"]
    mean_fail, med_fail = m > mean_limit, med > median_limit
    if not mean_fail and not med_fail:
        return "inside the noise level"
    if mean_fail and not med_fail and m <= mean_limit3:
        return "at the edge of the noise level (mean slightly above the limit; inside it with three standard errors)"
    fails = [name for name, f in (("mean", mean_fail), ("median", med_fail)) if f]
    s = "above the noise level (" + " and ".join(fails) + (", by a wide margin" if m > 2 * mean_limit else "") + ")"
    if med_fail and not mean_fail and m > mean_limit_small:
        s = "median above the noise level, mean at the edge"
    return s


out = ["### Phase 3: one rule for every answer-shift result, on one common text (measured)\n",
       "SmallThinker-4B-A0.6B Q4_0. Every row was measured the same way: the same 12,288-token text (24 pieces of 512 tokens, the second half of each piece scored, 255 positions per piece, 6,120 scored tokens), the same program (`tools/build/gqa`, llama.cpp b13024 with the kernel patch, stock attention unless the row says otherwise), one token per batch (like real generation) and the same reference: the stock attention code with 8 threads. KL divergence is how far the next-token probabilities moved from the reference (0 = identical); \"same top\" is how often both pick the same most likely token. Tools: `benchmarks/phase3/kld_controls.ps1`, `kld_head_decode.ps1`, `kld_compare.py`; raw data `results/raw/phase3_kld.jsonl` (labels starting `gq-`).\n",
       "| row | what changed | mean KL (+/- SE) | median KL | 99.9th percentile | same top (%) | verdict |", "|---|---|---|---|---|---|---|"]
for label, what, kind in ORDER:
    if label not in rows:
        out.append(f"| {label} | {what} | not run | | | | |")
        continue
    r = rows[label]
    m, se = r["mean_kld"]
    v = "control (defines the noise level)" if kind == "control" else verdict(r)
    out.append(f"| {label} | {what} | {m:.5f} +/- {se:.5f} | {r['median_kld']:.5f} | {r['p999_kld']:.3f} | {r['same_top_p'][0]:.2f} +/- {r['same_top_p'][1]:.2f} | {v} |")
out += ["",
        f"The noise level, from the two controls: mean KL {min(r['mean_kld'][0] for r in ctl):.4f} to {max(r['mean_kld'][0] for r in ctl):.4f}, median {min(r['median_kld'] for r in ctl):.5f} to {max(r['median_kld'] for r in ctl):.5f}. The limits of the rule are therefore mean KL {mean_limit:.5f} (larger control mean plus two standard errors) and median KL {median_limit:.5f} (1.5 times the larger control median). For comparison, the mean limit would be {mean_limit3:.5f} with three standard errors, and {mean_limit_small:.5f} if it were built on the smaller control.",
        "",
        "How to read this, and what it does not show:",
        "- The rule was written down after we had seen the results of all the rows it judges, except the three final head rows (whose values we knew from an earlier run). The flash-attention-off result was already in hand when the two thresholds (two standard errors, 1.5 times the median) were picked. It is a way to apply the same yardstick to every row, not a proof. Two controls (3 and 4 threads) is a small base for a noise level.",
        f"- The borderline verdicts depend on those choices. With three standard errors instead of two, the mean limit would be {mean_limit3:.5f} and flash attention off ({rows['gq-fa-off-t8']['mean_kld'][0]:.5f}) would be inside it. With a limit built on the smaller control ({small['mean_kld'][0]:.5f} plus two standard errors = {mean_limit_small:.5f}), the Q5_K head's mean ({rows['gq-head-q5k']['mean_kld'][0]:.5f}) would be above it. That is why we write \"at the edge of the noise level\" for both. A rule fixed before the run, and more controls (2, 5, 6 and 7 threads), would be better." if all(k in rows for k in ("gq-fa-off-t8", "gq-head-q5k")) else "- The borderline verdicts depend on those choices (three standard errors instead of two, or a limit built on the smaller control).",
        "- \"Inside the noise level\" means this test cannot tell the change from the shift that a harmless change of arithmetic order (here, the thread count) produces. It does not prove that nothing changed. The stock code gives the same answer every time for a given thread count, so this is not run-to-run noise.",
        "- The likely reason for the noise (not tested) is that SmallThinker picks 4 of 32 experts per token, so a tiny rounding difference can change a close choice. We have not counted such changes.",
        "- An output-head change cannot change which experts a token uses (the head is the last step), so its shift is a real change of the model's output, not noise. The head rows say how large that change is compared with the noise, not that it is harmless.",
        "- The limit uses only the standard error of the control, not that of the row being judged. The standard errors printed by `llama-perplexity` treat tokens as independent, although neighbouring tokens in a piece are not, so they are probably too small. Under the rule as written, a change with the same true mean as the control would go over the limit about 8 percent of the time. A paired comparison per token would be stronger; we did not do it.",
        "- Contexts of at most 512 tokens: each piece is 512 tokens and only the second half is scored, and the new kernel only runs once the padded cache holds 512 positions, so it ran only for the later part of each piece. The speed claims are at 2048 and 8192 tokens. We did not run an answer test with a longer context.",
        "- One model, one text, 6,120 scored tokens."]
open(os.path.join(ROOT, "results", "phase3_kl_controls.md"), "w", encoding="utf-8", newline="\n").write("\n".join(out) + "\n")
print("\n".join(out))
