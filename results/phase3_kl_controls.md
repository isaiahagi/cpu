### Phase 3: one rule for every answer-shift result, on one common text (measured)

SmallThinker-4B-A0.6B Q4_0. Every row was measured the same way: the same 12,288-token text (24 pieces of 512 tokens, the second half of each piece scored, 255 positions per piece, 6,120 scored tokens), the same program (`tools/build/gqa`, llama.cpp b13024 with the kernel patch, stock attention unless the row says otherwise), one token per batch (like real generation) and the same reference: the stock attention code with 8 threads. KL divergence is how far the next-token probabilities moved from the reference (0 = identical); "same top" is how often both pick the same most likely token. Tools: `benchmarks/phase3/kld_controls.ps1`, `kld_head_decode.ps1`, `kld_compare.py`; raw data `results/raw/phase3_kld.jsonl` (labels starting `gq-`).

| row | what changed | mean KL (+/- SE) | median KL | 99.9th percentile | same top (%) | verdict |
|---|---|---|---|---|---|---|
| gq-stock-t4 | stock attention, 4 threads | 0.00454 +/- 0.00015 | 0.00125 | 0.149 | 96.94 +/- 0.22 | control (defines the noise level) |
| gq-stock-t3 | stock attention, 3 threads | 0.00465 +/- 0.00022 | 0.00121 | 0.138 | 96.60 +/- 0.23 | control (defines the noise level) |
| gq-new-t8 | new kernel, 8 threads | 0.00452 +/- 0.00022 | 0.00122 | 0.127 | 97.01 +/- 0.22 | inside the noise level |
| gq-new-t4 | new kernel, 4 threads | 0.00419 +/- 0.00013 | 0.00120 | 0.103 | 96.96 +/- 0.22 | inside the noise level |
| gq-fa-off-t8 | flash attention off, 8 threads | 0.00526 +/- 0.00015 | 0.00173 | 0.132 | 96.47 +/- 0.24 | at the edge of the noise level (mean slightly above the limit; inside it with three standard errors) |
| gq-head-q5k | output head stored as Q5_K (5.5 bits), stock attention | 0.00488 +/- 0.00007 | 0.00329 | 0.037 | 95.29 +/- 0.27 | median above the noise level, mean at the edge |
| gq-head-q4k | output head stored as Q4_K (4.5 bits), stock attention | 0.01861 +/- 0.00026 | 0.01333 | 0.139 | 91.49 +/- 0.36 | above the noise level (mean and median, by a wide margin) |
| gq-head-q40 | output head stored as Q4_0 (4.5 bits), stock attention | 0.03648 +/- 0.00050 | 0.02588 | 0.254 | 88.04 +/- 0.41 | above the noise level (mean and median, by a wide margin) |

The noise level, from the two controls: mean KL 0.0045 to 0.0046, median 0.00121 to 0.00125. The limits of the rule are therefore mean KL 0.00508 (larger control mean plus two standard errors) and median KL 0.00187 (1.5 times the larger control median). For comparison, the mean limit would be 0.00530 with three standard errors, and 0.00485 if it were built on the smaller control.

How to read this, and what it does not show:
- The rule was written down after we had seen the results of all the rows it judges, except the three final head rows (whose values we knew from an earlier run). The flash-attention-off result was already in hand when the two thresholds (two standard errors, 1.5 times the median) were picked. It is a way to apply the same yardstick to every row, not a proof. Two controls (3 and 4 threads) is a small base for a noise level.
- The borderline verdicts depend on those choices. With three standard errors instead of two, the mean limit would be 0.00530 and flash attention off (0.00526) would be inside it. With a limit built on the smaller control (0.00454 plus two standard errors = 0.00485), the Q5_K head's mean (0.00488) would be above it. That is why we write "at the edge of the noise level" for both. A rule fixed before the run, and more controls (2, 5, 6 and 7 threads), would be better.
- "Inside the noise level" means this test cannot tell the change from the shift that a harmless change of arithmetic order (here, the thread count) produces. It does not prove that nothing changed. The stock code gives the same answer every time for a given thread count, so this is not run-to-run noise.
- The likely reason for the noise (not tested) is that SmallThinker picks 4 of 32 experts per token, so a tiny rounding difference can change a close choice. We have not counted such changes.
- An output-head change cannot change which experts a token uses (the head is the last step), so its shift is a real change of the model's output, not noise. The head rows say how large that change is compared with the noise, not that it is harmless.
- The limit uses only the standard error of the control, not that of the row being judged. The standard errors printed by `llama-perplexity` treat tokens as independent, although neighbouring tokens in a piece are not, so they are probably too small. Under the rule as written, a change with the same true mean as the control would go over the limit about 8 percent of the time. A paired comparison per token would be stronger; we did not do it.
- Contexts of at most 512 tokens: each piece is 512 tokens and only the second half is scored, and the new kernel only runs once the padded cache holds 512 positions, so it ran only for the later part of each piece. The speed claims are at 2048 and 8192 tokens. We did not run an answer test with a longer context.
- One model, one text, 6,120 scored tokens.
