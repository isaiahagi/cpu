### Phase 3: one rule for every answer-shift result, on one common text (measured)

SmallThinker-4B-A0.6B Q4_0. Every row was measured the same way: the same 12,288-token text (24 pieces of 512 tokens, the second half of each piece scored, 6,144 scored tokens), the same program (`tools/build/gqa`, llama.cpp b13024 with the kernel patch, stock attention unless the row says otherwise), one token per batch (like real generation) and the same reference: the stock attention code with 8 threads. KL divergence is how far the next-token probabilities moved from the reference (0 = identical); "same top" is how often both pick the same most likely token. Tools: `benchmarks/phase3/kld_controls.ps1`, `kld_head_decode.ps1`, `kld_compare.py`; raw data `results/raw/phase3_kld.jsonl` (labels starting `gq-`).

| row | what changed | mean KL (+/- SE) | median KL | 99.9th percentile | same top (%) | verdict |
|---|---|---|---|---|---|---|
| gq-stock-t4 | stock attention, 4 threads | 0.00454 +/- 0.00015 | 0.00125 | 0.149 | 96.94 +/- 0.22 | control (defines the noise level) |
| gq-stock-t3 | stock attention, 3 threads | 0.00465 +/- 0.00022 | 0.00121 | 0.138 | 96.60 +/- 0.23 | control (defines the noise level) |
| gq-new-t8 | new kernel, 8 threads | 0.00452 +/- 0.00022 | 0.00122 | 0.127 | 97.01 +/- 0.22 | inside the noise level |
| gq-new-t4 | new kernel, 4 threads | 0.00419 +/- 0.00013 | 0.00120 | 0.103 | 96.96 +/- 0.22 | inside the noise level |
| gq-fa-off-t8 | flash attention off, 8 threads | 0.00526 +/- 0.00015 | 0.00173 | 0.132 | 96.47 +/- 0.24 | above the noise level (mean, only slightly) |
| gq-head-q5k | output head stored as Q5_K (5.5 bits), stock attention | 0.00488 +/- 0.00007 | 0.00329 | 0.037 | 95.29 +/- 0.27 | above the noise level (median) |
| gq-head-q4k | output head stored as Q4_K (4.5 bits), stock attention | 0.01861 +/- 0.00026 | 0.01333 | 0.139 | 91.49 +/- 0.36 | above the noise level (mean and median, by a wide margin) |
| gq-head-q40 | output head stored as Q4_0 (4.5 bits), stock attention | 0.03648 +/- 0.00050 | 0.02588 | 0.254 | 88.04 +/- 0.41 | above the noise level (mean and median, by a wide margin) |

The noise level, from the two controls: mean KL 0.0045 to 0.0046, median 0.00121 to 0.00125. The limits of the rule are therefore mean KL 0.00508 (larger control mean plus two standard errors) and median KL 0.00187 (1.5 times the larger control median).

How to read this, and what it does not show:
- The rule was chosen after we saw the controls. It is a way to apply the same yardstick to every row, not a proof. Two controls (3 and 4 threads) is a small base for a noise level.
- "Inside the noise level" means this test cannot tell the change from the model's own run-to-run noise. It does not prove that nothing changed.
- The likely reason for the noise (not tested) is that SmallThinker picks 4 of 32 experts per token, so a tiny rounding difference can change a close choice. We have not counted such changes.
- An output-head change cannot change which experts a token uses (the head is the last step), so its shift is a real change of the model's output, not noise. The head rows say how large that change is compared with the noise, not that it is harmless.
- One model, one text, 6,144 scored tokens.
