### Phase 3: does turning flash attention off change SmallThinker's answers? (measured)

Paper 4 found that `-fa 0` (flash attention off) makes SmallThinker much faster at long context, but its small accuracy test could not say whether the answers got worse. We measure the shift with KL divergence (how far the next-token probabilities moved; 0 = identical). The final measurement, with controls, is in [phase3_kl_controls.md](phase3_kl_controls.md): the same 12,288-token text in 24 pieces of 512 tokens, one token per batch, the same program, and one rule for every change.

**Final result (common text, same program, reference = stock attention with 8 threads).**

| row | mean KL divergence | median | same top token (%) |
|---|---|---|---|
| thread-count controls (stock attention code, 4 and 3 threads) | 0.00454 and 0.00465 | 0.00125 and 0.00121 | 96.94 and 96.60 |
| flash attention off (8 threads) | 0.00526 +/- 0.00015 | 0.00173 | 96.47 +/- 0.24 |

By the rule in the controls file (mean no higher than 0.00508 and median no higher than 0.00187), flash attention off is **at the edge of the noise level**: its mean (0.00526) is slightly above the limit and its median (0.00173) is inside it. The verdict depends on how the limit is set: with three standard errors instead of two, the mean limit would be 0.00530 and flash attention off would be inside. The rule was chosen when this result was already known (see the controls file). In mean KL it is about 13 to 16 percent above the two thread-count controls, and its top token agrees with the reference slightly less often (96.5 percent against 96.6 to 96.9). So we cannot call flash attention off harmless, and the difference is small. The test cannot tell a small real change from the noise of this model, and the controls are only two.

**Earlier measurements with the official binary** (the first test, before the controls existed; the reference was the official binary's own default run, 24 pieces of 512 tokens, the same text):

| test | flags | mean KL divergence | median | 99.9th percentile | same top token (%) | perplexity (reference run) |
|---|---|---|---|---|---|---|
| fa-off-prefill | 512 tokens per batch, `--flash-attn off` | 0.0058 +/- 0.0002 | 0.0018 | 0.149 | 96.4 +/- 0.2 | 11.006 (11.033) |
| fa-off-decode | one token per batch, `--flash-attn off` | 0.0056 +/- 0.0002 | 0.0018 | 0.142 | 96.3 +/- 0.2 | 11.004 (10.985) |

These were measured with a different program (the official build), so they are not on the same scale as the controls above; they agree with them in size.

**The likely reason for the noise (not tested):** SmallThinker picks 4 of 32 experts for each token, and a tiny rounding difference can change a close choice. We have not counted expert changes directly.

Raw data: `results/raw/phase3_kld.jsonl` (labels `fa-off-*` for the official binary, `gq-*` for the controls).
