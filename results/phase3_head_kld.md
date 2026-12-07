### Phase 3: what happens to SmallThinker's answers if only its output head gets fewer bits (measured)

SmallThinker-4B-A0.6B (Q4_0 file) keeps its 151,936-token output head in Q6_K (6.56 bits per weight, 191 MB). That one tensor is about a third of all bytes read for every generated token, so storing it with fewer bits looks like a cheap speed-up. We tested what it does to the answers. Only `output.weight` was re-stored (made with `llama-quantize --allow-requantize --output-tensor-type`); every other tensor was proven byte-identical by hashing (see `benchmarks/phase3/make_head_variants.py`). The new head is made from the already-quantized Q6_K values, so its error is a little larger than a head quantized from the 16-bit original (we do not have the 16-bit weights).

How the change was measured: llama.cpp's own `llama-perplexity --kl-divergence` on a fixed 12,288-token text (24 pieces of 512 tokens, the second half of each piece scored, 255 positions per piece, so 6,120 scored tokens; GSM8K, IFEval and HumanEval prompts plus our own documents). KL divergence is how far the next-token probabilities moved from the original file (0 = identical). "Same top" is how often both versions pick the same most likely token. Tool: `benchmarks/phase3/kld_compare.py`. Raw data: `results/raw/phase3_kld.jsonl`.

**Final result: one token per batch, the same program as the noise controls, judged by the same rule** (details in [phase3_kl_controls.md](phase3_kl_controls.md); the thread-count controls give mean KL 0.0045 to 0.0046 and median 0.0012):

| head stored as | head size | mean KL | median | 99.9th percentile | same top token (%) | top token differs | verdict |
|---|---|---|---|---|---|---|---|
| Q5_K | 160 MB | 0.00488 +/- 0.00007 | 0.00329 | 0.037 | 95.29 +/- 0.27 | 1 in 21 | mean at the edge of the noise level, median above it |
| Q4_K | 131 MB | 0.01861 +/- 0.00026 | 0.01333 | 0.139 | 91.49 +/- 0.36 | 1 in 12 | far above |
| Q4_0 | 131 MB | 0.03648 +/- 0.00050 | 0.02588 | 0.254 | 88.04 +/- 0.41 | 1 in 8 | far above |

The first measurement (batches of 512 tokens, the official program, reference = the original file in that program) gave the same numbers within rounding: Q5_K 0.0049 (same top 95.4%, perplexity 11.070 against 11.033), Q4_K 0.0186 (91.4%, 11.227), Q4_0 0.0365 (88.1%, 11.481). That is expected, because a head change is deterministic.

What we can say (our reading of the numbers above):
- The head is the last step of the model, so changing it cannot change which experts any token uses. This KL divergence is pure head error, a real change of the output and not noise (reasoning, not tested).
- The two 4.5-bit heads move the answers 4 to 8 times more than the noise level, and raise the perplexity by 1.8 and 4.1 percent. They are clearly worse.
- The 5.5-bit head has a mean KL (0.0049) at the edge of the noise level (inside the limit built on the larger control, above the one built on the smaller control), but a median of 0.0033, 2.6 times the noise median, and its top token agrees with the reference 95.3 percent of the time against 96.6 to 96.9 for the controls. So the typical token shifts more than in the controls (median 2.6 times). This is a small real change, not a free one. Its perplexity change (+0.33 percent) is within the differences between thread counts (up to about 0.5 percent). Whether the shift matters for answer quality needs a task test, which we have not run.
- Our first plan used "mean KL below 0.001" as the line for "near lossless". That line was too strict (a harmless change of thread count fails it by a factor of 4), and we no longer use it.
- Bytes: a 5.5-bit head saves about 31 MB of the roughly 551 MB read per token (about 6 percent), a 4.5-bit head about 60 MB (about 11 percent) (CALCULATED). The speed of these files was measured later: +7.3 percent (5.5 bits), +11.9 percent (Q4_K) and +13.0 percent (Q4_0), all clear in one repeat run ([phase3_head_fast2.md](phase3_head_fast2.md); the first run was disturbed and is not used), and the answers of the first two on 30 questions per test are in [phase3_quality_heads.md](phase3_quality_heads.md).
