### Phase 3: what happens to SmallThinker's answers if only its output head gets fewer bits (measured)

SmallThinker-4B-A0.6B (Q4_0 file) keeps its 151,936-token output head in Q6_K (6.56 bits per weight, 191 MB). That one tensor is about a third of all bytes read for every generated token, so storing it with fewer bits looks like a cheap speed-up. We tested what it does to the answers. Only `output.weight` was re-stored (made with `llama-quantize --allow-requantize --output-tensor-type`); every other tensor was proven byte-identical by hashing (see `benchmarks/phase3/make_head_variants.py`). The new head is made from the already-quantized Q6_K values, so its error is a little larger than a head quantized from the 16-bit original (we do not have the 16-bit weights).

How the change was measured: llama.cpp's own `llama-perplexity --kl-divergence`. The original file first writes its probabilities for every next token over a fixed 12,288-token text (24 pieces of 512 tokens, the second half of each piece scored, so 6,144 scored tokens; GSM8K, IFEval and HumanEval prompts plus our own documents). Each variant is then compared with those probabilities. KL divergence is how far the probabilities moved (0 = identical). "Same top" is how often both versions pick the same most likely next token. Tool: `benchmarks/phase3/kld_compare.py`. Raw data: `results/raw/phase3_kld.jsonl`.

| head stored as | head size | mean KL divergence | median | 99.9th percentile | same top token (%) | top token differs | perplexity (original 11.033) |
|---|---|---|---|---|---|---|---|
| Q5_K | 160 MB | 0.0049 +/- 0.0001 | 0.0033 | 0.036 | 95.4 +/- 0.3 | 1 in 22 | 11.070 |
| Q4_K | 131 MB | 0.0186 +/- 0.0003 | 0.0132 | 0.132 | 91.4 +/- 0.4 | 1 in 12 | 11.227 |
| Q4_0 | 131 MB | 0.0365 +/- 0.0005 | 0.0257 | 0.266 | 88.1 +/- 0.4 | 1 in 8 | 11.481 |

What we can say (our reading of the numbers above):
- The head is the last step of the model, so changing it cannot change which experts any token uses. This KL divergence is therefore pure head error, with no expert-choice noise mixed in (reasoning, not tested).
- The two 4.5-bit heads move the answers 4 to 7 times more than the 5.5-bit head, and raise the perplexity by 1.8 and 4.1 percent. That is clearly more than the other changes we looked at (flash attention off, a different thread count), which move the answers by about 0.0056.
- The 5.5-bit head moves the answers by 0.0049, about the size of those other changes. We cannot tell from this table alone whether it hurts. Its perplexity change (+0.33 percent) is smaller than the run-to-run differences we saw between thread counts (up to about 0.5 percent in the small kernel test). The shape differs: the head shifts many tokens a little (median 0.0033), while the other changes shift a few tokens a lot (median about 0.002, 99.9th percentile 0.08 to 0.18).
- Our first plan used "mean KL below 0.001" as the line for "near lossless". That line was too strict: a change that is certainly harmless (a different thread count) also fails it by a factor of 5 in the one control we have. We no longer use it. We are repeating the controls on this same text and will then apply one rule to the head, flash attention off and the new kernel alike.
- Bytes: a 5.5-bit head saves about 31 MB of the roughly 545 MB read per token (about 6 percent), a 4.5-bit head about 60 MB (about 11 percent) (CALCULATED). The speed of these files is not measured yet; the run is specified in `benchmarks/phase3/spec_head.json`.
