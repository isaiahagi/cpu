### Phase 3: what happens to SmallThinker's answers if only its output head gets fewer bits (measured)

SmallThinker-4B-A0.6B (Q4_0 file) keeps its 151,936-word output head in Q6_K (6.56 bits per weight, 191 MB). That one tensor is about a third of all bytes read for every generated token, so storing it with fewer bits looks like free speed. We tested that. Only `output.weight` was re-stored (made with `llama-quantize --allow-requantize --output-tensor-type`); every other tensor was proven byte-identical by hashing (see `benchmarks/phase3/make_head_variants.py`). The new head is made from the already-quantized Q6_K values, so its error is a little larger than a head quantized from the 16-bit original (we do not have the 16-bit weights).

How the change was measured: `llama.cpp`'s own `llama-perplexity --kl-divergence`. The original file first writes its probabilities for every next word over a fixed 12,288-token text (24 pieces of 512 tokens, the second half of each piece scored, so 6,144 scored tokens; GSM8K, IFEval and HumanEval prompts plus our own documents). Each variant is then compared with those probabilities. KL divergence is how far the probabilities moved (0 = identical, lower is closer). "Same top" is how often both versions pick the same most likely next word. Tool: `benchmarks/phase3/kld_compare.py`. Raw data: `results/raw/phase3_kld.jsonl`.

| head stored as | head size | mean KL divergence | median | 99.9th percentile | same top word (%) | perplexity (original 11.033) |
|---|---|---|---|---|---|---|
| head-q5_k | 160 MB | 0.0049 +/- 0.0001 | 0.0033 | 0.036 | 95.4 +/- 0.3 | 11.070 |
| head-q4_k | 131 MB | 0.0186 +/- 0.0003 | 0.0132 | 0.132 | 91.4 +/- 0.4 | 11.227 |
| head-q4_0 | 131 MB | 0.0365 +/- 0.0005 | 0.0257 | 0.266 | 88.1 +/- 0.4 | 11.481 |

What it means (our reading of the numbers above):
- Going from 6.56 to 5.5 bits already changes the model's top choice for about 1 token in 22. At 4.5 bits it is 1 in 12 (Q4_K) or 1 in 8 (Q4_0).
- For scale: our rule for "near lossless" was a mean KL divergence below 0.001. All three fail it by a wide margin. The head is sensitive in this model, so the byte saving (about 6 percent of all bytes per token at 5.5 bits, about 11 percent at 4.5 bits, CALCULATED) is not free.
- We did not time these files, because the quality cost already rules them out as a free speed-up.
