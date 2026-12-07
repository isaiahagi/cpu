### Phase 3: does turning flash attention off change SmallThinker's answers? (measured)

Paper 4 found that `-fa 0` (flash attention off) makes SmallThinker much faster at long context, but the small accuracy test could not say whether answers got worse. Here we measure it directly with KL divergence on the same 12,288-token text and 24 pieces as `phase3_head_kld.md` (same tool, same original file as the reference, default flags = flash attention on).

| test | flags | mean KL divergence | median | 99.9th percentile | same top word (%) | perplexity (reference run) |
|---|---|---|---|---|---|---|
| fa-off-prefill | 512 tokens per batch, `--flash-attn off` | 0.0058 +/- 0.0002 | 0.0018 | 0.149 | 96.4 +/- 0.2 | 11.006 (11.033) |
| fa-off-decode | one token per batch (like real generation), `--flash-attn off` | 0.0056 +/- 0.0002 | 0.0018 | 0.142 | 96.3 +/- 0.2 | 11.004 (10.985) |

Flash attention off shifts the probabilities by about 0.0056 and changes the top word on about 1 token in 27. That is as large as the output-head change above, so on its own it would look like a quality cost.
The control that explains it is in `phase3_kernel_correctness.md`: running the unchanged flash attention code with 3 threads instead of 4 shifts the answers by the same amount (0.0056, same top word 96.1 percent). SmallThinker is a mixture-of-experts model, and tiny rounding differences can flip which experts a token uses, so ANY harmless change of arithmetic order moves the answers by about this much. Flash attention off is therefore inside the model's own noise level. It is not a measurable quality loss, and it is not proven to be free either: the test cannot see a change smaller than the noise.
Raw data: `results/raw/phase3_kld.jsonl`.
