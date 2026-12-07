### Phase 3: does turning flash attention off change SmallThinker's answers? (measured; a repeat of the control is under way)

Paper 4 found that `-fa 0` (flash attention off) makes SmallThinker much faster at long context, but its small accuracy test could not say whether the answers got worse. Here we measure the shift directly with KL divergence, on the same 12,288-token text and 24 pieces as `phase3_head_kld.md`, with the same tool and the same original file as the reference (default flags, flash attention on). KL divergence is how far the next-token probabilities moved (0 = identical).

| test | flags | mean KL divergence | median | 99.9th percentile | same top token (%) | perplexity (reference run) |
|---|---|---|---|---|---|---|
| fa-off-prefill | 512 tokens per batch, `--flash-attn off` | 0.0058 +/- 0.0002 | 0.0018 | 0.149 | 96.4 +/- 0.2 | 11.006 (11.033) |
| fa-off-decode | one token per batch (like real generation), `--flash-attn off` | 0.0056 +/- 0.0002 | 0.0018 | 0.142 | 96.3 +/- 0.2 | 11.004 (10.985) |

Flash attention off shifts the probabilities by about 0.0056 and changes the top token for about 1 token in 27. That is the same size as the output-head change in `phase3_head_kld.md` (0.0049).

What we can and cannot say:
- A separate, smaller control (`phase3_kernel_correctness.md`) ran the unchanged stock attention code with 3 threads instead of 4 and got the same size of shift (0.0056, same top token 96.1 percent). That control used a different text, 1024-token pieces and only about 1,000 scored tokens, so on its own it does not fix the noise level for the 24 x 512 text used here.
- The likely reason (not tested) is that SmallThinker picks 4 of 32 experts for each token, and a tiny rounding difference can change a close choice. If that is right, a change of arithmetic order moves the answers by about this much, and flash attention off would be inside the model's own noise level. We have not measured expert changes directly.
- Until the controls are repeated on this text we do not call flash attention off harmless, and we do not call it harmful. The test cannot see a change smaller than the noise.

Raw data: `results/raw/phase3_kld.jsonl`.
