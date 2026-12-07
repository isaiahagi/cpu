### Phase 3: is the new long-context attention kernel correct? (measured; speed is in a separate file)

What was built. `patches/ggml-cpu-fa-gqa-decode.patch` adds a new CPU kernel for the attention step of single-token generation in llama.cpp b13024 (`ggml/src/ggml-cpu/ops.cpp`). The stock kernel handles each of the model's query heads one at a time, so the 6 query heads that share one key/value head (SmallThinker has 12 query heads and 2 key/value heads) each re-read and re-convert the same cached rows. The new kernel converts each cached row once, uses it for all the query heads of its group, computes the softmax on blocks of 16 positions with a vector exponential, prefetches the next block, and splits only the positions that are really in use across the threads. It is used only when its conditions hold (one query token, at least 512 cache positions, 16-bit key/value cache, head size a multiple of 8 up to 256, at most 8 query heads per key/value head, no ALiBi or soft-capping, one mask row shared by all heads); in every other case the stock code runs unchanged. Switches for A/B tests inside one program: `GGML_FA_GQA=0` (stock path), `GGML_FA_GQA_VALID=0` (stock split of the padded length), `GGML_FA_GQA_PF=0` (no prefetch). The design and its limits are in the patch comments and in `benchmarks/phase3/fa_gqa_test.cpp`.

What "correct" means here. The new code adds numbers in a different order than the stock code, so outputs cannot be bit-identical. We test that it is at least as accurate as the stock kernel against a float64 reference, and that whole-model answers move no more than they move when the old code is run with a different thread count.

#### 1. llama.cpp's own test suite
`test-backend-ops` in test mode, CPU backend, FLASH_ATTN_EXT: 6218 of 6218 cases passed (`phase3_kernel_tests/tbo_summary.txt`). The patch adds a few cases for query-head ratios and head sizes that were missing.

#### 2. Our random-input test (`benchmarks/phase3/fa_gqa_test.cpp`)
720 input cases and 3960 kernel runs per variant: cache lengths 512 to 8192 (including lengths that are not multiples of 256), 1 to 8 query heads per key/value head, head sizes 64 and 128, masks (none, causal with padded tail, random holes, sliding-window-like, everything masked), 1 to 8 threads. Masked key/value rows were filled with NaN to prove they are never read. Worst error against a float64 reference over all runs (`phase3_kernel_tests/run.txt`, per-case table in `fa_gqa_test_table.txt`):

| kernel | max absolute error | max normalized mean squared error | NaN or Inf |
|---|---|---|---|
| stock | 8.68e-06 | 5.42e-11 | 0 |
| new | 2.97e-06 | 3.17e-12 | 0 |

Largest difference between new and stock outputs: 8.0e-06. The test passes only if the new kernel is within 4 times the stock absolute error and 16 times its normalized squared error in every case; the worst case ratios were 1.57 and 1.19.

#### 3. Whole model, SmallThinker-4B-A0.6B Q4_0, one token per batch, 2 pieces of 1024 tokens (small test)
Reference run: stock kernel, 4 threads. `llama-perplexity` with `--kl-divergence`; text chosen by the person who ran the test; see the logs `kld_*.txt` and `ppl_*.txt` in `phase3_kernel_tests/`.

| run | kernel | threads | perplexity | mean KL divergence from the reference | same top word (%) |
|---|---|---|---|---|---|
| reference | stock | 4 | 15.193 | 0 | 100 |
| repeat of the reference | stock | 4 | 15.193 | (identical) | |
| thread-count control | stock | 3 | 15.264 | 0.00557 +/- 0.00055 | 96.1 +/- 0.6 |
| thread-count control | stock | 2 | 15.243 | not run | |
| new kernel | new | 4 | 15.126 | 0.00485 +/- 0.00026 | 96.4 +/- 0.6 |
| new kernel | new | 3 | 15.271 | not run | |
| new kernel, stock split of the padded length | new | 4 | 15.224 | not run | |

Reading it. The stock code gives exactly the same answer when repeated (perplexity 15.1928 twice), so it is deterministic for a given thread count. Changing its thread count from 4 to 3 changes how partial sums are combined and moves the answers by a mean KL divergence of 0.0056, and the top word changes for about 1 token in 25. Switching to the new kernel moves them by 0.0049, which is the same size. So the new kernel is inside the noise that any change of arithmetic order produces in this model. (SmallThinker picks 4 of 32 experts per token, and tiny rounding differences can flip a close choice; this is why even harmless changes move the answers by about 0.005. `phase3_fa_off_kld.md` shows the same size for flash attention off.)

Limits of this test: only about 1,000 scored tokens (the standard error of each KL value is 0.0003 to 0.0005), one model, one text. A larger repeat (24 pieces) is planned. Only the cases the patch handles were tested for speed and answers; other cases run the stock code.

Speed is not measured in this file. See `phase3_kernel_speed.md` once the timing runs are finished.
