### Phase 3: the tests we ran on the new long-context attention kernel (measured; speed is in a separate file)

**What was built.** `patches/ggml-cpu-fa-gqa-decode.patch` adds a new CPU kernel for the attention step of single-token generation in llama.cpp b13024 (`ggml/src/ggml-cpu/ops.cpp`). The stock kernel handles each query head one at a time, so the 6 query heads that share one key/value head (SmallThinker has 12 query heads and 2 key/value heads) each re-read and re-convert the same cached rows. The new kernel converts each cached row once, uses it for all the query heads of its group, computes the softmax on blocks of 16 positions with a vector exponential, prefetches the next block, and splits only the positions in use across the threads.

**When it is used.** Only when all of these hold; otherwise the stock code runs unchanged:
- one query token and at least 512 cache positions;
- 16-bit key and value cache, head size a multiple of 8 up to 256, key and value head sizes equal;
- at most 8 query heads per key/value head;
- no ALiBi, soft-capping, bias tensors or row-index tensors (`kv_rows`); one mask row shared by all heads;
- a build with AVX2, FMA and F16C (the code is compiled out otherwise).

**Switches** for A/B tests inside one program: `GGML_FA_GQA=0` (stock path), `GGML_FA_GQA_VALID=0` (stock split of the padded length), `GGML_FA_GQA_PF=0` (no prefetch).

**What "correct" means here.** The new code adds numbers in a different order than the stock code, so outputs cannot be bit-identical. We test (1) that llama.cpp's own tests pass, (2) that its errors against a float64 reference are not larger than the stock kernel's by more than a set factor, and (3) how far whole-model answers move.

#### 1. llama.cpp's own backend test
`test-backend-ops` in test mode, CPU backend, FLASH_ATTN_EXT. In b13024 it compares the optimized CPU code with the CPU reference path. All 6218 flash-attention cases passed. Most of those cases do not reach the new kernel (they have other shapes, or more than one query token). The one-token, 16-bit-cache subset (919 cases; some of them still run the stock code because of the other conditions above) passed 919 of 919 with the default settings and with each of the three switches changed. The patch adds cases for query-head ratios and head sizes that were missing. Logs: `phase3_kernel_tests/tbo_summary.txt` and `tbo_nb1_f16.txt` (the 1.6 MB log of all 6218 cases is not published).

#### 2. Our random-input test (`benchmarks/phase3/fa_gqa_test.cpp`)
720 input cases and 3960 kernel runs per variant: cache lengths 512 to 8192 (including lengths that are not multiples of 256), 1, 2, 3, 4, 6 and 8 query heads per key/value head, head sizes 64 and 128, masks (none, causal with padded tail, random holes, sliding-window-like, everything masked), 1 to 8 threads. Masked key/value rows were filled with NaN to show that they never reach the output. Worst error against a float64 reference over all runs (`phase3_kernel_tests/run.txt`, per-case table in `fa_gqa_test_table.txt`):

| kernel | max absolute error | max normalized mean squared error | NaN or Inf |
|---|---|---|---|
| stock | 8.68e-06 | 5.42e-11 | 0 |
| new | 2.97e-06 | 3.17e-12 | 0 |

The largest difference between new and stock outputs was 8.0e-06. The pass rule is that in every case the new kernel's error is within 4 times the stock error (absolute) and 16 times (squared). The worst single-case ratios were 1.57 and 1.19. So in some single cases the new kernel's error was larger than the stock kernel's, by at most 1.57 times, while its largest error over all runs was smaller.

Not covered yet: 5 and 7 query heads per key/value head (the kernel allows them but no test runs them), head sizes 72, 80, 96 and 256 in the float64 test (they appear only in a few backend-test cases with a looser limit), and a sink value of minus infinity. These tests are planned.

#### 3. Whole model, SmallThinker-4B-A0.6B Q4_0, one token per batch, 2 pieces of 1024 tokens (small test)
Reference run: stock kernel, 4 threads. `llama-perplexity` with `--kl-divergence`; the text was chosen by the person who ran the test and was not recorded. Logs: `kld_*.txt` and `ppl_*.txt` in `phase3_kernel_tests/`.

| run | kernel | threads | perplexity | mean KL divergence from the reference | same top token (%) |
|---|---|---|---|---|---|
| reference | stock | 4 | 15.193 | 0 | 100 |
| repeat of the reference | stock | 4 | 15.193 | (identical) | |
| thread-count control | stock | 3 | 15.264 | 0.00557 +/- 0.00055 | 96.1 +/- 0.6 |
| thread-count control | stock | 2 | 15.243 | not run | |
| new kernel | new | 4 | 15.126 | 0.00485 +/- 0.00026 | 96.4 +/- 0.6 |
| new kernel | new | 3 | 15.271 | not run | |
| new kernel, stock split of the padded length | new | 4 | 15.224 | not run | |

Reading it. The stock code gives exactly the same answer when repeated (perplexity 15.1928 twice), so it is deterministic for a given thread count. Changing its thread count from 4 to 3 changes how partial sums are combined and moved the answers by a mean KL divergence of 0.0056 in this test; the top token changed for about 1 token in 25. The new kernel moved them by 0.0049, the same size. The likely reason (not tested) is that SmallThinker picks 4 of 32 experts per token, so a tiny rounding difference can change a close choice. If that is right, the new kernel is inside the noise that any change of arithmetic order produces. `phase3_fa_off_kld.md` and `phase3_head_kld.md` show changes of the same size.

Limits of this test: only about 1,000 scored tokens (the standard error of each KL value is 0.0003 to 0.0005), one model, a text that was not recorded, and a single thread-count control. We are repeating it on the common 24 x 512 text of the other two files, with several thread counts for the stock code, and will then apply one rule to the kernel, flash attention off and the output head.

Other limits: the new kernel has every thread scan the mask from both ends to find the cached positions in use (extra work that the speed numbers include). It also relies on two details of the stock code that combines the partial results, so a future change there would need the patch to be revisited. Speed is not measured in this file; see `phase3_kernel_speed.md` once the timing runs are finished.
