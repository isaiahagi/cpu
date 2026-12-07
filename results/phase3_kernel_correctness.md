### Phase 3: the tests we ran on the new long-context attention kernel (measured; speed is in a separate file)

**What was built.** `patches/ggml-cpu-fa-gqa-decode.patch` adds a new CPU kernel for the attention step of single-token generation in llama.cpp b13024 (`ggml/src/ggml-cpu/ops.cpp`). The stock kernel handles each query head one at a time, so the 6 query heads that share one key/value head (SmallThinker has 12 query heads and 2 key/value heads) each re-read and re-convert the same cached rows. The new kernel converts each cached row once, uses it for all the query heads of its group, computes the softmax on blocks of 16 positions with a vector exponential, prefetches the next block, and splits only the positions in use across the threads.

**When it is used.** Only when all of these hold; otherwise the stock code runs unchanged:
- one query token and at least 512 cache positions (counted after the cache is padded to a multiple of 256, so in practice the kernel starts at about 257 positions in use);
- 16-bit key and value cache, head size a multiple of 8 up to 256, key and value head sizes equal;
- at most 8 query heads per key/value head;
- no ALiBi, soft-capping, bias tensors or row-index tensors (`kv_rows`); one mask row shared by all heads;
- a build with AVX2, FMA and F16C (the code is compiled out otherwise).

**Switches** for A/B tests inside one program: `GGML_FA_GQA=0` (stock path), `GGML_FA_GQA_VALID=0` (stock split of the padded length), `GGML_FA_GQA_PF=0` (no prefetch).

**What "correct" means here.** The new code adds numbers in a different order than the stock code, so outputs cannot be bit-identical. We test (1) that llama.cpp's own tests pass, (2) that its errors against a float64 reference are not larger than the stock kernel's by more than a set factor, and (3) how far whole-model answers move.

#### 1. llama.cpp's own backend test
`test-backend-ops` in test mode, CPU backend, FLASH_ATTN_EXT. In b13024 it compares the optimized CPU code with the CPU reference path. All 6218 flash-attention cases passed. Most of those cases do not reach the new kernel (they have other shapes, or more than one query token). The one-token, 16-bit-cache subset (919 cases; some of them still run the stock code because of the other conditions above) passed 919 of 919 with the default settings and with each of the three switches changed. The patch adds cases for query-head ratios and head sizes that were missing. Logs: `phase3_kernel_tests/tbo_summary.txt` and `tbo_nb1_f16.txt` (the 1.6 MB log of all 6218 cases is not published).

#### 2. Our random-input test (`benchmarks/phase3/fa_gqa_test.cpp`)
After the first review we extended the test grid. The final run has 2880 input cases and 15,840 kernel runs per variant: cache lengths 512 to 8192 (including lengths that are not multiples of 256), 1 to 8 query heads per key/value head (5 and 7 were added), head sizes 64, 72, 80, 96, 128 and 256 (72, 80, 96 and 256 were added), masks (none, causal with padded tail, random holes, sliding-window-like, everything masked), 1 to 8 threads, plus runs with sinks and with large query values. Masked key/value rows were filled with NaN to show that they never reach the output. Worst error against a float64 reference over all runs (`phase3_kernel_tests/run_extended.txt`, per-case table in `fa_gqa_test_table_extended.txt`; the log itself names the table `fa_gqa_test_table.txt`, the name the program writes):

| kernel | max absolute error | max normalized mean squared error | NaN or Inf |
|---|---|---|---|
| stock | 9.90e-06 | 5.24e-11 | 0 |
| new | 2.85e-06 | 3.48e-12 | 0 |

The largest difference between new and stock outputs was 9.1e-06. The pass rule is that in every case the new kernel's error is within 4 times the stock error (absolute) and 16 times (squared). The worst single-case ratios were 1.86 and 1.14 (the test ignores errors below floors of 1e-6 and 1e-12 when it forms these ratios). So in some single cases the new kernel's error was larger than the stock kernel's, by at most 1.86 times, while its largest error over all runs was smaller. The first, smaller run (720 cases, 3960 runs per variant, head sizes 64 and 128, 1 to 8 heads without 5 and 7) gave the same picture (stock 8.68e-06, new 2.97e-06; logs `run.txt` and `fa_gqa_test_table.txt`).

Still not covered: a sink value of minus infinity (the stock code behaves the same way there, and real sinks are finite), and quantized caches (the kernel does not apply to them).
#### 3. Whole model, SmallThinker-4B-A0.6B Q4_0: how far the answers move

**Final test (common text, controls, one rule).** The same 12,288-token text and 24 pieces of 512 tokens as the other answer-shift tests (so contexts of at most 512 tokens), one token per batch, the same program, reference = stock attention with 8 threads. Full table and the rule: [phase3_kl_controls.md](phase3_kl_controls.md). In short:

| row | mean KL divergence | median | same top token (%) | verdict |
|---|---|---|---|---|
| stock attention, 4 threads (control) | 0.00454 +/- 0.00015 | 0.00125 | 96.94 +/- 0.22 | defines the noise level |
| stock attention, 3 threads (control) | 0.00465 +/- 0.00022 | 0.00121 | 96.60 +/- 0.23 | defines the noise level |
| new kernel, 8 threads | 0.00452 +/- 0.00022 | 0.00122 | 97.01 +/- 0.22 | inside the noise level |
| new kernel, 4 threads | 0.00419 +/- 0.00013 | 0.00120 | 96.96 +/- 0.22 | inside the noise level |

Changing the thread count of the old code (which changes how partial sums are combined) moves the answers by a mean KL divergence of about 0.0045, and the top token changes for about 1 token in 30. The new kernel moves them by the same amount or less. So the new kernel is inside the noise that any change of arithmetic order produces in this model, by the rule in the controls file. That does not prove that nothing changed: the test cannot see a shift smaller than the noise, and the noise level rests on two controls. The likely reason for the noise (not tested) is that SmallThinker picks 4 of 32 experts per token, so a tiny rounding difference can change a close choice. Because every piece is 512 tokens long and the cache is padded to 256, the new kernel only ran for the later part of each piece, and this answer test says nothing directly about the 2048 and 8192-token contexts of the speed tests; for those, only the float64 test above (512 to 8192 positions) checks the kernel.

**First, smaller test (kept for the record).** Before the controls existed, the same question was asked on a smaller text that was not recorded (2 pieces of 1024 tokens, about 1,000 scored tokens, stock kernel with 4 threads as the reference). Logs: kld_*.txt and ppl_*.txt in phase3_kernel_tests/.

| run | kernel | threads | perplexity | mean KL divergence from the reference | same top token (%) |
|---|---|---|---|---|---|
| reference | stock | 4 | 15.193 | 0 | 100 |
| repeat of the reference | stock | 4 | 15.193 | (identical) | |
| thread-count control | stock | 3 | 15.264 | 0.00557 +/- 0.00055 | 96.1 +/- 0.6 |
| new kernel | new | 4 | 15.126 | 0.00485 +/- 0.00026 | 96.4 +/- 0.6 |

The stock code gives exactly the same answer when repeated (perplexity 15.1928 twice), so it is deterministic for a given thread count. This test used a different text and a smaller sample, which is why its numbers differ a little from the final test above; it points the same way.

**Other limits.** The new kernel has every thread scan the mask from both ends to find the cached positions in use (extra work that the speed numbers include). It also relies on two details of the stock code that combines the partial results, so a future change there would need the patch to be revisited. Speed is in [phase3_kernel_speed.md](phase3_kernel_speed.md) and [phase3_kernel_llama_speed.md](phase3_kernel_llama_speed.md).