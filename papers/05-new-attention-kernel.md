# A Faster Attention Step for Long Context on a CPU: Our Own Kernel for One-Token Generation

Project: Crack the CPU
Hardware studied: AMD Ryzen 7 5700G, 16 GB DDR4-3200 memory, no graphics card used
Date: December 2026

## Abstract

Paper 3 found that the slowdown at longer context is almost all in one step, the attention step. That step read memory at about 7 GB/s, while the steps that read the model weights ran at 36 to 38 GB/s. Paper 4 showed that turning flash attention off helps, but it only swaps one slow code path for another. Here we wrote our own attention kernel for one-token generation. It converts each stored key and value row once and uses it for all the query heads that share it. It works on blocks of 16 tokens, prefetches the next block, and gives the threads only the cached tokens that are in use. We checked it with llama.cpp's own tests and a float64 comparison of our own, then measured its speed in a blocked, randomized test on a quiet machine.

SmallThinker-4B-A0.6B went from 38.8 to 52.0 tokens per second with 2048 tokens of context (34 percent faster, interval 22 to 46 percent) and from 18.9 to 32.8 with 8192 tokens (73 percent faster, interval 58 to 89 percent). With an empty context there was no clear change (61.7 to 63.4). Against the unmodified official build, which was 4 and 13 percent faster than our own build's old code at 2048 and 8192 tokens, the new kernel is 1.29 and 1.53 times as fast. Against turning flash attention off, it was 17 percent faster at 8192 tokens (clear) and about 10 percent faster at 2048 tokens (not clear). By our calculation the attention step now reads the cache at about 18 to 20 GB/s instead of about 7. For Llama 3.2 3B, which has a smaller sharing ratio, the gain at 2048 tokens was 15.5 percent (interval 13.3 to 17.8 percent), and not clearly different from turning flash attention off. In a repeat at 2048 tokens the gain over the old code was 33 to 36 percent with 4, 5 and 6 threads. In a test with contexts of up to 512 tokens, the model's answers moved by no more than they move when the old code runs with a different thread count. The mean KL divergence was 0.0042 to 0.0045 for the new kernel and 0.0045 to 0.0046 for the thread-count controls, so the new kernel is inside the noise level of this model. Flash attention off was at the edge of it (0.0053). At 2048 tokens SmallThinker now reaches our goal of 40 to 50 or more tokens per second (turning flash attention off had already reached it), and at 8192 tokens it writes 33.

## 1. Introduction

Our goal is a small model that writes 40 to 50 or more tokens per second on an ordinary processor, at a context length people really use. Paper 2 showed that SmallThinker-4B-A0.6B is the fastest model we tested at an empty context. Paper 3 showed that it slows down as the chat gets longer, and that almost all of the added time is in the attention step. Paper 4 showed that turning flash attention off is a way around the slow code (20 percent faster at 2048 tokens and 56 percent at 8192). But it replaces the slow code path with another, slightly less slow one.

In this paper we replace the slow code itself with our own kernel. We wrote a new attention kernel for one-token generation, checked it, and measured how much faster it is.

We ask these questions:

1. Is the new kernel correct? Does it give the same results as the old one, to within normal rounding?
2. How much faster is SmallThinker with the new kernel at an empty context, at 2048 tokens and at 8192 tokens, compared with the default code and with flash attention off?
3. Does the gain also show up in another model?
4. Does the model behave differently?
5. How close does this bring us to the goal?

## 2. Background

When a model writes one token, it has to look back at all earlier tokens through the attention step. Most recent models save memory by sharing: several "query heads" use the same stored keys and values, which are kept in the KV cache. This is called grouped-query attention. SmallThinker has 12 query heads that share 2 stored key and value heads, so 6 query heads use each stored head. Llama 3.2 3B has 24 query heads and 8 stored heads (3 per stored head).

The default attention code in llama.cpp b13024 (`ggml/src/ggml-cpu/ops.cpp`) splits the cached tokens across the threads, but each thread then handles the query heads one at a time. For each cached token and each head it converts the stored key and value from 16 to 32 bits and does one dot product, one exponential and one multiply-add. The 6 query heads that share a stored head therefore read and convert the same cached rows 6 times. Paper 3 measured 10.0 ms per token for the attention step at 2048 tokens with 4 threads. From that we calculate about 50 nanoseconds for each pair of cached token and head on one thread. That is roughly 190 to 235 processor cycles (at 3.8 to 4.6 GHz). That is far more than the memory needs. The cache read for one generated token is about 67 MB at 2048 tokens, which the memory could deliver in about 2 ms at the speed of the weight steps, while the step took 10 ms.

The idea is not new. We found three reports of it elsewhere. We did not check them and we did not use their code. The fork ik_llama.cpp is said to have merged attention code that handles the query heads of a group together (its pull requests 332 and 899, references 5 and 6). A pull request for llama.cpp itself (13319, reference 7) reorders the loops in the same way. It was opened in May 2025 and was still open when we last looked (6 December 2026), and its author tested a different processor and model. What we add is a version for the current split-across-the-cache code path of llama.cpp b13024, written and checked by us, and a measurement on this Ryzen 7 5700G.

## 3. The new kernel

The patch is `patches/ggml-cpu-fa-gqa-decode.patch`. It changes only the one-token case with a 16-bit cache and leaves every other case to the old code. In plain words, for each group of query heads that share a stored head, and for blocks of 16 cached tokens at a time, it:

1. converts each cached key row once and uses it for all the query heads of the group (6 for SmallThinker);
2. computes the attention weights for the whole block with a vector exponential, instead of one exponential per token (this is the softmax step, which turns scores into weights that add up to 1);
3. converts each cached value row once and adds it into the answers of all the heads of the group;
4. asks the processor to start loading the next block while it works on the current one (prefetch);
5. gives the threads only the cached tokens that are really in use, so that no thread waits at the end because it was handed empty padding.

The rest of the program is unchanged, including the barrier (the point where the threads wait for each other) and the way partial results are combined. Three switches let us compare old and new code inside one program: `GGML_FA_GQA=0` (old code), `GGML_FA_GQA_VALID=0` (old split of the padding) and `GGML_FA_GQA_PF=0` (no prefetch). The exact conditions under which the new code is used are listed in `results/phase3_kernel_correctness.md`.

## 4. How we tested

### 4.1 Correctness

We ran three kinds of tests. The first was llama.cpp's own backend tests for this operation. The second was a random-input test of our own against a float64 reference (2880 input cases and 15,840 runs per version, with 1 to 8 query heads per stored head and head sizes 64 to 256). The third was a whole-model answer comparison with KL divergence. KL divergence measures how far a model's next-token probabilities move; 0 means identical.

### 4.2 Speed

The same rules as Paper 4. Each launch is a separate program run. The run was split into 4 blocks. In each block every setting was run once at every context length in a fresh random order, after one throwaway warm-up per program. A launch repeated the 128-token test 3 times and we took its median.

We compared settings with a Welch interval and an exact rank test. A Welch interval is a 95 percent range for the difference of two averages that allows the two groups to have different spreads. An exact rank test uses only the order of the values. We called a difference "clear" only if the interval excluded zero and the launch ranges did not overlap. The comparisons were written down before the run in `benchmarks/phase3/spec_kernel_st.json`. The file was saved at 18:24 and the first launch started at 19:09, but the repository commit that holds it came later, so the file time is the evidence that it came first. We ran the old code and the new code from the same program, switched by an environment variable, so the compiler, the build and the libraries were identical. We also ran the official llama.cpp binary and flash attention off (`-fa 0`) as references.

Twelve comparisons were declared and each used the same rule. With 4 launches per setting the smallest possible exact p value is 0.029, so with that many comparisons some small differences called clear may be chance. The two smallest we called clear are the new kernel against flash attention off at an empty context (5.0 percent) and the official binary against the old code at 2048 tokens (4.1 percent). Those two are the most likely to be chance.

We closed all other programs for this run and recorded the load of the whole machine before every launch. The median was 6 percent. Two launches were made while we were saving files to the repository and show a higher load (79 and 41 percent; launches 41 and 42 in `results/phase3_kernel_st.md`). We kept them in the analysis. A memory speed check just before the run gave 41.3 GB/s with 3 threads, the same as an idle PC (`results/raw/phase3_membw_now.jsonl`). In Phase 3 we learned that other programs can cut the measured memory speed of this PC by 39 to 48 percent (`results/phase3_pc_noise.md`), so earlier speeds in this project may be lower than a quiet machine gives. The data of this run does not record which `GGML_FA_*` switches were set for each launch. The spec sets only `GGML_FA_GQA` per setting, and we did not set the other two in the shell. The runner now records them.

## 5. Results

### 5.1 The new kernel passed every correctness test we ran

All 6218 flash-attention cases of llama.cpp's backend test passed (only some of them reach the new kernel). The one-token, 16-bit-cache subset of 919 cases passed with each of the three switches. After the first review we extended our own float64 test to 2880 input cases and 15,840 runs per version, with 1 to 8 query heads per stored head and head sizes 64, 72, 80, 96, 128 and 256. The largest error of the new kernel over all runs was 2.9e-06, against 9.9e-06 for the old kernel, and nothing produced NaN or infinity. In single cases the new kernel's error was at most 1.86 times the old kernel's, within the limit we set (4 times). That ratio ignores errors below floors of 1e-6 and 1e-12. Details are in `results/phase3_kernel_correctness.md`.

### 5.2 Speed

Table 1 shows the mean of the 4 launch medians for each setting (SmallThinker-4B-A0.6B, Q4_0 file, 4 threads).

**Table 1. Tokens per second.** "Old code" is our own build of llama.cpp b13024 with the new kernel switched off (`GGML_FA_GQA=0`). "New kernel" is the same program with it on. "Flash attention off" is the same program with `-fa 0` (Paper 4 used the official binary for this). "Official binary" is the unmodified release. "Change" is the new kernel against the old code, as a percentage of the old-code mean, with a Welch 95 percent interval made from the launch medians.

| Context | Old code | New kernel | Change (95% interval) | Flash attention off | Official binary |
|---|---|---|---|---|---|
| empty | 61.7 | 63.4 | +2.8% (-6.0% to +11.6%), not clear | 60.4 | 63.3 |
| 2048 tokens | 38.8 | 52.0 | +34.0% (+21.8% to +46.3%), clear | 47.4 | 40.4 |
| 8192 tokens | 18.9 | 32.8 | +73.3% (+57.6% to +89.1%), clear | 28.0 | 21.4 |

Against flash attention off, the new kernel is 17.2 percent faster at 8192 tokens (interval 6.4 to 28.0 percent, clear) and 9.8 percent faster at 2048 tokens. At 2048 tokens the interval (0.0 to 19.6 percent) is just above zero, but the launch ranges overlap, so it is not clear by our rule. With an empty context the new kernel is 5.0 percent faster than flash attention off (clear).

One new-kernel launch at 2048 tokens was slow (47.6; its three repeats were 47.6, 47.3 and 50.1). The load recorded just before it was 3 percent and we cannot show a cause (a review session was reading files at about that time). A second new-kernel launch was also low, at 8192 tokens (30.0; repeats 28.3, 30.0 and 33.7). We kept both in the analysis because the analysis was declared in advance.

As a check, and not as a declared comparison, we also looked at the results without the first one. The new kernel is then at 53.5 tokens per second (SD 0.4), which is 37.8 percent faster than the old code and 13.0 percent faster than flash attention off. Without the second one the gain at 8192 tokens would be about 78 percent instead of 73. Even the slow launches are above every old-code launch: 47.6 against a highest old-code launch of 38.9 at 2048 tokens, and 30.0 against 19.5 at 8192 tokens (where the official binary's highest launch was 21.6). The low launch of the old code at an empty context (56.6) is also kept. Without it the old code is at 63.4, the same as the new kernel. All 56 launches are in `results/phase3_kernel_st.md`.

The official binary is 4.1 percent faster than our own build's old code at 2048 tokens and 13.2 percent faster at 8192 tokens (both clear). With an empty context the difference is not clear (interval -5.8 to +10.9 percent). The cause is not known. Compiler or build options are possible, and we did not test them. The comparison of old and new code is not affected, because both ran in the same program. Against the official binary the new kernel is 1.29 times as fast at 2048 tokens and 1.53 times at 8192 tokens (calculated from the means).

### 5.3 Where the time goes now

Take the empty-context time of the new kernel (15.77 ms per token) as the time of everything except attention over the cache. Then the extra time at 2048 tokens fell from 10.0 ms to 3.5 ms, and at 8192 tokens from 37.0 ms to 14.7 ms. With 67 MB (2048 tokens) and 268 MB (8192 tokens) of cache read per token, that is a read speed of about 19.4 and 18.3 GB/s, against 6.7 and 7.2 GB/s for the old code (all calculated). These counts use the starting context length. During the 128 generated tokens the cache grows by 127 positions, so the true average is a little higher (about 3 percent at 2048 tokens and 0.8 percent at 8192). That would make the new-kernel speeds about 20.0 and 18.4 GB/s.

The step is still at about half the 37 GB/s of the weight steps. If it reached that speed, the calculated token speeds would be about 57 at 2048 tokens and 43 at 8192 tokens. We did not run the per-operation timer of Paper 3 on the new kernel, so this is a calculation from end-to-end speeds and assumes the other steps are unchanged.

### 5.4 Another model

We repeated the test with Llama 3.2 3B (Q4_K_M, 5 threads), which has 24 query heads and 8 stored heads, so 3 query heads share each stored head instead of 6. The method and program were the same, with an empty context and 2048 tokens (8192 tokens was not run because the model reads its prompt too slowly). The load of the whole machine was at most 12 percent. The results are in Table 2.

**Table 2. Llama 3.2 3B, tokens per second.** The columns mean the same as in Table 1.

| Context | Old code | New kernel | Change (95% interval) | Flash attention off |
|---|---|---|---|---|
| empty | 18.57 | 18.36 | -1.1% (-2.5% to +0.3%), not clear | 17.55 |
| 2048 tokens | 13.14 | 15.18 | +15.5% (+13.3% to +17.8%), clear | 14.86 |

The gain is not special to SmallThinker. At 2048 tokens the new kernel is 15.5 percent faster than the old code, about as much as turning flash attention off (13.1 percent). The new kernel is not clearly different from flash attention off (+2.1 percent). The interval (0.1 to 4.2 percent) is just above zero, but the launch ranges overlap, so it is not clear by our rule.

With the same calculation as in 5.3 (the empty-context time of the new kernel, 54.47 ms, as the base), the extra time per token at 2048 tokens fell from 21.6 ms to 11.4 ms. That is a cache read speed of 10.9 GB/s for the old code and 20.6 GB/s for the new kernel, so the new kernel reads the cache at about 20 GB/s in both models.

The attention step got 1.9 times faster in Llama against 2.9 times in SmallThinker, which fits the smaller sharing ratio. Attention is also a smaller part of Llama's time per token (28 percent of 76.1 ms with the old code, against 39 percent for SmallThinker), so the same kind of gain moves the total less. The two models also differ in other ways (dense or mixture of experts, Q4_K_M or Q4_0, 5 or 4 threads). We have not tested which of these matters more.

### 5.5 Does the model behave differently?

We measured how far the model's next-token probabilities move with KL divergence (0 means identical). The text was one common text of 12,288 tokens in 24 pieces of 512 tokens. We ran one token per batch, in one program, against a reference that is the old code with 8 threads. The two controls run the old code with 4 and 3 threads, which only changes the order in which partial sums are added.

We judged every change by one rule (`results/phase3_kl_controls.md`). A change is inside the noise level if its mean KL is not above the larger control mean plus two standard errors (0.00508) and its median is not above 1.5 times the larger control median (0.00187). We wrote this rule down after we had seen the results of all the rows it judges, except the final head rows. The flash-attention-off result was already known when we picked the two thresholds. So it is one yardstick applied the same way to every row, not a rule fixed before the data. Table 3 shows the results.

**Table 3. Answer shift on the common text.**

| Row | Mean KL | Median KL | Same top token | Verdict |
|---|---|---|---|---|
| old code, 4 threads (control) | 0.00454 | 0.00125 | 96.94% | control |
| old code, 3 threads (control) | 0.00465 | 0.00121 | 96.60% | control |
| new kernel, 8 threads | 0.00452 | 0.00122 | 97.01% | inside the noise level |
| new kernel, 4 threads | 0.00419 | 0.00120 | 96.96% | inside the noise level |
| flash attention off, 8 threads | 0.00526 | 0.00173 | 96.47% | at the edge (mean slightly above the limit) |

The new kernel moves the answers no more than a change of thread count does. That does not prove that nothing changed. The test cannot see a shift smaller than the noise, and the noise level rests on two controls. The old code gives the same answer every time for one thread count, so the noise is the effect of a harmless change in the order of the arithmetic, not random run-to-run noise. Its likely cause was not tested: SmallThinker picks 4 of 32 experts per token, so a tiny rounding difference can change a close choice.

This test also used contexts of at most 512 tokens, so the new kernel ran only for the later part of each piece. The speed results are at 2048 and 8192 tokens. For those lengths the only check of the kernel is the float64 test in 5.1.

Flash attention off is at the edge of the noise level. Its mean (0.00526) is slightly above our limit (0.00508), and it would be inside the limit with three standard errors instead of two (0.00530). So we cannot call it free, and we cannot call it clearly different either. That is a small correction to Paper 4, whose accuracy question was left open. The limit also ignores the uncertainty of the row being judged, and the standard errors are probably too small because neighbouring tokens in a piece are not independent.

### 5.6 Progress toward the goal

**Table 4. SmallThinker-4B-A0.6B against the goal of 40 to 50 or more tokens per second.** Papers 2 and 4 used the official binary. This paper's column is our own build with the new kernel.

| Context | Paper 2 | Paper 4 (flash attention off) | This paper (new kernel) |
|---|---|---|---|
| empty | 60.9 | 56.0 | 63.4 |
| 2048 tokens | 38.4 | 48.1 | 52.0 |
| 8192 tokens | about 18 | 29.2 | 32.8 |

Table 4 puts the three papers side by side. The numbers come from different runs and different machine conditions. Papers 2 and 4 did not record the machine load, so other programs may have been running, and Paper 5 was measured on a quiet machine. Table 4 also mixes the official build with our own build. So differences of a few percent between columns should not be read as results. The large gains at 2048 and 8192 tokens are inside the same-run comparison in Table 1.

Turning flash attention off had already brought SmallThinker inside the goal at 2048 tokens (48.1 in Paper 4, 47.4 in this run). The new kernel's 52.0 is above the top of the 40 to 50 range.

### 5.7 Other thread counts

All the speed results above use 4 threads. We repeated the old-against-new comparison at 2048 tokens with 5 and 6 threads, in a separate run with 4 launches per setting and the same rules. The comparisons were declared in `benchmarks/phase3/spec_kernel_threads.json` before the run, and the results are in `results/phase3_kernel_threads.md`.

The new kernel was clearly faster than the old code at all three thread counts. At 4 threads it was 35.5 percent faster (38.0 to 51.5 tokens per second), at 5 threads 32.7 percent (39.3 to 52.1) and at 6 threads 33.8 percent (37.6 to 50.3). We did not test whether the three gains differ from each other. One old-code launch with 4 threads (37.0 tokens per second) began with the machine 42 percent busy. Without it the 4-thread gain is 34.4 percent (interval +24.0 to +44.8 percent, still clear), so the gains are 33 to 34 percent.

The declared comparisons between thread counts were not clear. For the new kernel, 5 against 4 threads was +1.1 percent (interval -6.3 to +8.6 percent) and 6 against 4 was -2.3 percent (interval -9.6 to +5.0 percent). For the old code, 5 against 4 threads was +3.3 percent (interval -0.2 to +6.8 percent). We also compared the new kernel at 6 threads with 5 threads, a comparison that we did not declare and made afterwards. It is clear by our rule: 3.4 percent slower with 6 threads (interval -6.3 to -0.6 percent, the ranges do not overlap, exact p 0.029). With 4 launches per setting and a look made after the data we treat that as weak evidence that 5 threads may be slightly faster than 6 for the new kernel. The same undeclared comparison for the old code was not clear (-4.2 percent, interval -13.7 to +5.3 percent).

With the unmodified official binary, in a separate test (`results/phase3_st_threads.md`), 5 threads were 6 percent faster than 4 at 2048 tokens (clear) and not clearly different from 6. With an empty context 4 threads gave the highest speed (64.5 tokens per second), clearly above 3 and 6 threads and not clearly above 5. So the fastest thread count seems to depend on the context length for the official binary, but neither 4 nor 5 threads was clearly above every other count. For our own build's old code, 5 against 4 threads was not clear (+3.3 percent). For the new kernel we cannot tell 4 from 5 or 6 threads at 2048 tokens by the declared comparisons. This repeat covers one model and 2048 tokens only. It did not cover 8192 tokens.

## 6. Discussion

The new kernel does what the arithmetic in Section 2 suggested. When the 6 query heads of a group share one conversion of each cached row, the step gets much faster. The gain grows with the length of the context, because the cache read is the part that grows. We did not measure which of the five changes in Section 3 matters most. The switches for two of them exist (prefetch and the split of the cached tokens) and a run to separate them is specified (`benchmarks/phase3/spec_kernel_ablate.json`), but it has not been run.

The attention step is still only at about half the speed of the weight steps. Part of the gap may be the work that is still done once per cached token and head (the exponential on blocks, and the horizontal sums, which add up the lanes inside a vector register). Part may be the way the K and V rows of one stored head sit in memory next to the rows of the other stored head. Part may be the barrier and the merging of partial results. We have not separated them.

## 7. Limits

- The main result is for one model and one machine, at 4 threads. The comparison at 2048 tokens was repeated at 5 and 6 threads (5.7). The second model (5.4) was tested at 2048 tokens only.
- `llama-bench` feeds made-up tokens and does not run the sampling step. For a mixture-of-experts model, made-up tokens can change which experts are used, so real chat speed can differ (it can be a little lower).
- The kernel applies only to one-token generation with a 16-bit cache, at least 512 cache positions, at most 8 query heads per stored head, and no ALiBi (a position bias that some models add to the attention scores), soft-capping (a limit on the size of the scores) or bias tensors. The 512 is counted after the cache is padded to a multiple of 256, so in practice the kernel starts at about 257 positions in use. Everything else runs the old code. Checking several guessed tokens at once (speculative decoding) still uses the slow path.
- In `llama-server` with automatic parallel slots, the cache layout turns off the one-token path (Paper 4). The new kernel sits inside that path, so it would not run there either. This is the main practical limit for chat use, and we have not tested a way around it.
- The answer test used contexts of at most 512 tokens (5.5). Its noise level rests on two controls and its cause was not tested.
- It depends on two details of the old code that merges partial results, so a future change there would need the patch to be revisited.
- Every thread scans the mask from both ends to find the cached positions in use. This extra work is included in the speed numbers.
- Block 1 was slower than later blocks in both speed runs. For SmallThinker the average ratio of a launch to the mean of its setting rose from 0.990 in block 1 to 1.015 in block 4. The blocked order spreads this across settings, but it widens the spread, and one warm-up launch may be too short.
- The results come from our own patch of one llama.cpp build. We have not offered it to the llama.cpp project.

What we cannot say yet:

- Which of the five changes matters most.
- That the new kernel speeds up chat in `llama-server`.
- That the answers stay inside the noise level at contexts above 512 tokens, or that the noise level itself is well measured.
- Why the attention step is still at half the speed of the weight steps.
- That the gain holds on other machines, at 8192 tokens with other thread counts, or with real text.

## 8. What to do next

1. Extend the kernel to checks of several tokens at once, so that speculative decoding does not fall back to the slow path.
2. Find out why the step reaches only half the weight-step speed.
3. Try the same idea on models with a larger sharing ratio and on a quantized cache.
4. Fix the answer-shift rule before the next run, add more controls (2, 5, 6 and 7 threads) and a paired comparison per token, and test a longer context.
5. Decide with the project owner whether and how to offer the patch to llama.cpp.

## 9. Conclusion

Our own attention kernel for one-token generation makes SmallThinker-4B-A0.6B 34 percent faster at 2048 tokens of context and 73 percent faster at 8192 tokens than the same program's old code, on a quiet Ryzen 7 5700G. It is 1.29 and 1.53 times as fast as the unmodified official build. With an empty context it did not change the speed clearly. It passed every correctness test we ran. At 2048 tokens the model now writes 52 tokens per second, which reaches our goal of 40 to 50 or more (turning flash attention off had already reached it), and at 8192 tokens 33.

The kernel did not raise the empty-context speed of about 63 tokens per second, and no attention kernel can. The empty-context speed is an upper bound for every context length by construction, because a longer context only adds attention work. By our calculation the empty-context step already reads memory at about 35 GB/s (about 551 MB per token in 15.77 ms). That is close to the 34 GB/s that our memory test gave with 4 threads. So getting past it probably needs fewer bytes read per generated token, either with smaller weights or by checking several tokens per weight read, as speculative decoding does. This is reasoning, not a measurement.

## References

1. Paper 2: Speed, memory use, and accuracy of eight small language models on a Ryzen 7 5700G.
2. Paper 3: Where does the time go when a language model reads a long context?
3. Paper 4: A setting that speeds up long context on a CPU: turning flash attention off.
4. llama.cpp, release b13024, https://github.com/ggml-org/llama.cpp (`ggml/src/ggml-cpu/ops.cpp`, function `ggml_compute_forward_flash_attn_ext_f16`).
5. ik_llama.cpp, pull request 332, https://github.com/ikawrakow/ik_llama.cpp/pull/332 (a token-generation speed-up for grouped-query attention models; not checked by us).
6. ik_llama.cpp, pull request 899, https://github.com/ikawrakow/ik_llama.cpp/pull/899 (a speed-up for models with a high sharing ratio; not checked by us).
7. llama.cpp, pull request 13319, https://github.com/ggml-org/llama.cpp/pull/13319 (a loop reordering for grouped-query attention, open when we last looked; not checked by us).
8. `results/phase3_kernel_speed.md`, `results/phase3_kernel_st.md`, `results/phase3_kernel_correctness.md`, `results/phase3_kl_controls.md`, `results/phase3_pc_noise.md`.
