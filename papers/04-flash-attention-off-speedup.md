# A Setting That Speeds Up Long Context on a CPU: Turning Flash Attention Off

Project: Crack the CPU
Hardware studied: AMD Ryzen 7 5700G, 16 GB DDR4-3200 memory, no graphics card used
Date: December 2026

## Abstract

In Paper 3 we found that almost all of the slowdown from longer context was in one operation, called flash attention. In this paper we tested what happens when we turn it off, using a blocked and randomized test on the official llama.cpp build. SmallThinker-4B-A0.6B went from 40.0 to 48.1 tokens per second with 2048 tokens of earlier text (20 percent faster), and from 18.7 to 29.2 tokens per second with 8192 tokens (56 percent faster). With an empty context it got 7 percent slower, from 60.4 to 56.0. The gain is smaller for other models. It was 10 percent for Llama 3.2 3B and 4 percent for Qwen3.5 2B, with only 3 launches each. Storing the context with 8 bits instead of 16 did not change the speed at 2048 tokens (the 8192 result was too noisy to say). Adding more threads did not remove the extra time either. Accuracy is the open problem. On a small check (30 questions per test), flash attention off gave different answers than the default, far more than a repeat run with the default setting did. Scores on math and coding did not change. On instruction following, 4 questions went from right to wrong and none went the other way. That is not statistically clear (p = 0.125), but we cannot rule out a loss of 20 points or more, so we do not call this setting accuracy-free. We do not know why the flash attention code is slow on this processor. We report what the llama.cpp source code does, mark what is only a guess, and list the tests that would settle it. Turning flash attention off does not reach our goal at every length, but it brings SmallThinker into the 40 to 50 tokens per second range at 2048 tokens of context with no new code.

## 1. Introduction

Our goal is a small model that writes 40 to 50 tokens per second on an ordinary processor, at a context length people really use. Paper 2 showed that SmallThinker-4B-A0.6B is the fastest model we tested, at 61 tokens per second with an empty context. Paper 3 showed that it falls to about 38 at 2048 tokens and about 18 at 8192, and that nearly all of the added time is in flash attention.

Paper 3 ended with a lead. When we turned flash attention off, the attention part got faster. But that test was noisy, and parts of it were run while we used the computer for other things. This paper is the careful version of that test. A reviewer checked the design early in the run, and we restarted the test with the changes. The same reviewer then checked the results and the papers.

We ask these questions:

1. How much faster is SmallThinker with flash attention off, at an empty context, at 2048 tokens, and at 8192 tokens?
2. Does storing the context in 8 bits (a quantized KV cache) help?
3. Does the gain from turning flash attention off also show up in other models?
4. Do more threads remove the extra time?
5. Does turning flash attention off hurt the answers?
6. What does the source code tell us about why the default is slow?

## 2. Background

When a model writes one token, it must look back at all the earlier tokens. The model keeps the stored keys and values of earlier tokens in a block of memory called the KV cache. The step that looks back is called attention. Flash attention is a way to do the whole attention step as one combined operation. With flash attention off, llama.cpp does it as three smaller steps instead: multiply the query by the keys, turn the scores into weights (softmax), and multiply the weights by the values.

In the official llama.cpp release b13024 for this processor, flash attention is on by default. The program prints a line saying so, and we saw that line for the default setting in a short check run.

Paper 3 gave the following picture for SmallThinker. At an empty context a token takes about 16 ms. At 2048 tokens it takes about 26 ms, and at 8192 tokens about 57 ms. Almost all of the added time was in flash attention. One claim in Paper 3, that the threads share the work evenly, was not supported by its timer, and we have corrected that paper.

## 3. How we tested

### 3.1 The computer and the program

The computer was the same as before: a Ryzen 7 5700G with 16 GB of DDR4-3200, running Windows 11, with no graphics card. We used the official llama.cpp release b13024 and its `llama-bench` tool. The model was SmallThinker-4B-A0.6B in the Q4_0 format, and we used 4 threads unless we say otherwise. Each launch wrote 128 tokens and repeated this 3 times.

### 3.2 Settings

| Name | Flags | What it means |
|---|---|---|
| base | none | the default, flash attention on, 16-bit KV cache |
| fa0 | `-fa 0` | flash attention off |
| kvq8 | `-fa 1 -ctk q8_0 -ctv q8_0` | flash attention on, KV cache stored in 8 bits |

We tested three context depths: 0, 2048 and 8192 tokens. Depth means how many tokens the model had already read before it started writing.

### 3.3 Rules we set before looking at the results

An earlier version of this test had a flaw that a reviewer caught before the run finished. All launches were in one random order, and our earlier data showed that speed drifts over time. That order would have favored one setting. We stopped it and started again with these rules.

- **Blocked order.** The test has 4 blocks. Each block runs all 9 combinations (3 depths and 3 settings) once, in a new random order. A throwaway warm-up launch runs first in each block and is not counted.
- **One value per launch.** Each launch is a separate program run. We use the median of its 3 repeats as the value for that launch.
- **One main comparison, named in advance.** It was flash attention off against the default at 2048 tokens. Every other comparison is secondary.
- **What counts as clear.** We call a difference "clear" only if the 95 percent interval of the difference leaves out zero, and the ranges of the two settings do not overlap.
- **Small samples.** With 4 launches against 4, small effects are hard to judge unless the launches are tightly grouped. A result that is not clear does not mean there is no effect.
- **Proof of settings.** For every launch we saved the flags that the program reported, and we checked them against what we asked for. None were different.
- **A quiet computer.** Only one agent ran tests at a time. No other heavy work ran on the machine while a test was timing. Light file reading and small scripts did run at times.

The test ran from 06:00 to 06:34 and had 40 launches, including the 4 warm-ups. None failed.

## 4. Results

### 4.1 Turning flash attention off

**Table 1. SmallThinker, 4 threads, tokens per second. Mean of 4 launch medians, with the range of the launches.**

| Context | Default | Flash attention off | Quantized cache |
|---|---|---|---|
| 0 | 60.4 (59.2 to 61.5) | 56.0 (54.8 to 57.4) | 56.2 (52.8 to 58.7) |
| 2048 | 40.0 (39.5 to 40.6) | 48.1 (47.6 to 48.6) | 39.7 (39.4 to 40.2) |
| 8192 | 18.7 (16.3 to 21.0) | 29.2 (29.0 to 29.4) | 18.8 (18.5 to 19.1) |

**Table 2. Differences from the default.**

| Context | Setting | Change | 95 percent interval | Verdict |
|---|---|---|---|---|
| 2048 | flash attention off (main comparison) | +20.3 percent | +18.1 to +22.5 | clear |
| 8192 | flash attention off | +56.5 percent | +34.3 to +78.8 | clear |
| 0 | flash attention off | -7.3 percent | -10.8 to -3.8 | clear |
| 2048 | quantized cache | -0.7 percent | -2.7 to +1.3 | not clear |
| 8192 | quantized cache | +0.9 percent | -21.3 to +23.1 | not clear |
| 0 | quantized cache | -7.0 percent | -14.2 to +0.1 | not clear |

What we see:

- **At 2048 tokens, flash attention off is about 20 percent faster.** All four launches with it off were faster than all four with it on. The launches are tightly grouped (SD about 0.5 tokens per second), so this is a solid result.
- **At 8192 tokens it is about 56 percent faster.** The default setting ran at two levels here: about 21 tokens per second in blocks 1 and 2, and about 16.4 in blocks 3 and 4, with the repeats agreeing inside each launch. We do not know why. The runs with flash attention off stayed steady. So the gain was about 40 percent in two blocks and about 77 percent in the other two. The size of the gain is less certain than at 2048, but the direction is clear. One guess, which we did not test, is that the default path gives each thread a fixed share and waits for all of them, so one slow thread slows the whole step. Pinning threads to cores would test it.
- **At an empty context it is about 7 percent slower.** So the best setting depends on the context length. We did not measure where the two cross. It is somewhere between 0 and 2048 tokens.
- **The earlier test in Paper 3 got the same direction but different sizes** (+43 percent at 8192, and an unclear result at 2048). That test was noisy and not blocked, so we trust the numbers in this paper more.

In time per token, the added time at 2048 tokens (compared with an empty context) was 8.4 ms with the default and 2.9 ms with flash attention off. At 8192 tokens it was 37.1 ms and 16.4 ms. These come from the means in Table 1, so they are rough.

### 4.2 The quantized cache did not help

Storing the keys and values in 8 bits did not change the speed at 2048 or 8192 tokens. At 2048 tokens the difference was under 1 percent, and the interval (-2.7 to +1.3 percent) rules out a change of more than about 3 percent. At 8192 tokens the interval was -21 to +23 percent, so that test cannot tell. At an empty context it looked about 7 percent slower, but that was not clear. At 8192 tokens each launch also took about 3.4 minutes, while the default took about 1.4 minutes. The time is mostly spent reading the 8192 tokens of prompt before each repeat, and the source code shows that a quantized cache cannot use the faster prompt path. A quantized cache also turns off the code path that splits the cache between threads during decoding, and it adds work to unpack the 8-bit numbers. So this test changed several things at once, and a result of "no change" does not mean that fewer bytes never help. This was a speed test only, with made-up tokens. We did not check accuracy.

### 4.3 Other models

We ran the same kind of test on two other models at 2048 tokens: 3 blocks, a warm-up in each, and default against flash attention off.

| Model | Threads | Default | Flash attention off | Change | 95 percent interval |
|---|---|---|---|---|---|
| Llama 3.2 3B (Q4_K_M) | 5 | 13.15 | 14.50 | +10.3 percent | +8.2 to +12.3 |
| Qwen3.5 2B (Q4_K_M) | 4 | 23.34 | 24.25 | +3.9 percent | +1.6 to +6.2 |

The ranges did not overlap for either model. But each has only 3 launches against 3, and the smallest possible exact p value is 0.1. So we call these small gains that are probably real. The Qwen3.5 gain is small enough that we would not rely on it.

The Llama default speed here (13.15) is different from the Llama speeds in other tests in this project (11.4 in Paper 2's 2048 test, 9.7 in Paper 3's noisy test). That is another reminder that speeds move between launches and sessions.

The gain is much bigger for SmallThinker than for the other two. We do not know why. The Qwen3.5 models use full attention in only every fourth layer (we read this in the model file header), which fits their small gain. But Llama 3.2 3B uses full attention in every layer. In Paper 3, flash attention was about the same share of its token time (about 37 percent at 2048, against 39 percent for SmallThinker). Yet its gain was only half as big. So the share of time spent in attention does not explain the gain. The cause is open.

### 4.4 More threads did not remove the extra time

We ran the default setting at 2, 4, 6 and 8 threads at 2048 tokens, and at an empty context, in 3 blocks. We also ran 4 and 8 threads at 8192 tokens.

| Threads | Tokens per second at 2048 | Tokens per second at 0 | Added ms per token at 2048 | Added ms times threads |
|---|---|---|---|---|
| 2 | 31.0 | 49.6 | 12.1 | 24 |
| 4 | 40.1 | 60.0 | 8.3 | 33 |
| 6 | 40.7 | 56.8 | 6.9 | 42 |
| 8 | 38.8 | 53.8 | 7.2 | 57 |

At 8192 tokens, 4 threads gave 18.1 and 8 threads gave 18.7.

The added time dropped by about 30 percent from 2 to 4 threads and by another 17 percent from 4 to 6 threads, then was flat from 6 to 8. It did not fall in proportion to the number of threads. So the extra time is not a simple job that more threads can split up.

This test cannot tell us the cause. A reviewer pointed out two reasons. First, in the split-cache code each thread gets a share of the cache, so a limit on how fast each thread can fetch data would also fall with more threads. Second, the share of cache per thread is bigger at 2 threads than at 4, and it may not fit in the small fast cache next to each core at 2 threads. So the step from 2 to 4 threads changes the cache fit as well as the thread count. We also did not pin threads to cores, and the processor clock changes with the thread count. With only 3 blocks, small differences cannot be judged. At an empty context, 8 threads was also slower than 4 (53.8 against 60.0), as in Paper 2.

### 4.5 Does it hurt the answers?

Turning flash attention off should give the same answers up to small rounding differences, because it is another way to compute the same thing. But the goal says no loss of intelligence, so we checked. We ran the same 30 questions per test as in Paper 2 with the server flag `-fa off`, and compared with the default run on the same questions.

**Table 4. SmallThinker, first 30 questions of each test. Correct answers with the default and with flash attention off.**

| Test | Default | Flash attention off | Only default right | Only flash attention off right | Exact paired p | Same text as default |
|---|---|---|---|---|---|---|
| GSM8K (math) | 23 | 22 | 2 | 1 | 1.0 | 11 of 30 |
| HumanEval (coding) | 30 | 30 | 0 | 0 | 1.0 | 23 of 30 |
| IFEval (instructions, strict) | 25 | 21 | 4 | 0 | 0.125 | 6 of 30 |

On IFEval with the loose rule the scores were 26 and 23.

To see how much the answers change from run to run with the same settings, we also ran the default setting a second time as a control. It scored 23, 30 and 25 (26 with the loose rule on IFEval), the same as the first default run. Its answers matched the first run word for word on 24, 30 and 27 of 30 questions. So repeats with the same settings are almost the same. The lower counts for flash attention off (11, 23 and 6 of 30) mean that its answers really do differ in wording. That is expected, because it adds the numbers up in a different order. Differences in the wording did not show up as clear differences in the score.

What we can say: on math and coding the scores did not change. On IFEval the default got 4 questions right that flash attention off got wrong, and flash attention off got none right that the default missed. Over all three tests, answers went from right to wrong 6 times and from wrong to right once. With 30 questions this is not significant (p = 0.125 for IFEval), but it is the result to watch. A loss of 20 points or more on instruction following cannot be ruled out. GSM8K answers were also a little longer with flash attention off (220 tokens on average against 197). We could not see a flash attention line in the server log, so we know the setting only from the command we gave. A bigger test is needed before we say that flash attention off keeps the accuracy.

### 4.6 Progress toward the goal

Our goal is 40 to 50 tokens per second at realistic context lengths. At 2048 tokens, SmallThinker with flash attention off wrote 48.1 tokens per second in this test. That is in the middle of the target range. The default was already at 40.0, the bottom of it. At 8192 tokens it wrote 29.2, which is not. At an empty context it still writes 56, so a single setting is not best at every length. Before this test we made a rough calculation (it is not in the earlier papers). If attention could read its data as fast as the weight steps do, SmallThinker would reach about 50 to 54 tokens per second at 2048 tokens and about 40 to 42 at 8192. This is a calculation, not a measurement. Turning flash attention off got about 90 percent of it at 2048 and about 70 percent at 8192. So there may be a little room left at 2048 and more at 8192.

## 5. What the source code says

We read the llama.cpp b13024 source code (`ggml/src/ggml-cpu/ops.cpp`) with the help of a research agent and a reviewer, and the reviewer checked the line numbers. We separate what we read from what we guess.

**Read in the source (checked):**

- The default for this processor is flash attention on. The program only turns it off by itself if the operation would land on a different device than its layer, and with a CPU-only run it does not.
- For a single new token, the code has a path that splits the cache between threads. Each thread takes one block of earlier positions, loops over all the query heads, and the pieces are merged after a wait point inside the operation. The conditions are: one query, 16-bit or 32-bit keys and values, and at least 512 cache positions (counted after padding the cache to a multiple of 256). `llama-bench` uses this path. `llama-server` with automatic parallel slots uses a different cache layout that turns this path off.
- With a quantized cache this path is off. Each thread then takes whole heads, and the query is also converted to 8 bits, and every value row is unpacked to full numbers for every head that uses it.
- In the inner loop, each step handles one cache position for one head. It does a dot product, a sum, an exponential, and a multiply-add. SmallThinker has 12 query heads that share 2 key and value heads. So each stored row is used 6 times, once for each query head, and the code does not share the loaded data between those heads.

**Guesses (not tested):**

- The code might be limited by this chain of steps per position, not by the memory. Per position and per head, the cost was about 49 ns at 2048 tokens and 52 ns at 8192 tokens (per thread, calculated from the timer build in Paper 3), which is nearly flat. A flat cost per position fits a limit in the steps, but it also fits a limit in how fast each thread can fetch from memory, because the cache is much bigger than the processor caches at both lengths.
- Llama 3.2 3B costs about 2.3 times more per head and position than SmallThinker. That does not fit a simple "instruction chain" story, so the cause is still open.

We also found a mistake of our own in Paper 3. Our timer counts waiting inside flash attention as work. So it cannot show whether the threads share the work evenly. We corrected Paper 3.

## 6. Discussion

**What we can say.**

- With the official llama.cpp build and no code changes, turning flash attention off made SmallThinker faster once there was context: about 20 percent at 2048 tokens and about 56 percent at 8192 tokens (clear in a blocked test). It was about 7 percent slower with an empty context.
- The gain is smaller for Llama 3.2 3B (about 10 percent) and Qwen3.5 2B (about 4 percent), with less certainty.
- A quantized cache did not change the speed at 2048 tokens. The 8192 test could not tell.
- More threads did not remove the extra time.

**What we cannot say yet.**

- We do not know why the flash attention kernel is slow on this processor. The thread test and the source reading rule out a few simple stories, but the cause is open.
- We do not know the exact context length where the two settings cross.
- We do not know if the gain holds with real text. `llama-bench` feeds made-up tokens.
- We do not know if the gain holds in `llama-server`, which uses a different cache layout.
- Our accuracy check is small.

**A practical note.** If someone wants more speed from a model like SmallThinker at long context, flash attention off is a setting they can try today, with `-fa 0` (or `-fa off` in the server). They should compare with their own prompts, because the gain depends on the model and the context length, and at an empty context it is slower.

## 7. Limits

- We tested one computer, one release of llama.cpp (b13024), and mostly one model.
- The main test has 4 launches per setting. Small effects are hard to judge, and the results for other models rest on 3 launches each.
- The 8192 default results are noisy (16.3 to 21.0 tokens per second). The two launches in the early blocks ran near 21, and the two in the last blocks ran near 16.4. We do not know why. The runs with flash attention off stayed between 29.0 and 29.4 in all four blocks. The gain at 8192 could be larger or smaller than 56 percent, but its direction does not depend on this.
- `llama-bench` uses made-up tokens. Real text might change which experts the model picks.
- The accuracy check has 30 questions per test and cannot rule out a loss of several points.
- We did not pin threads to cores. The processor clock changes with the number of threads.
- Some of what we know about the source code comes from reading, not from running experiments on it. The cause of the slow kernel is not found.
- The quantized cache test mixed three changes at once.
- Web sources on other work (other llama.cpp changes, published numbers about quantized caches) were not checked against the live pages, so we do not quote them here.

## 8. What to do next

1. **Find the cause with a small direct test.** Use the llama.cpp `test-backend-ops` tool to time only the flash attention operation. Vary the cache length (so it fits in cache, then in the larger cache, then only in memory), and vary how many query heads share one key and value head. That would show if the limit is in the steps, in the memory, or in the cache.
2. **Test at more context lengths** between 0 and 2048 to find where flash attention off starts to win, and between 2048 and 8192.
3. **Test the server.** Repeat the main comparison with `llama-server` and one slot, and with several slots.
4. **Try real text and a bigger accuracy check.** Run the full test sets, with the setting on and off, and use real prompts for the speed test.
5. **Only then think about changing the code.** A better kernel for single-token decoding might beat both settings, but we will not build one until the cause is measured.

## 9. Conclusion

Turning flash attention off made SmallThinker 20 percent faster at 2048 tokens and 56 percent faster at 8192 tokens in a blocked test with the official build, and 7 percent slower at an empty context. This moves the model to 48 tokens per second at 2048 tokens, which is inside our 40 to 50 target. The gain is smaller for the other two models we tried. A quantized cache and more threads did not help. We do not yet know why the default flash attention is slow, and we do not claim that we do. The next step is a direct test of the flash attention operation on its own.

## References

1. llama.cpp, release b13024. https://github.com/ggml-org/llama.cpp
2. Papers 1, 2 and 3 of this project, in the `papers` folder.
3. SmallThinker paper. arXiv:2507.20984.
4. Test scripts and raw launch data: `benchmarks/phase2` and `results` in this repository (files starting with `phase2`).
