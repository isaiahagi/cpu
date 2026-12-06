# Where Does the Time Go When a Language Model Reads a Long Context? Per-Operation Timing on a CPU

Project: Crack the CPU
Hardware: AMD Ryzen 7 5700G, 16 GB DDR4-3200, CPU only
Software: llama.cpp release b13024 (official build) and our own build of the same version
Date: December 2026

## Abstract

Small language models slow down when the text they are reading gets longer. We measured this on a mixture-of-experts model called SmallThinker-4B-A0.6B. With an empty context it writes about 61 tokens per second. With 2048 tokens of earlier text it writes about 38, and with 8192 tokens it writes about 18. We wanted to know which part of the work takes the extra time. We added a small timer to our own build of llama.cpp that records how long each kind of operation takes. Before using it, we checked that our build runs at about the same speed as the official build. With the default settings, almost all of the extra time (86 to 99 percent in the three models we profiled) was in one operation, called flash attention. By our count, that operation read stored data at only about 7 to 8 GB per second, while the steps that read the model weights ran at 33 to 38 GB per second. Waiting between operations was tiny. Our timer cannot see waiting inside flash attention, so we did not measure how evenly its work is shared between threads. When we switched flash attention off, SmallThinker's extra time at 2048 tokens of context dropped from about 10 ms to about 4 ms per token. We then ran a second test with the official build, with flash attention on and off in a random order, 4 launches each. At 8192 tokens, turning it off raised SmallThinker from 17.9 to 25.6 tokens per second (the ranges did not overlap, and the 95 percent interval of the gain is about 19 to 66 percent). The launch order was random but not blocked, so the size of the gain is uncertain. At 2048 tokens the result was unclear, because the launches were noisy. At an empty context, turning it off looked slower, but that was less clear. So we think the flash attention code for single-token decoding on this CPU is a good place to look for a speedup, but only the 8192 token result is clear so far.

## 1. Introduction

Our goal is to run a small language model at 40 to 50 tokens per second on an ordinary desktop CPU. In an earlier paper we showed that memory speed sets a limit when the model has to read all of its weights for every token. We also measured one model, SmallThinker, that gets around this by using only a small part of its weights for each token. At an empty context it passed 60 tokens per second on our computer.

An empty context is not how people use a model. They paste in documents and have long chats. We wanted to know what happens to the speed as the context grows, and why.

We had a guess from simple math. When the model writes a token it also has to read the stored keys and values of all earlier tokens. This stored data is called the KV cache. We worked out how much data that is and how long it should take to read at our measured memory speed. For SmallThinker at 2048 tokens the KV cache is about 67 MB. Reading 67 MB at 41.7 GB/s should take about 1.6 ms. But the measured extra time was about 9.6 ms, six times more. So reading the KV cache cannot be the whole story.

This paper tries to find out what the extra time is.

## 2. Background

### 2.1 Tokens, context, and attention

A model writes text one token at a time. For each new token it looks back at the earlier tokens. This step is called attention. The longer the context, the more earlier tokens it has to look at.

### 2.2 Flash attention

Attention has several small steps: multiply the new token's query by all stored keys, turn the scores into weights (softmax), and then mix the stored values. Flash attention is a way to do all of these steps in one combined operation. On graphics cards it is usually faster. llama.cpp also has a CPU version. In our tests llama.cpp used flash attention by default on the CPU. You can turn it off with the setting `-fa 0`. When it is off, attention runs as separate steps that llama.cpp calls KQ, soft max, and KQV.

### 2.3 The models

We profiled three models. All of them are stored with about 4 to 5 bits per weight.

| Model | Kind | Layers that use full attention | KV cache per token |
|---|---|---|---|
| SmallThinker-4B-A0.6B | mixture of experts | 32 of 32 | 32.8 KB |
| Llama-3.2-3B-Instruct | ordinary dense | 28 of 28 | 114.7 KB |
| Qwen3.5-2B | dense, mixed layers | 6 of 24 | 12.3 KB |

Qwen3.5-2B has only one full attention layer in every four. The others use a different kind of layer that does not grow with context.

## 3. Methods

### 3.1 Speed tests

We used the llama-bench program from llama.cpp. Each test measures how many tokens per second the model writes for 128 tokens after a context of a chosen length. We ran 5 repeats for the main speed tests, with one context length for each call. We learned that putting two context lengths in one call gave noisy and lower numbers for the first one, so we do not do that. We used 4 threads for SmallThinker and Qwen3.5-2B and 5 threads for Llama-3.2-3B, because those were their best thread counts in an earlier test.

### 3.2 The timer

The official release has no tool for timing each operation on the CPU. So we built our own copy of llama.cpp b13024 from source and added a small patch. The patch is only added lines. It records, for every thread, how long each kind of operation takes, how long the thread then waits at the barrier for the other threads, and how many bytes the big multiplications read. It only turns on when we set an environment variable. The first pass through the model in every launch is skipped, because it includes slow first-time memory loading. The timer counts waiting at the barrier after an operation as waiting. Any waiting inside an operation is counted as compute.

Operations are grouped by type. Weight multiplications are split into attention weights, feed-forward weights, the output layer, and other. Flash attention is its own group. The wall time of a group is its compute time plus its wait time, averaged over threads.

We built the program with the Microsoft C compiler. The official release uses a different compiler and a different threading library. That could change speeds, so we tested this first (Section 4).

### 3.3 Rules we set before looking

We wrote down how we would decide what the data means before we looked at it:

- We call attention the main cause if the attention operations account for at least 70 percent of the added time in at least three launches, and they read memory at less than half the speed of the weight multiplications.
- We only call something an optimization opportunity if its time is larger than the speed of its own data would explain, by more than the launch to launch variation, and we can point to the operation that causes it.
- If the profile or the speed check fails, we say so and do not claim anything about attention.

## 4. Check that our build matches the official build

We compared four programs on the same tests: the official build, our build with no changes, our build with the timer code present but turned off, and our build with the timer on. Each combination was run 5 times in a random order. The number is the median of the launch averages, in tokens per second.

| Test | Official | Our build | Ratio | Timer off | Timer on | Timer on / off |
|---|---|---|---|---|---|---|
| SmallThinker, empty context | 63.30 | 61.56 | 0.972 | 61.07 | 60.50 | 0.991 |
| SmallThinker, 2048 tokens | 38.82 | 37.28 | 0.961 | 38.34 | 36.88 | 0.962 |
| Llama-3.2-3B, empty context | 17.65 | 17.89 | 1.013 | 17.86 | 18.16 | 1.017 |

Our rule was that our build had to be within 5 percent of the official build. All three tests passed. The timer cost us up to about 4 percent in one test. The launch to launch spread (the coefficient of variation) was between 0.4 and 6.6 percent, so a difference of a few percent is hard to tell from noise. Our target had been under 1 percent, and these tests do not prove we met it.

The official SmallThinker number at an empty context here (63.3) is a little higher than the number in our earlier speed test (60.9). The ranges of the two do not overlap, so something changed between the two tests, such as heat or background work. We did not find out what. Our own build passed the 5 percent rule on the median, but with this much spread, small differences should not be trusted.

## 5. Results

### 5.1 The speed drop with context

These are from the official build, 4 threads, 5 repeats.

| Context | Tokens per second (mean) |
|---|---|
| 0 | 60.9 |
| 2048 | 38.4 |
| 8192 | 18.2 (median 18.8, SD 1.0) |

The drop is 37 percent at 2048 tokens and 70 percent at 8192 tokens. The speed at 8192 is far below our goal of 40 to 50 tokens per second. Processing 512 new prompt tokens after an 8192 token context ran at about 80 tokens per second.

### 5.2 Where the time goes (flash attention on)

Milliseconds per token for each group of operations. Each number is the mean of 3 launches. "Weights" means the multiplications that read the model weights.

SmallThinker-4B-A0.6B, 4 threads:

| Operation | Empty context | 2048 tokens | 8192 tokens |
|---|---|---|---|
| Flash attention | 0.36 | 10.02 | 40.88 |
| Expert weights (MUL_MAT_ID) | 6.71 | 6.76 | 6.97 |
| Output layer weights | 5.13 | 5.19 | 5.22 |
| Attention weights | 2.69 | 2.90 | 2.73 |
| Everything else | 0.9 | 0.9 | 1.1 |
| Total per token | 15.77 | 25.78 | 56.88 |

Between an empty context and 8192 tokens the total grew by 41.1 ms. Flash attention grew by 40.5 ms. That is 99 percent of the growth. The weight multiplications stayed almost the same, within about 0.3 ms.

The same pattern showed up in the other two models.

| Model | Added ms per token | Added by flash attention | Share |
|---|---|---|---|
| SmallThinker, 0 to 8192 | 41.1 | 40.5 | 99 percent |
| Llama-3.2-3B, 0 to 2048 | 34.7 | 31.9 | 92 percent |
| Qwen3.5-2B, 0 to 2048 | 3.6 | 3.1 | 86 percent |

### 5.3 How fast each operation reads memory

We divided the bytes each operation reads by the time it took. For flash attention this is an effective rate: the bytes of the stored keys and values, counted once, divided by the time. It is not a measurement of memory traffic. The timer counts the cache at its padded length (rounded up to a multiple of 256), and the kernel skips the padded spots. So the flash attention rates here are a little too high (about 2 percent at 8192 tokens and 6 to 11 percent at 2048). Also, SmallThinker has 12 query heads sharing 2 key and value heads, so each stored row is used 6 times. Some of those reads may come from the processor cache, but we did not measure this.

| Model | Weight multiplications | Flash attention at the long context |
|---|---|---|
| SmallThinker (8192) | 36 to 37 GB/s | 6.8 GB/s |
| Llama-3.2-3B (2048) | 35 to 37 GB/s | 8.1 GB/s |
| Qwen3.5-2B (2048) | 33 to 37 GB/s | 8.7 GB/s |

The best memory speed we measured on this computer was about 41.7 GB/s. The weight multiplications run close to that. Flash attention runs at less than a quarter of it.

By our own rule in Section 3.3, attention is the main cause. It accounts for more than 70 percent of the added time in all three models, and it reads memory at less than half the speed of the weight steps.

### 5.4 Waiting between operations

Threads wait for each other at a barrier after every operation. The wait we measured after flash attention was 0.02 ms per token in SmallThinker and 0.03 ms in Llama-3.2-3B, and the gap between the busiest and least busy thread was 0.00 to 0.01 ms. This only covers the wait after the operation. In the context lengths we tested, flash attention splits the stored data between threads and has its own barrier inside the operation, before it merges the pieces. Our timer counts time spent waiting there as compute. The last thread also holds the padded, unused positions, so it has less work. So this section does not show that the threads share the work evenly. We did not measure that.

### 5.5 What happens when flash attention is off

We ran SmallThinker with `-fa 0` and the same timer. Milliseconds per token:

| Operation | Empty context | 2048 tokens | Memory speed at 2048 |
|---|---|---|---|
| KQ (keys) | 0.33 | 2.37 | 16.0 GB/s |
| KQV (values) | 0.25 | 1.97 | 19.2 GB/s |
| Soft max | 0.18 | 0.92 | not counted |
| All three together | 0.76 | 5.26 | |
| Total per token | 16.37 | 20.81 | |

With flash attention on, the attention part at 2048 tokens took 10.02 ms. With it off, the three separate parts together took 5.26 ms, about half as much. The whole token took 21.1 ms instead of 26.0 ms in the speed measurement of the same runs, which is about 47.5 tokens per second instead of 38.4. At an empty context, turning it off was about 4 percent slower (16.6 ms against 16.0 ms).

### 5.6 A second test with the official build

The profile runs above used our own build. To check the result, we ran the official llama.cpp build with flash attention on (the default) and off (`-fa 0`). We started each setting as a separate program 4 times, in one random order. The order was not blocked, so heat and background work may not have hit both settings equally. Each launch took the mean of 3 repeats. Tokens per second:

| Model and context | Flash attention on | Flash attention off | Change when off |
|---|---|---|---|
| SmallThinker, empty | 59.7 (SD 5.4) | 51.3 (SD 4.0) | 14 percent slower |
| SmallThinker, 2048 | 37.0 (SD 2.5) | 39.5 (SD 12.2) | 7 percent faster |
| SmallThinker, 8192 | 17.9 (SD 2.3) | 25.6 (SD 2.6) | 43 percent faster (95 percent interval about 19 to 66) |
| Llama-3.2-3B, 2048 | 9.7 (SD 3.4) | 12.2 (SD 1.5) | 27 percent faster |

Only the 8192 token result is clear. The 4 launches with flash attention off were all faster than the 4 launches with it on. The size of the gain is uncertain, because the interval is wide and the order was not blocked. The empty context result (14 percent slower) depends on how each launch is summarized. The ranges overlap with the mean of the 3 repeats and do not overlap with the median. So we call it a hint. The other results have overlapping ranges. At 2048 tokens, one SmallThinker launch with flash attention off ran at only 21.6 tokens per second, and one Llama launch with it on ran at 4.8, so something disturbed those launches. We were also using the computer for light work during this test, which we should not have done. These runs were also noisier than our earlier ones (SD up to 12 tokens per second), and the Llama on-setting ran slower than in our earlier tests (9.7 against 11.4). Because of this, we do not trust the 2048 token numbers. We repeated the test with a blocked order and nothing else heavy running, and report it in Paper 4. There, flash attention off was 20 percent faster at 2048 tokens and 56 percent faster at 8192 tokens.

An earlier sweep gave a similar picture (at 8192 tokens, 24.3 against 16.9 tokens per second), but it ran just after a long heavy test and its empty-context number was too low (48.9 tokens per second). We do not use its numbers.

## 6. Discussion

**What we can say.** In these runs, nearly all of the slowdown from longer context is in the attention step. The weight multiplications and the waiting between operations are not the cause. We did not measure how evenly the threads share the work inside flash attention. With flash attention on, the attention step reads stored data at about a fifth of the effective speed of the weight steps.

**What we cannot say yet.** We do not know why the flash attention code is slow. It could be the cost of converting stored 16-bit numbers, the way the code splits the work for a single query token, or something about how memory is laid out. Our timer only tells us which operation is slow and how fast it reads. It does not tell us about the cache or the memory controller. For that we would need hardware counters, which we do not have set up.

**Possible speedup.** In our own build, the unfused path was about twice as fast as flash attention for the attention part at 2048 tokens. In the official build at 8192 tokens, turning flash attention off gave SmallThinker about 43 percent more tokens per second. That is a setting change in llama.cpp. At an empty context it costs speed, so it would only help for longer contexts, and the 2048 token case is still unclear. A better flash attention kernel for single-token decoding might do even better than both. We have not written or tested any such kernel.

## 7. Limits

- We tested three models and mostly one thread count each.
- The flash attention off comparison used 3 launches per setting in our build and 4 in the official build. The official build test was noisy, and we were using the computer during it. Only the 8192 token result is clear.
- We did not profile flash attention off at 8192 tokens with the timer.
- Our build uses a different compiler than the official build, and the timer cost us up to 4 percent in one test.
- All tests used llama-bench, which feeds made-up tokens. Real text might change which experts a mixture-of-experts model picks.
- Everything was run on one computer with Windows 11.

## 8. Conclusion

When SmallThinker reads a longer context, the added time is almost all in the flash attention step, and that step reads memory much more slowly than the weight multiplications. Turning flash attention off made the attention part about twice as fast at 2048 tokens in our build. In the official build it raised SmallThinker from 17.9 to 25.6 tokens per second at 8192 tokens, but the 2048 token result was too noisy to call. This is our first lead on how to keep the speed up for longer contexts. The next steps are to repeat the on and off test with nothing else running, to try more models, and to find out why the flash attention code is slow. After that we can test whether a different kernel can keep the speed near 40 tokens per second at 2048 tokens and beyond.

## References

1. llama.cpp, release b13024. https://github.com/ggml-org/llama.cpp
2. Our timing patch: patches/ggml-cpu-opprof.patch in this repository.
3. Paper 1 in this series, "Why Small AI Models Are Slow on Ordinary CPUs".
4. SmallThinker paper. arXiv:2507.20984.
