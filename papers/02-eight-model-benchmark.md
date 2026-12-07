# Speed, Memory Use, and Accuracy of Eight Small Language Models on a Ryzen 7 5700G

Project: Crack the CPU
Hardware studied: AMD Ryzen 7 5700G, 16 GB DDR4-3200 memory, no graphics card used
Date: December 2026

## Abstract

We tested eight small language models, each 0.5 to 2.7 GB in size, on one desktop processor with no graphics card. For each model we measured how fast it writes text, how much memory it uses, and how well it does on math, coding, and instruction following. One model was much faster than the rest. SmallThinker-4B-A0.6B wrote 61 tokens per second with an empty context, which is 4 to 7 times faster than the normal 3 to 4 billion weight models. It does this by using only about 0.6 billion of its 4 billion weights for each token. Two ternary models (Bonsai-2 2B and 4B) were about twice as fast as same-shaped 4-bit models. But the 2B one reached only 61 percent of the memory speed we measured, while its 4-bit twin reached 75 percent. Part of that gap comes from the thread count (the ternary model needed 8 threads), and we do not know what limits it. Most models got slower when we gave them 2048 tokens of earlier text. The drop ranged from 5 percent to 37 percent. SmallThinker and BitNet had the biggest drops, and we cannot tell them apart. The accuracy tests are small (30 questions per test), so we can only say which models are clearly good or clearly bad. One model, the community BitNet file, produced nonsense and scored almost zero. We do not know why.

## 1. Introduction

Our project goal is to find a way to run a 2 to 4 GB language model at 40 to 50 tokens per second on an ordinary processor. In Paper 1 we showed that the memory of our test computer can send about 38 to 42 GB/s to the processor, and that this limits how fast a model can run. Before we try to beat that limit, we need to know where today's models stand.

This paper is that starting point. We picked eight models of different kinds, ran them all under the same conditions, and recorded the results. We did not train anything, and we did not change any inference code for these tests. We used the normal release of llama.cpp.

We want to answer these questions:

1. How fast does each model write text, with an empty context and with a longer one?
2. How much memory does each model use?
3. How close does each model get to the memory speed limit from Paper 1?
4. How well does each model do on math, coding, and instruction following?
5. Which differences between the models seem to matter for speed?

A note about how to read this paper. We say "measured" for numbers that came from our computer, and "calculated" for numbers we worked out from other numbers. Where a result is weak, we say so.

## 2. The models

Table 1 lists the models. The file size is what matters for speed, because the processor reads about this much data for each token in a dense model. In a mixture-of-experts (MoE) model, it reads less.

**Table 1. Models tested.**

| Model | Kind | Weight format | File size (GB) | Layers |
|---|---|---|---|---|
| Ternary-Bonsai-2 2B | dense, ternary | Q2_0 | 0.55 | 24 |
| BitNet b1.58 2B-4T (community file) | dense, ternary | TQ2_0 | 0.90 | 30 |
| Qwen3.5 2B | dense | Q4_K_M | 1.28 | 24 |
| Ternary-Bonsai-2 4B | dense, ternary | Q2_0 | 1.21 | 32 |
| Llama 3.2 3B Instruct | dense | Q4_K_M | 2.02 | 28 |
| SmallThinker 4B-A0.6B Instruct | MoE (32 experts, 4 used per token) | Q4_0 | 2.47 | 32 |
| Qwen3 4B Instruct 2507 | dense | Q4_K_M | 2.50 | 36 |
| Qwen3.5 4B | dense | Q4_K_M | 2.74 | 32 |

Some notes on this table:

- "Ternary" means most weights can only be -1, 0, or 1. This lets a weight be stored in about 2 bits.
- The two Bonsai-2 files and the two Qwen3.5 files have the same layer count and the same layer sizes in their file headers. So for each size, we can compare a 2-bit model and a 4-bit model that have the same shape. We did not check how Bonsai-2 was trained, so we only claim that the shapes match.
- The Q4_K_M files are not exactly 4 bits per weight. They keep some parts, such as the output layer, at 6 bits. This is normal for this format.
- SmallThinker has 4 billion weights in total, but each token uses only 4 of 32 experts in each layer. Its output layer alone is 191 MB, which is about 8 percent of the file.
- The BitNet file is a community conversion, not an official file. This matters for the accuracy results in Section 6.

All files were downloaded from Hugging Face and checked against the SHA-256 hash that Hugging Face lists. The download script is in the repository.

## 3. How we tested

### 3.1 The computer and the software

The computer was a Ryzen 7 5700G (8 cores, 16 threads) with 16 GB of DDR4-3200 memory, running Windows 11. No graphics card was used. In Paper 1 we measured the memory read speed at about 41.7 GB/s at best (with 3 threads). We use that number as the ceiling in this paper.

We used the official llama.cpp release b13024 for Windows (CPU build). It chose the AVX2 code path for this processor.

### 3.2 Speed tests

We used `llama-bench`, the test tool that comes with llama.cpp. We measured two things.

- **Generation speed.** The model writes 128 tokens, one after another. We report tokens per second. This is the number that matters for the project goal. It is called `tg128` in the tables.
- **Prompt speed.** The model reads 512 tokens at once. We report tokens per second. This is called `pp512`.

We ran each test at two context depths. Depth 0 means the model starts with nothing. Depth 2048 means the model has already read 2048 tokens before it starts writing. This simulates a chat that has already gone on for a while.

We first ran each model once with 1, 2, 3, 4, 5, 6, 8, 12, and 16 threads, in rising order, to find the best thread count. This sweep wrote 64 tokens (tg64) with 5 repeats, and all nine thread counts were in one launch. Some of the best-thread picks are within noise. Then we ran the main tests with that thread count and again with 8 threads. Each test setting was run with 5 repeats. The program was started again for every thread count and every depth, because when we put two depths in one launch, the depth 0 numbers were noisy. We report the mean, the median, and the standard deviation (SD) of the 5 repeats. Note that the 5 repeats happen inside one launch, so this SD does not include differences between launches. We only measured launch-to-launch differences in the tests of Paper 3.

### 3.3 Memory use

We read two numbers from Windows during each speed run: the peak working set (the memory pages the program used that are in RAM) and the peak private bytes (memory the program asked for itself). The working set includes the model file, because llama.cpp maps the file into memory.

### 3.4 Accuracy tests

We used three common tests.

- **GSM8K** has grade school math word problems. The model must give a final number.
- **HumanEval** has Python coding tasks. We ran the model's code against the tests, with a 15 second time limit. This guard is not a safe sandbox, but the tasks are well known.
- **IFEval** has instructions with checkable rules, like "write at least 300 words" or "do not use commas". We used Google's official checker and report the strict prompt-level score.

For each test, we used the first 30 questions from a fixed, shuffled order (a seed of 0 for GSM8K and IFEval; HumanEval in its normal order). We used llama-server with greedy decoding (temperature 0) and 6 requests running at once. Bonsai-2 2B's GSM8K and HumanEval files come from an earlier, longer run of the same script, and we use their first 30 items. Its IFEval comes from the later 30-item run. We turned the "thinking" mode off for models that have one. Outputs were cut off at 1024 tokens (GSM8K), 768 tokens (HumanEval), and 1280 tokens (IFEval). A cut-off answer is scored as it is, which usually means it is counted wrong. We report how many answers were cut off.

With 30 questions the result is not precise. We give the 95 percent Wilson interval for each score. For example, 26 of 30 correct is 87 percent, but the interval is 70 to 95 percent. Two models whose intervals overlap should not be ranked this way. Where the same 30 questions were given to both models, we also use a paired test (exact McNemar), which is better at telling two models apart.

We planned a longer test (the full test sets), but we cut it to 30 questions each to finish the first round in a few hours. We saved the progress of the long test, so it can be resumed.

## 4. Speed results

### 4.1 Best thread count

More threads did not always help. Most of the models were fastest with 4 to 6 threads, and went down at 12 and 16 threads. Only the two Bonsai models were fastest at 8 threads. This looks a bit like what we saw in Paper 1, where memory read speed peaked at 2 to 3 threads and fell after that, but the two are not the same.

### 4.2 Generation and prompt speed

**Table 2. Speed with the best thread count. Mean of 5 repeats (median in brackets), SD, in tokens per second.**

| Model | Threads | tg128, depth 0 | SD | tg128, depth 2048 | Drop at 2048 | pp512, depth 0 |
|---|---|---|---|---|---|---|
| SmallThinker 4B-A0.6B | 4 | 60.9 (61.0) | 0.2 | 38.4 | 37 percent | 242 |
| Bonsai-2 2B | 8 | 46.8 (46.6) | 0.4 | 33.7 | 28 percent | 120 |
| BitNet 2B | 6 | 35.8 (35.9) | 2.1 | 22.8 | 36 percent | 170 |
| Qwen3.5 2B | 4 | 24.6 (24.5) | 0.1 | 22.6 | 8 percent | 189 |
| Bonsai-2 4B | 8 | 19.9 (20.3) | 0.8 | 17.5 | 12 percent | 44 |
| Llama 3.2 3B | 5 | 15.3 (15.5) | 0.6 | 11.4 | 25 percent | 112 |
| Qwen3 4B | 6 | 11.7 (11.7) | 0.9 | 8.6 | 27 percent | 101 |
| Qwen3.5 4B | 6 | 9.0 (9.3) | 1.0 | 8.6 | 5 percent | 98 |

What we see:

- Only SmallThinker passed 40 tokens per second at empty context with a model of about 2.5 GB. Bonsai-2 2B passed 40 too, but it is a 0.55 GB model.
- The best result at 2048 tokens of context was 38 tokens per second (SmallThinker). No model reached 40 at that depth.
- SmallThinker and Bonsai-2 2B have a very small SD (0.2 and 0.4). The speeds of Qwen3 4B and Qwen3.5 4B vary more from repeat to repeat (SD about 1 token per second, which is about 10 percent). Numbers that close together should not be ranked.
- **Each number in Table 2 comes from one launch, and other launches of the same setting gave different results.** For Llama 3.2 3B at 5 threads we measured 15.3 here, 17.65 in the five launches of the Paper 3 build check, and 18.4 in the thread sweep. For SmallThinker we measured 60.9 here and 63.0 in the Paper 3 build check (ranges 60.7 to 61.2 and 62.0 to 64.1). So the real launch-to-launch spread is up to about 15 percent for Llama and 3 percent for SmallThinker, much bigger than the SD of the repeats in the table. With Llama at 17.65, its share in Table 4 would be about 85 percent, and SmallThinker would be about 3.5 times faster than it, not 4.0. Use the speed numbers as rough values.
- The prompt speed (pp512) does not follow the generation speed. Bonsai-2 4B has the slowest prompt speed (44 tokens per second) even though it is the smallest 4B file. We think the 2-bit kernel is slow when it does many tokens at once, but we have not tested this.

### 4.3 Speed ratios

These are calculated from Table 2 (depth 0).

| Comparison | Ratio |
|---|---|
| Bonsai-2 2B vs Qwen3.5 2B | 1.9 times faster |
| Bonsai-2 4B vs Qwen3.5 4B | 2.2 times faster |
| SmallThinker vs Qwen3 4B | 5.2 times faster |
| SmallThinker vs Llama 3.2 3B | 4.0 times faster |

### 4.4 The slowdown with context

The drop at 2048 tokens of context is in the sixth column of Table 2. The two Qwen3.5 models slowed down the least (8 and 5 percent). The 5 percent for Qwen3.5 4B has a 95 percent interval of about -5 to 15 percent, because its empty-context speed varied a lot, so a real drop is not shown for it at 6 threads. At 8 threads its drop was about 11 percent. SmallThinker, BitNet, and Bonsai-2 2B slowed down the most (28 to 37 percent). A percent drop is a poor way to compare models with very different speeds, so we also give the added time per token in Paper 3 for SmallThinker. We did not measure why the Qwen3.5 models slow down so little. Paper 3 looks at the cause of the slowdown in SmallThinker in detail.

We also ran SmallThinker at a depth of 8192. It dropped to 18.2 tokens per second (median 18.8, SD 1.0), which is 70 percent below the empty-context speed. We did not run the other models at 8192, because of the time limit.

## 5. Memory use and how close each model gets to the limit

### 5.1 Memory use

**Table 3. Peak memory during the speed runs, in MiB.**

| Model | Peak working set | Peak private bytes |
|---|---|---|
| Bonsai-2 2B | 775 | 931 |
| BitNet 2B | 1348 | 772 |
| Qwen3.5 2B | 1963 | 1426 |
| Bonsai-2 4B | 1586 | 1164 |
| Llama 3.2 3B | 3898 | 2239 |
| SmallThinker | 4937 | 3025 |
| Qwen3 4B | 4869 | 2812 |
| Qwen3.5 4B | 4337 | 2470 |

These peaks cover the whole test run for each model, which included the 2048-token tests. The SmallThinker run also included the 8192-token tests, so its number is a bit high compared to the others. The working set can be larger than the file size. It also holds the context memory and work buffers. The numbers differ between models partly because of the model, and partly because of how Windows counts memory. We report them as measured, and we do not explain the small differences.

All eight models fit easily inside 16 GB. The biggest one used about 5 GB.

### 5.2 How much of the memory speed each model uses

For a dense model, we can calculate an effective speed: the file size times the tokens per second. This is how many gigabytes per second the processor must read, if it reads the whole file once per token. We then divide by 41.7 GB/s.

**Table 4. Effective read speed of the dense models, calculated from Table 2 (depth 0).**

| Model | File (GB) | Tokens per second | Effective GB/s | Share of 41.7 GB/s |
|---|---|---|---|---|
| BitNet 2B | 0.90 | 35.8 | 32.0 | 77 percent |
| Qwen3.5 2B | 1.28 | 24.6 | 31.5 | 75 percent |
| Llama 3.2 3B | 2.02 | 15.3 | 30.9 | 74 percent |
| Qwen3 4B | 2.50 | 11.7 | 29.3 | 70 percent |
| Bonsai-2 2B | 0.55 | 46.8 | 25.6 | 61 percent |
| Qwen3.5 4B | 2.74 | 9.0 | 24.7 | 59 percent |
| Bonsai-2 4B | 1.21 | 19.9 | 24.1 | 58 percent |

The 4-bit models (Llama, Qwen3, Qwen3.5) reached 59 to 75 percent of the memory limit. The effective speed is an estimate. Some of the file is the embedding table, which is only partly read for each token, so the real read volume is a little less than the file size. Because of this, the real read rate is a little lower than the table says, and these percentages are upper limits.

The two Bonsai-2 models reached 61 and 58 percent. Bonsai-2 2B is 1.9 times faster than Qwen3.5 2B, but its file is 2.3 times smaller. So it got less speed from the smaller size than the size alone would suggest, and its share of the memory limit (61 percent) is lower than that of Qwen3.5 2B (75 percent at 4 threads). The comparison is not fully fair, because Bonsai-2 2B needed 8 threads. At 8 threads Qwen3.5 2B reaches about 64 percent, so most of the gap goes away. That the Bonsai needs 8 threads does weakly support the guess below. Our guess is that the 2-bit code uses more processor time per byte, but we did not profile it, so this is only a guess. The 4B pair does not show this gap. Bonsai-2 4B is 2.2 times faster and its file is 2.3 times smaller, and both 4B models reach only about 59 percent. So the low share may also come from the Qwen3.5 4B design and not from the bit size. We did not test this.

The BitNet row is a measurement of a file that outputs nonsense (see Section 6.2), so read it with care. SmallThinker cannot be put in this table, because it does not read its whole file for each token. In Paper 3, we timed the weight multiplications inside SmallThinker with our own timer build, and they ran at 36 to 38 GB/s. That is about 86 to 91 percent of our measured limit. So SmallThinker is also close to the memory limit when it reads weights. Its speed comes from reading less data for each token, not from reading it faster.

## 6. Accuracy results

### 6.1 Scores

**Table 5. Scores on the first 30 questions of each test. Each cell shows the percent correct, the number correct, and the 95 percent interval.**

| Model | GSM8K (math) | HumanEval (coding) | IFEval (instructions) |
|---|---|---|---|
| Qwen3.5 4B | 93% (28/30), 79 to 98 | 100% (30/30), 89 to 100 | 87% (26/30), 70 to 95 |
| Qwen3 4B | 93% (28/30), 79 to 98 | 97% (29/30), 83 to 99 | 80% (24/30), 63 to 90 |
| Bonsai-2 4B | 87% (26/30), 70 to 95 | 93% (28/30), 79 to 98 | 87% (26/30), 70 to 95 |
| Llama 3.2 3B | 87% (26/30), 70 to 95 | 83% (25/30), 66 to 93 | 63% (19/30), 46 to 78 |
| SmallThinker | 77% (23/30), 59 to 88 | 100% (30/30), 89 to 100 | 83% (25/30), 66 to 93 |
| Qwen3.5 2B | 67% (20/30), 49 to 81 | 63% (19/30), 46 to 78 | 77% (23/30), 59 to 88 |
| Bonsai-2 2B | 70% (21/30), 52 to 83 | 60% (18/30), 42 to 75 | 67% (20/30), 49 to 81 |
| BitNet 2B (community file) | 3% (1/30), 1 to 17 | 0% (0/30), 0 to 11 | 3% (1/30), 1 to 17 |

The number of answers cut off by the token limit is small for most models. The exceptions were Bonsai-2 2B (5 on GSM8K, 2 on HumanEval), Qwen3.5 2B (4 on GSM8K, 6 on IFEval), and SmallThinker (3 on IFEval). These are counted as they are, so these scores may be a bit low for those models. Qwen3.5 2B would have scored 77 percent on GSM8K if only the answers that finished were counted, and Bonsai-2 2B would have scored 84 percent. We do not use these adjusted numbers in our conclusions, because they leave out the harder questions.

### 6.2 The BitNet result is not a real accuracy score

The BitNet file produced nonsense on every question. Here is how one answer starts: "1, the 1, the 1, the 1, the 1, ..." All 90 answers hit the token limit. So the 3 percent is not a measure of what BitNet can do.

We do not know the cause, but we ran one quick check. We gave the model the plain text "The capital of France is" with no chat format, and used the llama.cpp completion tool instead of the server. It answered " the 2. The 2. The 2. ..." So the problem is not our server settings, the parallel slots, or the chat format. That leaves two likely causes:

- The community TQ2_0 file may be damaged or converted wrongly.
- This llama.cpp release may not run this model type correctly with this file.

We did not run any test to tell these two apart. We have not tried a different BitNet file or a different release. Its speed in Table 2 is a real measurement of the file we used. But we should not use it to say how fast a working BitNet would be, because a model that outputs garbage may behave differently. We plan to check this before we use BitNet again.

### 6.3 What the scores tell us

With 30 questions per test, only large differences are clear.

- The two Qwen 4B models scored higher than both 2B models on math (paired test, p about 0.01). Bonsai-2 4B and Llama 3.2 3B also scored higher, but the test is too small to be sure. Llama and Bonsai-2 2B had the lowest instruction scores (63 and 67 percent), which are too close to rank.
- Within the 4B group, the intervals overlap on every test, so we cannot rank them.
- SmallThinker scored lower than Qwen3 4B on math (77 against 93 percent). The intervals overlap (59 to 88 and 79 to 98), so this is a hint and not a result. It scored as well as the best models on coding, and about as well on instructions.
- Bonsai-2 and Qwen3.5 of the same size scored about the same. At 2B the scores were 70, 60, and 67 percent for Bonsai-2 and 67, 63, and 77 percent for Qwen3.5. At 4B, Qwen3.5 was a little higher on two tests, but the intervals overlap a lot. But our test cannot rule out a gap of 20 points or more. Also, the two are different models, so this does not measure the effect of 2-bit storage alone.

## 7. What differences seem to matter

This is our reading of the results. The evidence is mixed in quality, as noted.

1. **Using fewer weights per token mattered most for speed.** SmallThinker is 4.0 times faster than Llama 3.2 3B (a smaller file), and 5 to 7 times faster than the two dense models of about the same file size (measured, one launch each). Its accuracy is in the same range as dense models (weak evidence, because of the small test).
2. **Fewer bits helped, but less than the size suggests for the 2B model.** The ternary Bonsai-2 models were 1.9 and 2.2 times faster than same-shaped 4-bit models, and the files were about 2.3 times smaller (measured). The 2B model read at 61 percent of the memory limit, against 75 percent for its 4-bit twin, so something other than memory may limit it (our guess is the code for 2-bit weights, not tested). The 4B pair showed no such gap.
3. **Context length costs a lot of speed for some models, and little for others.** The drop at 2048 tokens ranged from 5 to 37 percent (measured). This is the main reason SmallThinker's lead shrinks at longer context (61 to 38 tokens per second at 2048, and 18 at 8192).
4. **The 4-bit models reached 59 to 75 percent of the memory limit.** These are upper limits, so the real share is a bit lower. There is some room left, but not a lot.

## 8. Limits of this study

- We tested one computer. Results on another processor or other memory may be different.
- The accuracy tests have only 30 questions each. The intervals are wide (about 30 points). We cannot rank models whose scores are close.
- Each speed number comes from one launch (see Section 4.2), and the real launch-to-launch spread is much larger than the SD shown.
- We used greedy decoding and turned off thinking. A model that is better with thinking mode on may be underrated here.
- We tested one file per model. Other quantizations of the same model could behave differently.
- The BitNet accuracy result is a failure of unknown cause, not a score.
- We ran the 8192 token test only for SmallThinker.
- The memory numbers come from Windows counters, which count memory in ways that are hard to compare across programs.
- Some background work on the computer may have affected a few runs. We report the SD of repeats, but we did not shut down every Windows service, and we did not run a full study of launch-to-launch differences for all models.
- The speed numbers are for one llama.cpp release (b13024). A newer release may be faster or slower.
- (Added 2026-12-07, after publication.) The accuracy runs used `llama-server`, and on this PC it ran with n-gram self-speculation switched on by a Windows user setting (the environment variable `LLAMA_ARG_SPEC_TYPE=ngram-simple`, which was set on this PC earlier for another tool and was already in place at our first server run). The server then guesses up to 48 next tokens from repeats in the text so far and checks them in one batch. With greedy decoding a guess is only kept when it matches, so in exact arithmetic the answers do not change, but the batches have different shapes, different matrix code can round differently, and a close choice between two tokens can flip. Two identical runs of SmallThinker on the same 30 questions had the same score and still differed in 9 of 90 answer texts (the cause is not tested). The counts per run are in `results/raw/quality_draft_counts.json` (made by `benchmarks/phase3/draft_counts.py` from the server logs, which are not published because they hold local paths): in the first SmallThinker run, 4,701 of the 18,696 tokens written came from accepted drafts. The speed tests used `llama-bench`, which ignores this setting.

## 9. Conclusion

On this computer, the fastest way we found to get close to our goal with today's models is to use a mixture-of-experts model. SmallThinker writes 61 tokens per second with an empty context, and 38 at 2048 tokens. The goal of 40 to 50 tokens per second at a realistic context length is not met yet. The speed at 8192 tokens (18) is far below the goal.

The 2-bit ternary models are about twice as fast as same-shaped 4-bit models, and they scored about the same as their 4-bit twins at 30 questions per test. That test cannot rule out a gap of 20 points or more. The 2B one uses a smaller share of the memory speed than its 4-bit twin, which suggests its code could be improved, but we have not checked this.

The next step is the slowdown with context. Paper 3 shows where the time goes for SmallThinker at longer context.

## 10. How to repeat this work

All scripts, raw results, and the exact commands are in the repository. The files for this paper are in `benchmarks/decode` (speed), `benchmarks/quality` (accuracy), `benchmarks/setup` (downloads and hash checks), and `results` (all the raw data and summary tables). Paths to the user's folders have been removed from the shared data.

## References

1. llama.cpp, release b13024. https://github.com/ggml-org/llama.cpp
2. Cobbe et al., "Training Verifiers to Solve Math Word Problems" (GSM8K), arXiv:2110.14168.
3. Chen et al., "Evaluating Large Language Models Trained on Code" (HumanEval), arXiv:2107.03374.
4. Zhou et al., "Instruction-Following Evaluation for Large Language Models" (IFEval), arXiv:2311.07911.
5. SmallThinker paper, arXiv:2507.20984.
6. Paper 1 and Paper 3 of this project, in the `papers` folder.
