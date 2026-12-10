# 100 tokens per second in one real chat on a CPU: Qwen2.5-0.5B-Instruct with a trimmed output head

Project: Crack the CPU
Hardware: AMD Ryzen 7 5700G, 16 GB DDR4-3200, no graphics card used
Date: 10 December 2026

## Abstract

Until today no setting we tested wrote 100 tokens per second in one ordinary chat on this PC (README, "Where we are").
Qwen2.5-0.5B-Instruct now does: 101.9 tokens per second on average over 24 real chat replies (8 prompts, 3 rounds; round
means 101.9, 101.8 and 101.9; every reply at least 100.1), against 86.8 for the same model in the official llama.cpp
program. The gain comes from the output head: we keep 91,349 of its 151,936 rows, byte for byte: every token that any of our 19
text and code samples uses, plus special tokens, punctuation, digits and short pieces, so the model reads 289 MB per token instead of 346. In the same program, the trimmed
head wrote the same text as the full head in 7 of 8 chats and got the same 30-question score (31 of 90). A harder trim
to 65,536 rows wrote 110.1 tokens per second and lost code questions (16 to 11). This is a small model: 31 of 90 on our
30-question tests, against 80 for Qwen3.5-4B (paper 7).
We picked it after Qwen3-0.6B, a smarter model, stopped at 80 to 83 in real chats.

Labels: **measured** (our PC, from files in this repository) and **calculated** (arithmetic on measured numbers).

## 1. What 100 tokens per second needs here

On this PC a model writes at most as fast as it reads the bytes it needs per token (paper 1). Our model of it is
milliseconds per token = megabytes / 37 + 1.04. For 100 tokens per second, 10 ms per token, that leaves about 330 MB per
token, and nothing else may cost much. A real chat adds two costs that `llama-bench` does not have: the server's own work
for each token, and an attention cache that grows as the reply gets longer.

## 2. The choice of model

| model | layers | output head | read per token | attention cache per position |
|---|---|---|---|---|
| Qwen3-0.6B (unsloth Q4_0) | 249 MB | 128 MB (Q6_K, tied) | 376 MB | 112 KB (8 KV heads x 128) |
| Qwen2.5-0.5B-Instruct (official Q4_0) | 202 MB | 145 MB (Q8_0) | 346 MB | 12 KB (2 KV heads x 64) |

(Measured from the file headers; the cache size is calculated from the model shape at 16 bits.)

Qwen3-0.6B came first, as the smarter model. With a trimmed head it wrote 98.3 tokens per second in `llama-bench` (128 tokens, empty
context, 5 threads), but only 80 to 83 in real chats (pilot). Its cache is large for its size, and its speed fell as the
context grew: at 4 threads, 96.7 tokens per second for 64 tokens at an empty context, 85.4 for 256 tokens after 128, 80.0
for 256 tokens after 256 (`llama-bench`, pilot; the console output is in `benchmarks/session2/exp_100b/pilot_bench_console.txt`). An 8-bit cache
did not help (75 to 78 in chats). Qwen2.5-0.5B has a cache nine times smaller.

## 3. The lever

The same trimmed output head as in paper 7, built with the same recipe from the model's own tokenizer
(`benchmarks/session2/exp_100b/build_keep_q25.py`; the C# corpus without the AutoMapper source, so the lists are
published): 91,349 rows are every token seen in any of the 19 corpora plus special tokens, punctuation, digits and short
pieces; 65,536 rows is a harder trim. Kept rows are byte copies, so a kept token's score is exactly the full head's.
Program: our build of llama.cpp b13024 with the trimmed-head patch for the Qwen2 model code (`patches/`).

## 4. How we got there (pilots, one launch each, measured)

| step | real chat, tokens/s |
|---|---|
| Qwen3-0.6B stock / trimmed (91,349) / trimmed (65,536) | 74-77 / 80-83 / 86-89 |
| Qwen3-0.6B with higher thread polling and priority | no change |
| Qwen3-0.6B, sampling inside the graph (`-bs`), stock file | -0.9 to +1.9% per prompt, +0.8% on average |
| Qwen2.5-0.5B stock / trimmed (91,349) / trimmed (65,536) | 83-87 / 98-101 / 105-110 |
| greedy-only sampler chain in the request (`samplers: [top_k], top_k: 1`) | 99-102, same text |
| n-gram speculation (`ngram-mod`) | the same, same text |
| threads pinned to four separate cores (`-C AA --cpu-strict 1`) | 99.7-103.1 |
| our attention kernel from paper 5, on and off | within 1%, same text |

## 5. Result (measured)

Rules written before the run (`benchmarks/session2/exp_100b/README.md`): a setting passes if the mean of all its replies
and the mean of every round are at least 100.0. Same protocol as paper 7: `llama-server`, one request at a time, greedy,
256 tokens, 8 prompts, 3 rounds in shuffled order, the server's own timing, this PC's n-gram setting removed.

| setting | mean tokens/s | round means | lowest and highest reply | replies at 100 or more | passes |
|---|---|---|---|---|---|
| official program, stock file | 86.8 | 84.6, 87.8, 88.1 | 70.2 to 91.8 | 0 of 24 | no |
| trimmed head 91,349 rows, default settings | 101.7 | 101.3, 101.7, 102.0 | 99.1 to 104.0 | 21 of 24 | yes |
| **trimmed head 91,349 rows, pinned threads, greedy-only chain** | **101.9** | **101.9, 101.8, 101.9** | **100.1 to 104.4** | **24 of 24** | **yes** |
| trimmed head 65,536 rows, pinned threads, greedy-only chain | 110.1 | 110.0, 110.5, 109.8 | 108.7 to 116.5 | 24 of 24 | yes |

Against the official program, same prompt and round: 1.18 times (1.14 to 1.43) with 91,349 rows, 1.27 times with 65,536.
The pinning and the sampler chain changed nothing measurable (1.002 times) and the text not at all (24 of 24 identical).
7 of 96 replies began with the machine more than 30% busy.

```powershell
llama-server -m q25-05-p91349.gguf -t 4 -tb 4 -c 4096 -np 1 -C AA --cpu-strict 1 -Cb AA --cpu-strict-batch 1
# and in each chat request: "samplers": ["top_k"], "top_k": 1, "temperature": 0
```

## 6. What it costs

**Same text.** In the same program, with the trimmed head switched off (`LLAMA_PRUNED_HEAD=0`) as the reference:
91,349 rows gave byte-identical replies to 7 of 8 prompts; the eighth (a TCP/UDP table) differs from character 111
("Protocol" where the full head wrote "Transmission"). 65,536 rows: 3 of 8. The official program against our build, no
head change: 3 of 8 (as in paper 7, the build alone moves greedy text).

**30-question tests** (30 GSM8K math, 30 HumanEval code, 30 IFEval instructions, no thinking, the paper 2 method; the test
server ran 6 requests at once and inherited this PC's n-gram setting, as in paper 2):

| setting | math | code | instructions | total of 90 | answers cut at the length limit |
|---|---|---|---|---|---|
| official program, stock file | 6 | 15 | 6 | 27 | 14 |
| our build, trimmed head switched off | 6 | 16 | 9 | 31 | 16 |
| **trimmed head 91,349 rows** | **6** | **16** | **9** | **31** | 15 |
| trimmed head 65,536 rows | 6 | 11 | 11 | 28 | 17 |

By the rule written before the data (text the same in at least 7 of 8 chats, and a total no more than 2 below the same
program with the head switched off), the 91,349-row head is "no measured loss": 7 of 8 and 31 against 31. The
65,536-row head costs code answers (16 to 11).

## 7. And a smart model? (pilot)

Asked the same for a model that answers well, we tried the smartest model of this project that reads little per token,
SmallThinker-4B-A0.6B (78 of 90 questions in paper 2, about as many as Qwen3.5-4B's 80). This is a pilot: one launch per
setting, 4 prompts, no rules written for a formal run (`benchmarks/session2/exp_smart100/`). By arithmetic it cannot reach
100: with the 91,349-row trimmed head it still reads about 476 MB per token, about 72 tokens per second at most (a 4B dense
model reads about 2.3 GB, at most about 16).

| SmallThinker setting (pilot, real chats) | tokens/s | 30-question total |
|---|---|---|
| official program, stock file | 56.8 | 78 (paper 2) |
| trimmed head, 91,349 rows (published list) | 66.1 | 73 |
| trimmed head + 3 experts per token instead of 4 | 75.3 | 70 (instructions 24 to 19) |
| trimmed head + Qwen3-0.6B as a draft model | 28.8 | |

The trimmed head's 73 has no head-off control in the same build (earlier runs of other builds: 75 and 78), so a loss of
2 to 5 points from the trim cannot be ruled out; we do not call this head lossless on SmallThinker until that control runs.
Three experts per token cut the instruction score from 24 to 19 of 30, and in our earlier answer-shift test they changed
the top token for about 1 token in 6 (README result 13). A smart model at 100 tokens per second
in one chat needs a machine that reads memory several times faster than this one.

## 8. Limits

- One PC, one formal run, eight prompts, 256 tokens, an empty chat at the start. Longer chats will be slower.
- 101.9 is 2% above the line: a busier PC or a long chat will fall under 100.
- Qwen2.5-0.5B is a small, older model (2024). It is fast because it is small, not because a smart model was made fast.
- The trimmed head drops 60,587 tokens: text that needs one comes out different (other scripts, rare words, some emoji).

## 9. Reproduce

Scripts, configs and raw data: `benchmarks/session2/exp_100b/`.
