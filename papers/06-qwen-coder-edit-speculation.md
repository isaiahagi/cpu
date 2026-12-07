# Past 100 tokens per second on a CPU with a Qwen model, for one kind of work: code edits

Project: Crack the CPU
Hardware: AMD Ryzen 7 5700G, 16 GB DDR4-3200, no graphics card used
Date: 7 December 2026

## Abstract

Our goal was 100 tokens per second on a Qwen model in a single request. On ordinary writing we did not get there.
On code edits, where the answer mostly repeats the file it was given, Qwen2.5-Coder-1.5B wrote above 100 tokens per
second on four of six edit tasks in all three runs (110 to 145), against 28 without help. That is writing speed:
counting the time to read the prompt, the same four tasks came to 77 to 92 tokens per second. The help is n-gram
self-speculation, which is already part of llama.cpp. We did not invent it or change any code. The result comes with a
large catch: the model made only one of the six edits exactly right, and on our question tests it is clearly weak at
math and instruction following. A larger Qwen2.5-Coder-3B was faster than without speculation too, but stayed below 80.

Labels: **measured** (our PC, from files in this repository) and **calculated** (arithmetic on measured numbers).

## 1. The idea

A language model normally writes one token per pass over its weights, and on this PC the pass is limited by how fast
memory can be read. Reading a prompt is different: many tokens share one pass.

N-gram self-speculation uses that. The server looks for the last few tokens earlier in the conversation. If it finds
them, it guesses that the same text follows, and checks all guesses in one pass, like reading a prompt. Right guesses
are kept. At the first wrong guess the model writes its own token and carries on. When you ask for a file back with one
change, almost all of the answer is already in the conversation, so long runs of guesses are right.

Two things follow. It can only help when the answer repeats earlier text. And it cannot be faster than the model reads.

## 2. Setup

- llama.cpp release b13024, official Windows CPU build, `llama-server`.
- Models: `qwen2.5-coder` 1.5B and 3B as downloaded by Ollama (Q4_K_M files, 0.92 and 1.80 GiB), loaded by llama.cpp
  directly. SHA-256 of the files is their Ollama blob name, in [confirm.py](../benchmarks/session2/exp_100q/confirm.py).
- Their licences differ: the 1.5B is Apache 2.0, the 3B is under the Qwen Research License (non-commercial use only).
- Server: `-t 4 -tb 8 -c 16384 -np 1 --jinja`. 4 threads write single tokens, 8 threads check the guesses.
- With speculation: `--spec-type ngram-simple --spec-ngram-simple-size-n 8 --spec-ngram-simple-size-m 128`
  (look up the last 8 tokens, guess up to 128).

```powershell
llama-server -m <qwen2.5-coder-1.5b.gguf> -t 4 -tb 8 -c 16384 -np 1 --jinja --spec-type ngram-simple --spec-ngram-simple-size-n 8 --spec-ngram-simple-size-m 128
```

## 3. How we got there

All exploratory, one run each (measured). The speculation runs used a shortened copy of `server_confirm.py`, one of the files section 4 also uses ([data](../benchmarks/session2/exp_100q/spec/results.jsonl)). The Q4_0 speed comparison was read from the screen and not saved to a file.

| step | what happened |
|---|---|
| Many requests at once | passes 100 in total, not for one request ([REACHING_100](../docs/REACHING_100.md)) |
| Re-pack Qwen3-4B as Q4_0 | single tokens 14.2 to 16.0 tokens/s, but prompt reading fell from 120 to 89 (8 threads). Dropped |
| Speculation on Qwen3-4B | edits went from 10 to at most 52 tokens/s |
| Speculation on Qwen2.5-Coder-3B | 15.5 to at most 82 |
| Speculation on Qwen2.5-Coder-1.5B | about 30 to as much as 137; neither of its two edits came out exactly right, with or without speculation |
| Ordinary question to the 1.5B | about 34 tokens/s with every setting: no gain |

On the two coder models, guessing up to 128 tokens was the fastest of the settings tried.

## 4. The test

Rules were written before its data ([README](../benchmarks/session2/exp_100q/README.md); this rests on file times, no
hash was logged). Six edit tasks on three whole
source files of this project ([inputs](../benchmarks/session2/exp_100q/inputs)). Each asks for one small change and the
complete file back. Greedy decoding, no prompt cache. Speed is the server's writing speed (`predicted_per_second`), which
leaves out the time to read the prompt. An edit is **correct** only if the returned file equals the expected file
(trailing spaces ignored). A task **reaches 100** only if all three speculation runs do. Without speculation there is
one run per task.

One change from plan: the run was stopped after 41 of 48 results to make a demonstration, and the other 7 were run
about an hour later with the same settings ([resume.py](../benchmarks/session2/exp_100q/resume.py); those rows are
marked `resumed`). Processor load before a launch was 4 to 17 percent, except one launch at 36 and one at 60.
All 48 results: [results.jsonl](../benchmarks/session2/exp_100q/confirm/results.jsonl).

### Qwen2.5-Coder-1.5B (measured)

| task | no speculation | with speculation, 3 runs | reaches 100 | correct | what was wrong |
|---|---|---|---|---|---|
| rename a variable (prompts) | 27.7 | 137.3, 136.7, 136.9 | yes | **yes** | |
| add a last line | 27.9 | 141.2, 143.0, 145.3 | yes | no | the line is missing |
| change one number | 28.0 | 137.9, 137.1, 139.4 | yes | no | changed it, and deleted the file's first line |
| add a first line | 27.6 | 109.9, 110.9, 110.8 | yes | no | the line is missing and other lines changed |
| rename a function | 21.3 | 91.5, 92.2, 92.4 | no | no | did not do the rename, deleted lines, reversed a check, and carried out edit instructions written inside the file's strings |
| rename a variable (order) | 21.3 | 85.6, 89.8, 89.9 | no | no | carried out edit instructions written inside the file's strings |

### Qwen2.5-Coder-3B (measured)

| task | no speculation | with speculation, 3 runs | reaches 100 | correct |
|---|---|---|---|---|
| rename a variable (prompts) | 14.6 | 73.8, 74.5, 73.9 | no | **yes** |
| change one number | 14.9 | 75.8, 76.2, 74.2 | no | **yes** |
| add a last line | 14.9 | 78.0, 78.2, 77.5 | no | no |
| add a first line | 14.6 | 41.8, 41.9, 41.2 | no | no |
| rename a variable (order) | 12.0 | 43.8, 43.6, 43.5 | no | no |
| rename a function | 12.0 | 29.1, 29.1, 28.9 | no | no |

Two of the three files are unusual: they are test files that contain other editing instructions as text, and both models
sometimes obeyed those instead of only ours. We chose them before seeing any output and kept them. Ordinary source files
may give better correctness; we did not test that. Every edit that came out right was on the third file,
`server_confirm.py`, and the exploratory runs had already used part of that file.

### What a user waits

For the one task the 1.5B did correctly, the time from request to full answer (reading plus writing) went from 61.6 to
17.2 seconds, 3.6 times faster (measured). Reading the 1,601-token prompt takes 6.0 of those seconds either way. Over
the whole wait that is about 90 tokens per second, not 137 (calculated).

### Do the answers change?

Speculation checks every guess against the model, so in exact arithmetic the text would not change. Checking in batches
can round differently, though. The text with and without speculation was identical in 8 of 12 model and task pairs and
differed in 4 (the cause was not tested). All 4 were wrong both ways, and no task was
correct one way and wrong the other (measured, 6 tasks per model, a small sample).

### Why the 3B stays below 100

From the prompt times, the 1.5B reads about 257 tokens per second and the 3B about 134, averaged over the test
(calculated). Speculation
approaches the reading speed but cannot pass it, and wrong guesses cost extra. This fits what we saw; we did not profile it.

## 5. How smart are these models?

First 30 questions of each test, the same set and method as [paper 2](02-eight-model-benchmark.md), which also ran the
server with n-gram speculation on (measured, [answers](../benchmarks/session2/exp_100q/quality)):

| model | math (GSM8K) | code (HumanEval) | instructions (IFEval) |
|---|---|---|---|
| Qwen2.5-Coder-1.5B | 14 | 27 | 15 |
| Qwen2.5-Coder-3B | 22 | 29 | 18 |
| SmallThinker-4B-A0.6B | 23 | 30 | 25 |
| Qwen3-4B-Instruct | 28 | 29 | 24 |

The 1.5B writes small functions well. It is not a good general model: it got fewer than half of the math questions.
Four of its instruction answers and one of the 3B's hit the length limit. With 30 questions only large gaps mean anything.

## 6. Limits

- Edit work only. Chat, explanations and new code do not get faster this way.
- One PC, one llama.cpp release, six tasks, three files, English comments, Python only.
- The 100 line is crossed by the smallest model, which makes many mistakes. Check every edit with a diff.
- Writing speed leaves out reading the prompt, which grows with the file.
- We started no other program for the test, but the PC was not fully idle: the chat app used to run and follow the test
  was open and in use, and two launches saw 36 and 60 percent processor load beforehand. With a game engine open the
  numbers would likely be lower (not tested).

## 7. What we claim, and what we do not

We claim: on this PC, Qwen2.5-Coder-1.5B writes above 100 tokens per second (writing speed, not counting the prompt) on
some code edits when llama.cpp's n-gram speculation is on. We do not claim a new method, a speed-up of ordinary writing, 100 tokens per second for a larger Qwen
model, or that the edits can be trusted without checking.

## 8. Next

Test ordinary source files and more edits, and find the strongest model whose reading speed is high enough. Splitting
the work (the model returns only the changed lines) may save more time than any speed-up, since most of the wait is
rewriting text that did not change. Neither is tested.

![A demonstration run](../benchmarks/session2/exp_100q/demo.png)

The picture is one more run of the one correct task, made for sharing (28 and 139 tokens per second,
[log](../benchmarks/session2/exp_100q/demo_runs.jsonl)). It is not part of the test.
