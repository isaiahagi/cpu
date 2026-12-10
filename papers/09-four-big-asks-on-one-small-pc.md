# Four big asks on one small PC: gpt-oss-20b, Qwen4-35B-A3B, DeepSeek-R1 and Gemma 4 12B on a CPU

Project: Crack the CPU
Hardware: AMD Ryzen 7 5700G, 16 GB DDR4-3200, no graphics card used
Date: 10 December 2026

## Abstract

The owner set four targets for this PC: run gpt-oss-20b at all (0 to 10 tokens per second is fine), Qwen4-35B-A3B at 20
or more, a DeepSeek-R1 model at 80 to 100, and Gemma 4 12B at 90. One was reached and passed: gpt-oss-20b writes 11.6
tokens per second in a real chat, 12.8 with its EAGLE-3 draft model. The other three were not. Gemma 4 12B writes 5.2,
and 13.2 with its own MTP draft model, which kept the text the same (2.57 times as fast). Qwen4-35B-A3B writes 11 to 12;
it looked short of memory in a first pilot, and we built a way to keep only its most used experts, but in the formal run
the full model was as fast as the trimmed one, so memory was no longer the limit (we did not profile what is).
DeepSeek-R1-Distill-Qwen-1.5B writes 36.4 in one chat and 39.1 with a trimmed head (n-gram speculation drafted nothing);
it passes 100 only as the total of many chats at once (161 to 166 tokens per second over 16 chats, about 10.7 each). For
Gemma at 90 the arithmetic of this PC's memory speed said no before any run. For R1 at 80 it allowed about 81 only with
2-bit layers and a harder trim of the head; the 2-bit file we tried was slower than the 4-bit one in a pilot.

Labels: **measured** (our PC, from files in this repository) and **calculated** (arithmetic on measured numbers).

## 1. What the arithmetic said first

A model writes at most as fast as it reads the bytes it needs for one token (paper 1; our model: milliseconds per token =
megabytes / 37 + 1.04). We read each file's header and wrote the ceilings down before the speed runs
(`benchmarks/session2/exp_targets/README.md`; the gpt-oss row and the 2-bit R1 row were read from their headers after the
rules were written, before their pilots; the rules had estimated about 340 MB of 2-bit layers, the file we used has 508 MB):

| model (file) | read per token (from the header) | plain ceiling (calculated) |
|---|---|---|
| DeepSeek-R1-Distill-Qwen-1.5B (ggml-org Q4_0, 1.07 GB) | 929 MB (layers 738, head 191) | 38 |
| same, 2-bit (unsloth UD-IQ2_XXS, 0.77 GB) | 668 MB | 52 |
| Qwen4-35B-A3B (unsloth UD-IQ1_S, 21.3 GB in 2 parts) | about 1.8 GB: 8 of 256 experts per layer, dense parts, head; an 11.5 GB n-gram table is read only a few rows at a time | about 20, if the part every token can touch (about 9.4 GB) stays in memory |
| gpt-oss-20b (ggml-org MXFP4, 12.1 GB) | about 2.6 GB: 4 of 32 experts, 8-bit attention and head | about 14, if it fits in memory |
| Gemma 4 12B (unsloth QAT UD-Q4_K_XL, 6.7 GB) | about the whole file | about 5 |

Gemma 4 12B at 90 would need about 600 GB/s of memory reads; this PC measures 41.7. R1 at 80 in one chat needs at most
about 424 MB per token; the 1.5B reads 929 MB at 4 bits. In a pilot (one launch, 2 prompts, 160 tokens) the 2-bit file
wrote 27.7 and 26.7 tokens per second against 30.2 and 31.8 for the 4-bit file, and 29.5 and 28.1 with a 65,536-row head:
its formats cost more processor work than they save in reading, so it was not run formally.

## 2. Setup

Same chat protocol as papers 7 and 8: `llama-server`, one request at a time, greedy, thinking off where the model allows
it (gpt-oss: reasoning effort low), 200 tokens, the first 3 of our 8 prompts for the slow models and all 8 for R1, 2 rounds
in shuffled order, an untimed warm-up request per launch, the server's own timing, this PC's n-gram setting removed unless
a configuration sets speculation itself. Free memory was recorded after each reply. llama.cpp b13024, official build
unless noted; the session2 build adds the trimmed head and the Qwen4 expert switch (`patches/`).

## 3. Results (measured, formal run)

| model, setting | mean tokens/s | round means | lowest and highest | drafts accepted | target |
|---|---|---|---|---|---|
| gpt-oss-20b | 11.6 | 10.7, 12.5 | 9.7 to 12.8 | | run: **yes** |
| gpt-oss-20b + EAGLE-3 draft (3 tokens) | **12.8** | 13.1, 12.6 | 10.3 to 15.7 | 63% | |
| Gemma 4 12B | 5.2 | 5.2, 5.2 | 5.1 to 5.2 | | 90: no |
| Gemma 4 12B + its MTP draft (3 tokens) | **13.2** | 13.2, 13.3 | 10.9 to 14.4 | 75% | |
| Qwen4-35B-A3B, official program | 11.1 | 10.7, 11.6 | 10.3 to 11.8 | | 20: no |
| Qwen4, 160 of 256 experts kept | 10.6 | 10.5, 10.8 | 8.8 to 11.6 | | |
| Qwen4, 160 experts, 12 threads | 9.8 | 9.8, 9.8 | 9.7 to 10.0 | | |
| Qwen4, 160 experts + its MTP draft (2 tokens) | **11.9** | 11.4, 12.4 | 10.3 to 13.1 | 71% | |
| R1-Distill-Qwen-1.5B, official program | 36.4 | 36.4, 36.5 | 36.1 to 36.8 | | 80 in one chat: no |
| R1, trimmed head (91,349 rows), pinned threads, greedy-only chain | **39.1** | 38.4, 39.8 | 34.6 to 41.2 | | |
| same + n-gram speculation (`ngram-mod`) | 40.1 | 39.5, 40.7 | 38.0 to 42.1 | none drafted | |

Per prompt and round: Gemma's MTP draft 2.57 times (2.12 to 2.80) with the same text in 6 of 6 replies; gpt-oss's
EAGLE-3 draft 1.12 times (0.86 to 1.45), same text in 2 of 6; Qwen4's MTP 1.13 times (1.06 to 1.18), same text in 2 of 6;
R1 trimmed head 1.07 times. The n-gram setting drafted no token in any of its 16 replies (no draft counts in the server's
timings) and wrote the same text in 16 of 16; its 40.1 against 39.1 is run-to-run variation, not speculation.
16 of 96 replies began with the machine more than 30% busy (median 10%). Free memory after a reply went as low as 34 MB
(gpt-oss), 87 MB (Gemma with its draft) and 445 MB (Qwen4, official program).

**R1, many chats at once** (`r1/r1_parallel.py`, the paper 6 / REACHING_100 method: 32 prompts, 200 tokens each, 8 threads,
2 launches per setting; the combined speed is never the speed of one chat):

| R1 setting | chats at once | combined tokens/s (2 launches) | each chat |
|---|---|---|---|
| official program | 1 | 32.8, 32.8 | 33.0 |
| official program | 8 | 122.0, 123.6 | about 16 |
| official program | 16 | 161.5, 165.6 | about 10.7 |
| trimmed head (91,349 rows) | 16 | 163.1, 162.9 | about 10.7 |

## 4. Qwen4: memory, then arithmetic

The first pilot (one launch; Brave and Discord already closed, OneDrive still running with about 0.9 GB) gave 7.8 and 8.2 tokens per second with 1.0 to 2.0 GB free after the replies; its MTP launch left only 92 to 216 MB free;
an earlier thread sweep was flat (9.2, 10.1, 10.1 at 4, 6, 8 threads). That pointed to memory pressure: the about 9.4 GB
that tokens touch barely fits next to everything else.

We counted how often each of the 256 experts per layer is picked (llama.cpp's `llama-imatrix` on 32,768 tokens of chat,
code, math training text and news; no test text). Use is uneven: the 160 most used experts take 87.5 to 94.7% of the
picks per layer, the 192 most used 94.9 to 98.1%. A copy of the first file part stores each expert's rank (the second part
is a hard link, so no extra disk), and a two-line patch drops experts below rank K when `LLAMA_EXPERT_KEEP=K` is set; the
router then picks its 8 experts from the kept ones.

In a pilot (one launch, 2 prompts) keeping 128, 160 or 192 experts gave 11.7 to 11.9 tokens per second with 1 to 4 GB of
memory left free, and the same build with all 256 experts 7.7 and 10.0. But in the formal run the full model also wrote 11.1, with 445 MB free, and keeping 160 experts was not
faster (0.95 times). More threads did not help either (9.8 at 12 threads). We closed OneDrive between the first pilot and the later runs, so part of the rise from about 8 to about 11 may be that
memory, not the expert switch. Once it does not page, we think Qwen4 is limited by
the processor's work per token (not profiled): its experts are stored in 1.6-bit formats that are slow to unpack, and it
has large dense layers. The expert switch helps when memory is short; it did not lift the speed limit here. We did not measure what
dropping experts does to its answers (the planned check was not run), and its text differed from the full model's in all
6 replies (different programs too).

### Where Qwen4's time goes (measured after the formal run)

To check that reading, we ran our per-operation profiler build (paper 3; llama.cpp b13024 with `GGML_CPU_OPPROF=1`,
official model file, all 256 experts, 6 threads, 48 tokens, the first 4 skipped). Instrumented it wrote 8.7 tokens per
second, 109 ms per token on thread 0 (`benchmarks/session2/exp_targets/qwen4/profile/opprof_qwen4_t6.jsonl`):

| part of the model | compute ms per token | share |
|---|---|---|
| experts (`MUL_MAT_ID`, 1.6-bit formats) | 42.6 | 39% |
| attention weights | 22.2 | 20% |
| shared-expert and other feed-forward weights | 9.8 | 9% |
| output head (286 MB) | 8.7 | 8% |
| other weights (hyper-connections, indexer) | 8.0 | 7% |
| linear-attention steps (`GATED_DELTA_NET`) | 3.0 | 3% |

The experts' part reads about 245 MB per token (calculated from the header: 8 of 256 experts in 40 layers) in 42.6 ms,
about 6 GB/s, while the output head reads 286 MB in 8.7 ms, about 33 GB/s. So the experts are limited by unpacking their
1.6-bit formats, not by memory. And the dense parts alone, about 1.6 GB per token, need about 43 ms at 37 GB/s: even with
free experts, this file would stay near 20 tokens per second on this PC. A trimmed head (the vocabulary is Qwen3.5's, so the
lossless list of paper 7 fits) would save at most about 4 ms.

## 5. Limits

- One formal run per target, 2 rounds, 3 prompts for the slow models; their round means differ by up to 1.8 tokens/s.
- Rules we wrote before the data and did not follow: a quality number with every Qwen4 speed (the planned answer-shift and
  GSM8K check of the expert switch was not run) and a GSM8K number for the R1 trimmed head (not run). gpt-oss-20b "runs"
  was defined as three 256-token replies; the formal run used 200 tokens. Free memory was to be recorded before each launch
  and runs under 1 GB marked; we recorded it after each reply only.
- The R1 total speed is many chats at once; each chat gets about 10 to 16 tokens/s.
- Free memory was tight for gpt-oss-20b and Gemma with its draft model (under 100 MB after some replies).

## 6. Reproduce

Scripts, configs and raw data: `benchmarks/session2/exp_targets/` (formal run `formal_cfg.json`, `chat_bench.py`; Qwen4
tools in `qwen4/`; R1 parallel run in `r1/`).
