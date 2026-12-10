# Qwen past 60 tokens per second in a real chat on a CPU: a trimmed output head and Qwen3.5's own draft layer

Project: Crack the CPU
Hardware: AMD Ryzen 7 5700G, 16 GB DDR4-3200, no graphics card used
Date: 10 December 2026

## Abstract

The owner asked for a Qwen model that writes at least 60 tokens per second in a real chat on this PC. Qwen3.5-0.8B
did it. Stock, it wrote 51.0 tokens per second in our chat test (8 prompts, 3 rounds, the server's own timing). With
an output head trimmed to the 121,929 tokens that our English, code and European-language texts use, it wrote 60.5,
and 64.5 with Qwen3.5's own multi-token-prediction (MTP) layer drafting one token ahead. That trim changed almost nothing we
could measure: all eight test chats came out byte for byte the same as with the full head in the same program, the top
token stayed the same at 99.97% of the scored positions of our answer-shift text (1 change in about 3,060), and it scored
45 of 90 test questions against 43 for the full head in the same program and 40 for the official program. A harder trim to 65,536 rows was faster (65.7, and 71.5 with MTP) but
broke the model: 22 of 90. On the smarter Qwen3.5-4B, MTP alone made it 1.5 to 1.6 times as fast (12.1 to 18.3 tokens
per second in a quiet run), and MTP with the 121,929-row head 1.87 times in a second, noisier run, with the same text as MTP with the full head in
the same program. The trimmed head is a
session2 patch to llama.cpp; MTP is part of llama.cpp b13024, and we worked around one interaction between the two
with a setting.

Labels: **measured** (our PC, from files in this repository) and **calculated** (arithmetic on measured numbers).

## 1. Why small Qwen3.5 models are slow on this PC

On this PC a model writes at most as fast as it can read its weights from memory (paper 1). For every token, Qwen3.5
reads its layers and its output head, the table that scores all 248,320 tokens of its vocabulary. The vocabulary is so
large that the head is a big share of the small models (measured from the file headers):

| model (Q4_0 file) | layers | output head | head share |
|---|---|---|---|
| Qwen3.5-0.8B | 289.3 MB | 208.6 MB | 42% |
| Qwen3.5-2B | 790.2 MB | 417.2 MB | 35% |
| Qwen3.5-4B | 2062.3 MB | 521.5 MB | 20% |

## 2. Two levers

**A trimmed output head.** Most of the 248,320 tokens are words and pieces of scripts that an English, code or
European-language answer never uses. We keep N rows of the head, copied byte for byte, and skip the rest. Every kept
token gets exactly the score the full head would give it; a skipped token can never be written. This is the same patch
as our SmallThinker pruned head (README result 11), extended to Qwen3.5. The kept lists use the same recipe as before
(the "v3" list: special tokens, punctuation, digits, short pieces, case variants, then the most frequent tokens of 19 text
and code corpora). We tested 65,536, 98,304 and 121,929 rows; 121,929 is every token seen in any corpus plus the forced
classes.

**MTP self-speculation.** Qwen3.5 ships with one extra layer trained to guess the next token. llama.cpp b13024 can use
it as a draft (`--spec-type draft-mtp`): the extra layer guesses one to three tokens, and the full model checks them in
one batch. We did not write this; we only measured it.

**A problem we found and worked around.** With the trimmed head, MTP drafts with one draft token were accepted only 35 to
40% of the time instead of about 67% (16 to 27% with two or three drafts). The server picks the draft token inside the compute graph by default, and that step read the trimmed head's row
numbers as token ids. Turning it off (`--no-spec-draft-backend-sampling`) brought acceptance back: 69% in the pilot with one draft (55% with
two), 73 to 76% in the formal runs. The patch itself does not handle in-graph sampling; the setting is required.

## 3. Setup

- llama.cpp release b13024. Stock cells: the official Windows CPU build. Trimmed-head cells: our build of the same
  release with the patch (`patches/llama-b13024-pruned-head-qwen35.patch`), same build settings as our other builds.
- Models: unsloth/Qwen3.5-0.8B-MTP-GGUF, -2B- and -4B-, the Q4_0 files (they keep the MTP layer). Hashes in
  `benchmarks/session2/exp_q35/SOURCES.md`.
- Chat test: `llama-server`, one slot, 5 threads, greedy, at most 256 new tokens, thinking off, eight prompts written
  before the run (code, explanation, a word problem, an email, a list, a table, Spanish, JSON). The 4B configurations got
  the first four prompts. Three rounds, the configuration order shuffled in every round. Speed is the server's own
  `predicted_per_second` for each reply (writing speed; reading the prompt is not included). This PC has a user setting
  that switches on n-gram speculation in every server; we removed it from the server's environment, so "plain" is plain.
- `llama-bench` test: our usual blocked, randomized A/B run (4 threads, 128 tokens, 3 repeats per launch, 5 blocks).

```powershell
# the fastest chat setting that keeps the answers on the 0.8B (121,929-row head + MTP, one draft token)
llama-server -m q08-p121929.gguf -t 5 -tb 5 -td 5 -c 4096 -np 1 --spec-type draft-mtp --spec-draft-n-max 1 --no-spec-draft-backend-sampling
```

## 4. How we got there

Pilot runs, one launch each (measured), chose the thread counts and the cells of the formal runs. Rules for the formal
runs were written before their data (`benchmarks/session2/exp_q35/README.md`).

| step | result |
|---|---|
| Stock 0.8B, thread sweep (`llama-bench`) | 4 threads best: 56.2 tokens/s |
| Trimmed head 65,536 / 98,304 / 121,929 rows | 73.9 / 70.1 / 66.0 |
| MTP on the stock 0.8B in a chat | slower: 42.7 against 50.9, because every draft token read the full 209 MB head |
| MTP with the trimmed draft head | acceptance fell to 35-40% with one draft (16-27% with more): the problem above |
| After the fix | 69.0 against 65.7 plain (5 threads) |
| 4B and 2B with both levers | 4B 11.8 to 21.4, 2B 24.3 to 37.7 (one prompt each) |

## 5. Results (measured)

### Real chats (the goal)

Rule written before the data: a configuration passes 60 if the mean of all its replies is at least 60.0 and so is the
mean of every round.

| model, setting | replies | mean tokens/s | round means | lowest and highest reply | passes 60 |
|---|---|---|---|---|---|
| 0.8B stock | 24 | 51.0 | 50.8, 51.1, 51.1 | 49.7 to 51.8 | no |
| 0.8B, head 121,929 rows | 24 | **60.5** | 60.6, 60.4, 60.6 | 59.9 to 61.2 | yes |
| 0.8B, head 121,929 rows + MTP (1 draft) | 24 | **64.5** | 65.7, 65.7, 62.2 | 53.5 to 76.2 | yes |
| 0.8B, head 65,536 rows (breaks answers, section 6) | 24 | 65.7 | 66.7, 66.4, 64.0 | 61.3 to 67.5 | yes |
| 0.8B, head 65,536 rows + MTP (1 draft) (breaks answers) | 24 | 71.5 | 70.1, 71.9, 72.4 | 59.4 to 81.7 | yes |
| 4B stock | 12 | 12.1 | 12.0, 12.1, 12.1 | 11.8 to 12.2 | no |
| 4B + MTP (3 drafts) | 12 | 18.3 | 18.1, 18.3, 18.3 | 15.2 to 21.1 | no |
| 4B, head 65,536 rows + MTP (3 drafts) (breaks code, section 6) | 12 | 22.8 | 22.9, 22.8, 22.7 | 19.0 to 25.7 | no |

Speed-ups, per prompt and round (same prompt, same round): 0.8B head 121,929 rows 1.19 times (1.16 to 1.21), with MTP
1.27 (1.04 to 1.51); head 65,536 rows 1.29 (1.20 to 1.34), with MTP 1.40 (1.16 to 1.62). 4B: MTP alone 1.51 (1.25 to
1.74), with the 65,536-row head (which breaks code, section 6) 1.89 (1.57 to 2.13).

These compare our patched build with the official program, so part of each gain can be the build itself: in the
`llama-bench` run below, our build with the head switched off was 7.3% faster than the official program on the same
weights (not clear by our rule). The chat run had no head-off cell, so we cannot split the chat gain exactly.

MTP acceptance: 73 to 76% of drafted tokens on the 0.8B (1 draft), 69 to 73% on the 4B (3 drafts).

18 of 156 replies began with the machine more than 30% busy (median 10%). Every configuration gave the same text in all
three rounds.

**The 4B with the 121,929-row head (a second run).** After the question tests showed that the 65,536-row head breaks the 4B's code
answers (section 6), we ran the 4B again with the 121,929-row head, same protocol (rule written before the run). This run
was noisy: the machine was 37% busy on median before a reply, and 40 of 60 replies began above 30%, so every speed in it is
lower than in the first run (stock 9.8 against 12.1). Compare the rows with each other, not with the table above:

| 4B setting (second run) | mean tokens/s | round means | against stock, same prompt and round (range) |
|---|---|---|---|
| stock | 9.8 | 9.4, 10.0, 9.9 | |
| + MTP (3 drafts) | 15.7 | 15.4, 16.1, 15.7 | 1.61 times (1.32 to 2.06) |
| our build, head off, + MTP | 15.4 | 15.6, 15.0, 15.6 | 1.58 times (1.23 to 1.99) |
| head 121,929 rows | 10.9 | 10.6, 11.1, 11.0 | 1.11 times (1.08 to 1.17) |
| head 121,929 rows + MTP (3 drafts) | **18.2** | 16.8, 19.0, 18.9 | 1.87 times (1.25 to 2.25) |

MTP acceptance was 73 to 74% (ratios in `ratios_chat20261210T121819.txt`). The trimmed head with MTP wrote the same text as the full head with MTP in the same program
in all 12 replies. If the 1.87 times held on a quiet machine, the 4B would write about 22.5 tokens per second
with the 121,929-row head (calculated from the first run's 12.1; not measured).

### `llama-bench`

| cell | mean tokens/s (5 launches) | against stock | verdict by our rule |
|---|---|---|---|
| 0.8B stock | 52.0 | | |
| 0.8B same program, head switched off | 55.8 | +7.3% | not clear (control) |
| 0.8B head 65,536 rows | 70.0 | +34.6% | clear |
| 0.8B head 98,304 rows | 65.7 | +26.2% | not clear (ranges overlap) |
| 0.8B head 121,929 rows | 62.9 | +20.9% | not clear (ranges overlap) |
| 2B stock / head 65,536 rows | 26.2 / 32.7 | +24.6% | clear |
| 4B stock / head 65,536 rows | 11.6 / 13.5 | +16.4% | not clear (interval excludes zero, ranges overlap) |

This run was noisy: five of 45 measured launches began with the machine 37 to 59% busy, one of them a 0.8B stock launch
(49.9, at 52%); the slowest 0.8B stock launch (42.3) began at 28%. The chat run is the cleaner evidence.

## 6. What it costs

**Same top token on our answer-shift text** (12 chunks of 512 tokens; llama-perplexity scores the second half of each chunk, about 3,060 positions; the
reference is the same program and file with the trimmed head switched off, so only the head differs). KL divergence is infinite by construction (a
dropped token has probability zero), so the measure is how often the full model's top token is kept:

| change | 0.8B: same top | 4B: same top |
|---|---|---|
| control: the official program instead of our build (no head change) | 98.20% | 98.27% |
| head 121,929 rows | **99.97%** | not run |
| head 98,304 rows | 99.58% | not run |
| head 65,536 rows | 96.73% | 95.92% |

By the rule we wrote before the data, the 121,929-row head passes the first half of "free" (at least 99.9%), the
98,304-row head is "usable with a stated cost" (at least 99.5%), and the 65,536-row head "changes answers".
Switching from the official program to our own build of the same release moves the answers more than the
121,929-row head does.

**Same text, head by head** (one round of the eight chat prompts, the same program with the head switched off as the
reference):

| change | replies with byte-identical text |
|---|---|
| 0.8B head 121,929 rows | **8 of 8** |
| 0.8B head 65,536 rows | 2 of 8 |
| 0.8B our build against the official program (no head change) | 1 of 8 |
| 4B head 65,536 rows | 0 of 4 |
| 4B our build against the official program (no head change) | 1 of 4 |

MTP itself, on the 4B with the 65,536-row head (MTP against plain, same file and program): 1 of 4 identical.

So in our chat test the 121,929-row Qwen3.5-0.8B wrote exactly the text of the untrimmed model in the same program, at
60.5 tokens per second against 51.0 for the official program.

**30-question tests** (30 GSM8K math, 30 HumanEval code, 30 IFEval instruction questions, no thinking, the paper 2
method; the test server ran 6 requests at once and, like paper 2, inherited this PC's n-gram speculation setting):

| model, setting | math | code | instructions | total of 90 | answers cut at the length limit |
|---|---|---|---|---|---|
| 0.8B, official program | 13 | 12 | 15 | 40 | 11 |
| 0.8B, our build, head switched off | 15 | 14 | 14 | 43 | 17 |
| 0.8B, head 121,929 rows | 18 | 12 | 15 | **45** | 16 |
| 0.8B, head 65,536 rows | 6 | 5 | 11 | **22** | 31 |
| 0.8B, head 65,536 rows + MTP | 9 | 5 | 12 | 26 | 28 |
| 4B, official program | 28 | 28 | 24 | 80 | 0 |
| 4B, head 121,929 rows | 28 | 27 | 25 | **80** | 2 |
| 4B, head 65,536 rows | 28 | 12 | 23 | **63** | 3 |

Our rule, written before the data, calls a head "free" if the same top is at least 99.9% and the total is within 2 points
of stock. The 121,929-row head passes the first half. Its total is 45: 2 above the same program with the head switched
off, and 5 above the official program, which the rule as written ("within 2") did not foresee. We read this as no
measured loss, inside the noise of 30 questions, and do not call it free by the letter of the rule. The
65,536-row head is not usable: the 0.8B fell from about 40 to 22, mostly answers that ran into the length limit, and the
4B's code score fell from 28 to 12. The 4B with the 121,929-row head scored 80, the same total as the official program (its
test was paused at about 12:39 to free memory for other work and resumed at about 14:37; the harness continues from finished
items); its chat texts matched the full head in all 12 replies.

**Tokens the stock model actually writes.** We re-tokenized the stock models' chat replies (round 1) and counted how many
of their tokens each list keeps:

| list | 0.8B: tokens kept (1,411) | replies that need a dropped token | 4B: tokens kept (883) | replies |
|---|---|---|---|---|
| 65,536 rows | 94.9% | 7 of 8 | 95.9% | 4 of 4 |
| 98,304 rows | 99.0% | 4 of 8 | 98.5% | 2 of 4 |
| 121,929 rows | 100% | 0 of 8 | 100% | 0 of 4 |

So the 65,536-row head changes most answers: about 1 token in 20 that the stock model writes cannot be written. The
121,929-row list kept every token of these 12 replies. The re-tokenized text is close to, but not always the same as, the
tokens the model wrote.

**Same text?** With greedy decoding, speculation is meant to give the model's own text. Here it did not, always: MTP
kept the plain text in 9 of 24 replies (0.8B, 65,536 rows), 3 of 24 (121,929 rows) and 3 of 12 (4B stock). The first
difference came 19 to 620 characters in, as a different but similar wording ("Maya receives" against "Maya gets"). Our
reading is that checking several tokens in one batch gives slightly different rounding than one token at a time, and
near-ties flip; we did not prove it. The trimmed-head files also differ from stock from early on, but that comparison
mixes the head with the change of program (our build against the official one); the control is in section 6.

## 7. What 100 tokens per second would take

Calculated from the measurements above, for the setting that keeps the answers (121,929 rows). Plain, it writes 60.5 tokens
per second in a chat, 16.5 ms per token. Its weights are 391 MB (289 MB of layers plus a 102 MB head), about 10.6 ms to
read at 37 GB/s. The same file ran 62.9 on average in the formal `llama-bench` run (15.9 ms, 4 threads, no sampling) and
66.0 in a pilot (15.2 ms); the chats used 5 threads. So roughly 0.6 to 1.4 ms is the server around the model, and 4.6 to
5.3 ms is work inside the model that is not reading weights (Qwen3.5's linear-attention layers, many small steps and the
threads waiting for each other; not profiled). 100 tokens per second is 10 ms per token, so it needs
all three to shrink:

- Sampling inside the graph instead of on the host for the main model (it is on by default only for drafts): could save
  most of the 0.6 to 1.4 ms. Not tested; it needs the trimmed head to place its scores inside the graph.
- More accepted drafts: one draft token is the best setting on the 0.8B because checking a batch costs about 1.6 times a
  single step here; on the 4B three drafts were best.
- Fewer bytes: the layers in 3 bits instead of 4 would save about 70 MB (2 ms), with an answer cost we have not measured.
  A smaller head is not the way: the 65,536-row head saved 47 MB and broke the answers.

The 4B will not reach 100 on this PC: it reads about 2.3 GB per token even with the trimmed head, which caps
plain writing near 16 tokens per second; its best measured setting with the 121,929-row head (80 of 90 questions, like the official program; no same-top test for
the 4B; its 12 chat texts matched) is 18.2 in a noisy run, about 1.9
times stock.

## 8. Limits

- One PC, one run of each formal test, eight prompts, greedy decoding, 256 tokens per reply, an empty chat.
- The trimmed head is an English, code and European-language head: text that needs a dropped token (other scripts, rare
  identifiers, some emoji) comes out different.
- The two exact kept lists we timed are not published: one of the 19 corpora (AutoMapper, C#) has unclear licence terms,
  as for the SmallThinker tiered head. The published lists leave that source out; they differ from the timed lists by
  246 ids (65,536 rows), 266 ids (98,304) and 191 / 42 ids (121,929 against 121,780).
- MTP did not keep the plain text in most replies; see section 6. The 4B's second chat run was noisy (machine 37% busy on
  median); its 30-question test with the 121,929-row head ran in two parts (paused and resumed).

## 9. Reproduce

Scripts, specs, raw data and the summaries are in `benchmarks/session2/exp_q35/`; the patch is in `patches/`. Recreate the
session2 folder layout first (see `benchmarks/session2/README.md`), then from the project root:

```powershell
# patch a copy of the b13024 source (exp_prune\apply_patch.py, then apply_patch_q35.py and apply_patch_q35_mtp.py) and build it
powershell session2\exp_q35\build_prunedq.ps1
# trimmed files from the published kept lists (noam\keep3_131072.txt holds 121,780 ids; the timed lists are withheld)
python -I session2\exp_q35\gguf_add_pruned_head_q35.py models\qwen35_mtp\Qwen3.5-0.8B-Q4_0.gguf session2\exp_q35\noam\keep3_131072.txt session2\models_q35\q08-p121929.gguf
# the two timing runs and the summary
python -I session2\exp_q35\speed_ab_s2.py session2\exp_q35\spec_q35.json
python -I session2\exp_q35\chat_bench.py session2\exp_q35\chat_cfg.json session2\exp_q35\chat_runs.jsonl
python -I session2\exp_q35\analyze_chat.py <run id>
```

`build_keep_q35.py` (which rebuilds the lists) also needs the corpora and `exp_list3/build_keep3.py` of session2's kept list
v3, which are not in this package (see `results/session2_sources.md`).
