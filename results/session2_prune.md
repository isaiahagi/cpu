# session2: pruned-vocabulary output head (keep N of 151,936 head rows, byte for byte)

**Result: 73.7 tokens/s with 65,536 kept rows (MEASURED in run prune20261207T010456, +19.2 percent against the same program with the pruned head off, clear). The same file ran at 75.7 tokens/s in a later run, gap20261207T013106 (`results/session2_gap.md`). By its rule, list v2 at 65,536 rows is "usable only with a stated cost" only by the narrowest margin, and it is never a candidate:**
- **On the chat (gen) set the top token is kept at 99.519 percent with one junk answer included and 99.4997 percent without it (32 misses in 6,396 steps). That is just below the rule's own 99.5 percent bar: by that bar the list fails by one position (31 misses would be allowed).**
- **List v2 was made after looking at list v1's misses on that same set.**

The other costs:
- The full model's top 40 tokens are all kept at only 84.3 percent (text) and 59.5 percent (chat) of steps. So sampled output (llama.cpp's default chain starts with top-k 40) meets a missing token among the top 40 at about 16 percent (text) and 40 percent (chat) of steps. All three 30-question tests of the main project were greedy.
- The model is very unlikely to write Chinese or other non-Latin scripts. This is CALCULATED from the list, not measured: 41 of 25,619 Chinese-character tokens are kept, 45 of 4,122 Cyrillic, 22 of 3,634 Arabic, 0 Hebrew, 0 Thai; all 256 single-byte tokens are kept, so any text can still be spelled one byte at a time.
- [Added 2026-12-07 after the speculation sweep, `results/session2_speculation.md`:] It miscopies identifiers that are outside its kept list, in Python as well as Roblox Luau and JSON. MEASURED with the head on (v2 program, one prompt each, 6 requests):
  - Luau script prompt: `FindFirstChild("Coin")` where the script says `FindFirstChild("Coins")`, among other changes (`benchmarks/session2/DISCLOSURES.md` item 32);
  - JSON edit: seven keys renamed that it should have copied (for example `max_players` became `max_users`, `difficulty` became `diff`) and one key invented (`harbor_diff`);
  - Python code prompt: `summarize_order` for `summarize_orders`, and the keys `"Quantity"` and `"Discount"` for `"quantity"` and `"discount"` (the code would raise a KeyError);
  - Python refactor: `monthly_payout` for `monthly_payment`, and the second function left out.
  - Outside the 65,536 kept rows: 10.3 percent of the Luau prompt's tokens and 13.3 percent of the official program's answer tokens (for example `Coins`, id 69602, `FirstChild`, id 85661, and the tab-indented `\tlocal`), and 1.2 to 1.6 percent on the two Python prompts.
  - Likely cause (post-hoc check, not tested by restoring the tokens): these identifiers were rare in the four sources of the list, Python among them (`benchmarks/session2/DISCLOSURES.md` item 32).
- In the main project's 30-question tests (greedy), the pruned head answered fewer questions correctly (below).
- It needs a patched llama.cpp (our MSVC build) and a new model file 82.8 MB bigger than the original.

Machine: Ryzen 7 5700G, 16 GB DDR4-3200, Windows 11, CPU only. Model: SmallThinker-4B-A0.6B Q4_0 (Q6_K output head). Programs: llama.cpp b13024 with our patch (`patches/llama-b13024-pruned-head.patch`), built with MSVC; the official b13024 build as a reference. Files: the original `models/SmallThinker-4B-A0.6B-Instruct.Q4_0.gguf` (2,472,877,152 bytes) and the pruned files (2,555,714,752 bytes for 65,536 rows, 82.8 MB bigger; 2,514,296,000 bytes for 32,768 rows). Work done on 2026-12-07, 00:45 to 01:16.

Labels: MEASURED (run here, raw file named), CALCULATED (arithmetic from measured inputs), CLAIMED (someone else says so), SOURCE-READ (read in source code, nothing run).

## Idea

The output head is 151,936 rows x 1536 weights in Q6_K: 191 MB, about 35 percent of the bytes read per generated token (MEASURED by the main project, `results/opprof_summary.md`). Much of the vocabulary is tokens an English or code answer almost never uses. Keep only N rows. The kept rows are copied byte for byte, so each kept token's logit comes from the same bytes and the same kernel as in the full head. Dropped tokens get the logit minus infinity: they can never be written.

What stays exactly the same (reasoning, checked by the online test below):
- Greedy output, at every step where the full model's top token is kept.
- Default sampled output, at every step where the full model's top 40 tokens are all kept (llama.cpp's default chain runs top-k 40 first).

What changes: any step where the full model's top choice is a dropped token. That is the quality cost, and it can be counted per step. Once the top token is dropped, the text diverges from the full model's text.

## Calculated speed (model `ms = MB / 37 + 1.04`)

One row is 1260 bytes, so the head is N x 1260 bytes.

| N kept | head MB | MB per token | tokens/s (CALCULATED) |
|---|---|---|---|
| 151,936 (full) | 191.4 | 551 | 62.8 |
| 49,152 | 61.9 | 421.5 | 80.5 |
| 32,768 | 41.3 | 401 | 84.2 |
| 24,576 | 31.0 | 390.6 | 85.5 |
| 16,384 | 20.6 | 380 | 88.3 |
| 8,192 | 10.3 | 370 | 90.6 |

## How the kept set is chosen (`build_keep.py`)

Token counts on text that is not in any test set, from four sources: chat (Stanford Alpaca and Databricks Dolly 15k), math (the GSM8K **train** split; the KL text uses the test split; GSM8K is also the family of the main project's math test), Python (the standard library sources of the local Python install, Python 3.13), and C code (llama.cpp b13024 sources, without the two docs that are part of the KL text). A token's score is the largest share it has in any one source. Always kept: all special and control tokens and the 256 single-byte tokens (549 tokens; header of `keep_*.txt`). The downloaded text is not in this package; only the token ids of the kept lists are (numbers only, no text). Sources and licences: Stanford Alpaca (CC BY-NC 4.0), Databricks Dolly 15k (CC BY-SA 3.0), the GSM8K train split (MIT), the Python standard library and the llama.cpp sources (details in `results/session2_sources.md`). The token counts (`counts.json`) are withheld for now; the console output of the count is included (`count_stdout.txt`).

## Decision rule (quoted from the original README)

When it was written: the author states the rule was written at about 00:45, before any coverage, speed or KL data. The file system cannot confirm it: the README file was created at 01:16:32, after the coverage (00:56) and speed (01:04 to 01:11) data, and was rewritten as a whole. What the files confirm: the speed spec `spec_prune.json` (cells and comparisons) is from 01:00:08, before the first launch at 01:04:58, and the launches ran in the seeded order it gives.

> 1. Offline coverage (`cover.py`, no model run) on the head-study dumps: `data_text` (the project's 12,288-token KL text, every position) and `data_gen` (32 chat prompts, 256 greedy tokens each). All positions count as held out, because the kept set comes from other text.
> 2. Online check with the patched program: `llama-perplexity` against the stored reference logits must show "same top" equal to the offline top1_in on the same text (within rounding of ties). If not, the patch is wrong and no speed result is reported.
> 3. Speed: blocked llama-bench run (same rules as every speed test), the pruned file against the same file with the pruned head switched off (`LLAMA_PRUNED_HEAD=0`, same program), plus the official program on the original file as a reference cell.
> 4. KL divergence is NOT meaningful here (any dropped token with nonzero reference probability gives infinite KL), so the quality numbers are top1_in, top40_in, the dropped probability mass and next_in, and then the 30-question task tests.
>
> - **Candidate (worth the task tests and a report as "pruned head, N tokens"):** the smallest tested N with top1_in >= 99.9 percent AND top40_in >= 99.0 percent on BOTH sets.
> - **Usable only with a stated cost:** top1_in >= 99.5 percent on both sets (greedy differs at up to 1 step in 200).
> - **Fail:** anything worse.
> - Whatever passes, it is reported as an English and code head: the dropped tokens are mostly other scripts, so the model can no longer answer in, for example, Chinese. That is a cost of this variant, stated with every speed number.

top1_in: share of positions whose full-model top token is kept. top40_in: share whose full-model top 40 tokens are all kept. Dropped mass: the full model's probability on dropped tokens, counted over its top 64 tokens only (a lower bound).

Notes on the quoted rule:
- "can no longer answer in, for example, Chinese" is stronger than the data: see the CALCULATED list counts at the top ("very unlikely"; not measured).
- The "usable" tier has no top-40 term. The earlier rule of the head study (`results/raw/session2_head/original_README.md`, line 24) has a tier PROMISING = top-1 >= 99.5 percent and top-40 >= 97 percent at <= 40 MB on both sets. List v2 at 65,536 rows would not meet it (top-40 84.3 and 59.5 percent; head 82.6 MB).
- The `data_gen` set holds 6,652 steps. It holds 33 generated answers, not 32 (one junk answer made from the header line of the prompt file, 256 steps), and answers stop early at the end-of-answer token (correction note under "Disclosures"; `benchmarks/session2/DISCLOSURES.md` items 1 and 3). The table below gives the numbers with and without the junk answer.

## Results

### Patch and build

`apply_patch.py` changes three files of a copy of b13024 (the diff is `patches/llama-b13024-pruned-head.patch`, patch v1; every measurement here used it). The guarded patch v2 (`patches/llama-b13024-pruned-tiered-head-v2.patch`) is described in `benchmarks/session2/README.md`; its checks and timing: `results/session2_tier.md` (checks A, B, C and run tier20261207T031310). `tools/gguf_add_pruned_head.py` adds a tensor `output.pruned` (the kept rows, byte copies) and a metadata array `pruned_head.ids`; everything else in the file is unchanged. With `LLAMA_PRUNED_HEAD=0` the patched program uses the full head. Limits of the patch, the cases that were not tested and build notes are in `benchmarks/session2/README.md` ("The patches"). In short: **patch v1 (the measured one) does not guard backend sampling; do not use it with backend sampling** (`-bs` or `"backend_sampling": true` would return row indices, not token ids).

### Offline coverage (MEASURED with `cover.py`)

text = 12,288 positions (KL text). gen = the chat set: 6,652 greedy steps with the junk answer, 6,396 without it. **The raw output of `cover.py` was not kept by the author.** The numbers come from the original README, except where marked: the full-set v1 gen values and all values without the junk answer were recomputed from the dumps by an independent review (CALCULATED there; the dumps are not in this package, `results/session2_head.md`). The v2 65,536 top1_in values are also in `results/raw/session2_head/results_union_static_pred.txt` (0.99813 and 0.99519).

| list | rows kept | head MB | text top1_in | text top40_in | text dropped mass (mean) | gen top1_in | gen top40_in | gen dropped mass (mean) | gen top1_in without the junk answer |
|---|---|---|---|---|---|---|---|---|---|
| v1 | 8,192 | 10.3 | 91.74% | 3.5% | 9.5% | - | - | - | - |
| v1 | 16,384 | 20.6 | 95.59% | 11.6% | 5.3% | - | - | - | - |
| v1 (timed file) | 32,768 | 41.3 | 98.19% | 28.4% | 2.4% | 93.13% | 9.2% | 6.8% | 93.01% |
| v1 | 65,536 | 82.6 | 99.74% | 70.9% | 0.48% | 98.39% | 53.5% | 1.55% | 98.45% |
| v2 (not timed) | 32,768 | 41.3 | 98.40% | 42.0% | 1.7% | 95.51% | 15.5% | 4.6% | 95.36% |
| v2 | 49,152 | 61.9 | 99.45% | 63.8% | 0.60% | 98.17% | 33.4% | 1.8% | 98.11% |
| **v2 (timed file)** | **65,536** | **82.6** | **99.81%** | **84.3%** | **0.21%** | **99.52%** | **59.5%** | **0.49%** | **99.4997% (99.50)** |
| v2 all ASCII | 94,779 | 119.4 | 99.98% | 74.5% | 0.08% | 99.47% | 58.3% | 0.61% | 99.45% |

- The v1 gen values of the original README (94.9 / 11.1 / 5.1 at 32,768 rows and 98.45 / 54.8 / 1.5 at 65,536, marked "(partial)" there) came from part of the chat set. The table gives the full-set values (with the junk answer, like every other row).
- v2 65,536 rows, offline over all 12,288 positions of the KL text: 99.813 percent (23 misses); chat 99.519 percent (32 misses in 6,652) with the junk answer, which has no misses, and 99.4997 percent (32 misses in 6,396) without it.
- The model's own chat output uses non-ASCII tokens (emoji, Unicode punctuation) often enough that even every pure-ASCII token (94,779 rows) keeps the top token at only 99.47% of gen steps (MEASURED).
- By the rule: no list is a candidate (top40_in is far below 99.0%). **v2 65,536 is "usable only with a stated cost" only with the junk answer counted (offline: 99.81% over all 12,288 text positions, 99.52% of chat steps); without it the chat value is 99.4997%, one position below the bar.** List v1 fails at every size (65,536 rows: 99.74% text, 98.4% chat).
- For comparison (MEASURED by the main project, `results/phase3_head_kld.md`): the Q4_0 head changes the top token at 12% of steps, the Q5_K head at 4.7%.

### Online check (MEASURED; same patched program and file, head off against head on)

`llama-perplexity` on the KL text, batch 512, 8 threads, one sequence. Reference: the same program and file with `LLAMA_PRUNED_HEAD=0` (raw `results/raw/session2_prune/kld/base_p2off.txt`). Pruned head on: **same top 99.690 +/- 0.071 percent on the 6,120 scored positions (online)** (raw `kld/cmp_p2on_vs_p2off.txt`). The offline prediction for exactly these positions (positions 256 to 510 of each of the 24 pieces, 6,120 positions) was **99.690 percent (19 misses)**; that offline number has no saved output file. (The offline figure over all 12,288 positions of the same text is 99.813 percent; the two numbers cover different positions.) So the kept logits are unchanged in this test, and the only changes come from dropped tokens. KL and perplexity are infinite by construction, so they are not reported. By rule 2 the patch is verified for this setting (8 threads, batch 512, one sequence); other settings were not tested (`benchmarks/session2/README.md`).

### Speed (MEASURED, `results/session2_prune_launches.md`, raw `results/raw/session2_prune/prune_launches.jsonl`, run id prune20261207T010456)

`llama-bench`, empty chat, 4 threads, 128 tokens, 3 repeats per launch, 5 blocks, comparisons declared in `spec_prune.json` before the run. No other heavy work ran (a timing lock file kept the other session idle). Machine load, read once just before each launch: median 6%, max 20%.

| cell | program and file | tokens/s mean (range) | vs reference |
|---|---|---|---|
| official-orig | official build; original file | 61.8 (59.5 to 64.4) | - |
| p65k-off | patched build; `st-prune2-65536.gguf` (list v2), pruned head off | 61.9 (59.3 to 63.4) | against the official cell: no difference seen, within 4 percent (61.86 against 61.84, 95% interval -4.1 to +4.1%), not clear |
| p65k-on | patched build; `st-prune2-65536.gguf` (list v2, 65,536 rows), head on | **73.7 (70.8 to 76.5)** | **+19.2% against head off (95% interval +13.9 to +24.5%), clear**; +19.2% against the official program (+13.8 to +24.7%), clear |
| p32k-on | patched build; `st-prune32768.gguf` (**list v1**, 32,768 rows), head on | 81.6 (79.7 to 82.6) | +32.0% against head off (+28.7 to +35.3%), clear; quality fails the rule |

- The timed 32,768-row file is list v1: top token kept at 98.2% (text) and 93.1% (chat). The values 98.4% and 95.5% belong to list v2 at 32,768 rows, which was never timed.
- Warm-up: the runner makes one throwaway warm-up per (program, model) pair. `p65k-off` and `p65k-on` use the same pair, so they shared one warm-up, run with the head off; the head-on launches had no warm-up of their own. The first repeat of the block 2 head-on launch was 65.7, against 72.5 and 70.8 for its other two repeats (`results/session2_prune_launches.md`, launch 14). The launch value is the median of the 3 repeats (70.81); the verdict is unchanged.

CALCULATED, scaled to this run's baseline (61.8 measured against 62.8 modelled): 75.8 for 65,536 rows (measured 73.7, 3% lower) and 82.9 for 32,768 rows (measured 81.6). The extra time per token of the patch was not measured on its own. (The original README's guess, host-side spreading of the logits, is not repeated here: see `results/session2_gap.md` on why the logit copy and scatter alone do not explain the real-text gap.)

Real-text speed of the same pruned file is in `results/session2_gap.md` (run gap20261207T013106, patched build): 70.1 tokens/s greedy and 71.3 sampled (decode only; 68.7 and 69.9 end to end, eval plus sampling), against 75.7 in `llama-bench` in that run (MEASURED). In this run (prune20261207T010456) the same file gave 73.7 in `llama-bench`.

Patch v2 carries this speed over: in run tier20261207T031310 the pruned file ran at 75.78 (v1) and 75.21 (v2), -0.8%, not clear (`results/session2_tier.md`, R6).

### Answer-quality tests (MEASURED by the main project, not part of this package)

`results/phase3_quality_pruned_head.md` (in the main project's results). 30 questions per test, greedy only. The pruned file `st-prune2-65536.gguf` was answered by the patched `llama-server` (MSVC build); the original's answers in that file come from the official build. Correct answers, original against pruned: math (GSM8K) 23 against 20, code (HumanEval) 30 against 29, instructions (IFEval) 25 against 22. That file lists the answers it inspected. During all 30-question runs the user-level environment variable `LLAMA_ARG_SPEC_TYPE=ngram-simple` was set (a setting on the test PC that predates the project). `llama-server` reads it (n-gram self-speculation, the "draft acceptance" lines in its log); `llama-bench`, `llama-completion` and `llama-perplexity` do not, so the speed and coverage numbers in this file are not affected. Sampled output was not tested.

## Failures and dead ends

### List v1, its revision v2, and the later list v3

List v1 used corpus frequency only. At 32,768 rows it was fast (81.6 tokens/s, MEASURED) but kept the top token at only 98.19% (text) and 93.13% (chat) of steps, far below the 99.5% bar. At 65,536 rows it still failed (99.74% text, 98.4% chat). Its first text check went wrong at the first dropped token: the patched program wrote "scintilation" where the full model wrote "scattering" (" scattering" is not in the 32,768 list; `sanity_1.out`, head on, against `sanity_0.out`, head off; commands not recorded). List v1 failed.

List v2 adds every ASCII token without a letter or digit (5,856 tokens) to the forced set. **v2 was made after looking at what v1 missed on the chat set**, so the chat numbers for v2 are tuned on the set they are judged on (disclosure below). v2 at 65,536 rows reaches "usable only with a stated cost" only with the junk answer counted; without it, it misses the bar by one position. No list passes "candidate".

A later list, v3, built from broader text to avoid the misses on capital letters and other languages, also failed its rule: it needs about 91k rows, which is about the speed of the Q4_0 head. It belongs to a later experiment that is not in this package.

Extra: the v3 lists recounted without AutoMapper (one source whose licence terms are unclear) are in `results/raw/session2_keep3_noautomapper/` (`keep3noAM_*.txt`; their token counts are withheld like every token-count table). They are not the list inside the timed and tested tiered file; the exact list is withheld because one source's licence terms are unclear; 281 of 65,536 ids differ. Sources and attribution: `results/session2_sources.md`.

### Certified exact fallback for the pruned head: dead

Idea: keep the 65,536 rows exact, give every dropped row a cheap low-rank preview with a provable upper bound, and read the dropped rows only when the bound cannot prove that the kept winner is the global winner. Result: **0 percent of positions certified at rank 16, 32, 64 and 128** (MEASURED offline, 3,000 test positions per set, `results/raw/session2_head/results_static_65536.txt`). Details in `results/session2_head.md`.

## Disclosures (quoted from the original README)

> List v1 = corpus frequency only. List v2 = v1 plus every ASCII token without a letter or digit (5,856 tokens) forced in. **v2 was made after I looked at what v1 missed on the gen set** (runs of spaces/newlines and punctuation, for example two spaces + two newlines, `]` + two newlines, `.")` + newline). It is a generic token class, not a list of the missed tokens, but the gen-set numbers for v2 are not fully independent of that look.

> - A first check against the official program's reference (`online_p2_65536.txt`) gave same top 96.29%: that mixes the head change with the difference between the official build and my build (perplexity 11.044 vs 11.025 for the unpruned model), the same size as the project's noise controls (96.6 to 97.0%). Not used.

The noise controls are MEASURED by the main project (`results/phase3_kl_controls.md`).

Correction note added to the original README at 02:02 (quoted; one sentence and one clause about an unpublished, in-progress experiment are left out here and marked):

> ## Note added 2026-12-07 02:02 (correction, nothing above rewritten)
> `data_gen` holds 33 answers, not 32: headlab turned the header line of `exp_head/prompts_gen.txt` into one extra prompt (src 0; its answer is a Python script about printing lines). Every data_gen number in this file includes that one extra answer (256 of 6,652 positions at most). [sentence about an unpublished experiment left out] The effect on the gen percentages has not been recomputed here[; clause about the unpublished experiment left out].

The effect has since been recomputed by an independent review (the column "without the junk answer" above).

The original README got a second note at 02:49 about corrections from an independent review. In the package copy its pointer sentence is replaced by a marked line. Those corrections are applied in this document.

## What was not tested

- The patch in other settings: see the list "Untested cases" in `benchmarks/session2/README.md` (other thread counts, `-ub` smaller than `-b`, prompts over 512 tokens, sampled output, logit bias, grammar, LoRA on the output, backend sampling, embeddings, `--no-mmap` or `--mlock`, more than one slot with logits compared).
- Not in this run, tested later: whether the patched program with the head off gives bit-identical logits to a build of the unmodified source made with the same compiler. It does (check A in `results/session2_tier.md`: patch v1 on the original file, and on the pruned file with `LLAMA_PRUNED_HEAD=0`, gave logits files byte-identical to the unmodified MSVC build).
- Prompts in other scripts (the Chinese and other non-Latin statements are CALCULATED from the list only).
- Sampled output in the task tests (all three tests were greedy).
- The extra time per token of the patch on its own.
- Stacking with expert top-3 was only calculated (about 98 tokens/s at 32,768 rows, CALCULATED in the original README); it was not run.
- Speed at long chats (only the empty chat was timed here).

## Files

| package path | original path (session2/) | what it is |
|---|---|---|
| `patches/llama-b13024-pruned-head.patch` | (diff of `src/llama.cpp-b13024-pruned` against `tools/src/llama.cpp-b13024`) | the code change that was measured (patch v1): 3 files, apply inside the b13024 source root; no guards |
| `patches/llama-b13024-pruned-tiered-head-v2.patch` | (diff of `src/llama.cpp-b13024-tiered2` against `tools/src/llama.cpp-b13024`) | patch v2 with guards G1 to G5 (`benchmarks/session2/README.md`); checks and timing: `results/session2_tier.md` |
| `results/raw/session2_keep3_noautomapper/` | the later kept-list experiment's folder (`keep3noAM_*.txt`; counts withheld) | extra: list v3 recounted without AutoMapper (not the list inside the tested tiered file) |
| `benchmarks/session2/exp_prune/apply_patch.py` | `exp_prune/apply_patch.py` | applies the same change to a copy of the source |
| `benchmarks/session2/exp_prune/build_pruned.ps1` | `exp_prune/build_pruned.ps1` | builds the patched programs (llama-bench, llama-perplexity, llama-completion, llama-server) |
| `benchmarks/session2/exp_prune/build_keep.py` | `exp_prune/build_keep.py` | prepares the text, counts tokens, writes the kept lists |
| `benchmarks/session2/exp_prune/download.ps1` | `exp_prune/download.ps1` | downloads the three text sources and the authors' head predictor (third-party files, not in this package) |
| `benchmarks/session2/exp_prune/cover.py` | `exp_prune/cover.py` | offline coverage of a kept list |
| `benchmarks/session2/exp_prune/speed_ab_s2.py`, `spec_prune.json` | same names | blocked speed runner and the declared cells |
| `benchmarks/session2/tools/gguf_add_pruned_head.py` | `tools/gguf_add_pruned_head.py` | makes the pruned model files |
| `results/session2_prune_launches.md` | `exp_prune/report_prune.md` | the speed report (every launch) |
| `results/raw/session2_prune/` | `exp_prune/` | `prune_launches.jsonl`, `run_prune_stdout.txt`, `kld/base_p2off.txt`, `kld/cmp_p2on_vs_p2off.txt`, `online_p2_65536.txt`, `sanity_*`, `count_stdout.txt`, the kept lists `keep_*.txt` (v1) and `keep2_*.txt` (v2), `original_README.md`. Withheld: `counts.json` (licence decision pending) |

## How to reproduce

Set up the folder layout first (`benchmarks/session2/README.md`). From the project root. Steps 1 and 3 to 6 are **reconstructed**: the exact command lines were not recorded (the speed run's spec and runner were).

```powershell
# 1. patched source and build (either apply_patch.py or the patch file gives the same three files)
#    the package copy of build_pruned.ps1 configures with -DLLAMA_USE_PREBUILT_UI=OFF (the build that ran did not;
#    see "Build notes" in benchmarks/session2/README.md)
Copy-Item -Recurse tools\src\llama.cpp-b13024 session2\src\llama.cpp-b13024-pruned
python session2\exp_prune\apply_patch.py session2\src\llama.cpp-b13024-pruned
#    or, inside session2\src\llama.cpp-b13024-pruned:  git apply <package>\patches\llama-b13024-pruned-head.patch
powershell session2\exp_prune\build_pruned.ps1

# 2. kept lists (the package already has the v1 and v2 lists in results\raw\session2_prune; to rebuild them from the text):
powershell session2\exp_prune\download.ps1
cd session2\exp_prune
python build_keep.py prepare
python build_keep.py count
python build_keep.py keep 8192 16384 24576 32768 49152 65536
python build_keep.py keep2 32768 49152 65536
python build_keep.py ascii
cd ..\..

# 3. pruned model files (see the table below)

# 4. offline coverage (needs the head-study dumps, results/session2_head.md)
cd session2\exp_prune
python cover.py ..\exp_head\data_text,..\exp_head\data_gen keep_8192.txt keep_16384.txt keep_32768.txt keep_65536.txt keep2_32768.txt keep2_49152.txt keep2_65536.txt keep2_ascii.txt
cd ..\..

# 5. online check: same program, head off (reference logits), then head on
$env:LLAMA_PRUNED_HEAD = '0'
session2\build\pruned\bin\llama-perplexity.exe -m session2\models_prune\st-prune2-65536.gguf -f models\variants\kld_text.txt -c 512 -b 512 --chunks 24 -t 8 --kl-divergence-base session2/exp_prune/kld/base_p2off.bin > session2\exp_prune\kld\base_p2off.txt 2>&1
$env:LLAMA_PRUNED_HEAD = '1'
session2\build\pruned\bin\llama-perplexity.exe -m session2\models_prune\st-prune2-65536.gguf -f models\variants\kld_text.txt -c 512 -b 512 --chunks 24 -t 8 --kl-divergence-base session2/exp_prune/kld/base_p2off.bin --kl-divergence > session2\exp_prune\kld\cmp_p2on_vs_p2off.txt 2>&1
#    the check against the official reference (not used): same, with --kl-divergence-base models\variants\kld_base_st_orig.bin

# 6. speed (keep the PC idle, about 6 minutes)
python session2\exp_prune\speed_ab_s2.py session2\exp_prune\spec_prune.json
```

The flags of step 5 match the KL runner (`-c 512 -b 512 --chunks 24 -t 8`) and the raw logs (8 threads, 24 chunks, context 512, batch 512, logits saved to `session2/exp_prune/kld/base_p2off.bin`). The Python version matters for step 2: the Python source is that interpreter's standard library (3.13 here; the patch version was not recorded). Step 2 `count` writes `counts.json`, which is withheld from this package.

## Derived model files (not in the package)

SHA256 from session2's `MODEL_HASHES.md`. Commands **reconstructed** from the tool's usage line, the log and `MODEL_HASHES.md`.

| file | bytes | SHA256 | command (from the project root) |
|---|---|---|---|
| `session2/models_prune/st-prune2-65536.gguf` (list v2, 65,536 rows) | 2,555,714,752 | `924158f3d2d968418a8afbf8d2a213f49f1b34ebb746afe865ec6904d43aace6` | `python session2\tools\gguf_add_pruned_head.py models\SmallThinker-4B-A0.6B-Instruct.Q4_0.gguf session2\exp_prune\keep2_65536.txt session2\models_prune\st-prune2-65536.gguf` |
| `session2/models_prune/st-prune32768.gguf` (list v1, 32,768 rows) | 2,514,296,000 | `a9469b4d28ac134bca246c62fa1b803fff4b914a7847557448add336c8afa11e` | `python session2\tools\gguf_add_pruned_head.py models\SmallThinker-4B-A0.6B-Instruct.Q4_0.gguf session2\exp_prune\keep_32768.txt session2\models_prune\st-prune32768.gguf` |

Source: `models/SmallThinker-4B-A0.6B-Instruct.Q4_0.gguf` (SHA256 `47dfade10633c1a10cd51aa8b3bd495cefaeea6396168ddaf35fb4d8e90d7e82`, 2,472,877,152 bytes). The tool copies every original tensor unchanged (only the header grows) and appends the kept rows. Its checks compare 256 bytes at offsets 0 and 4096 of each original tensor and a hash of the kept rows (the docstring of the package copy is corrected to say so); it prints them when it runs. Those printed checks were not kept.
