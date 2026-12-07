# session2: tiered output head (65,536 exact rows plus a low-bit tail)

**Result: the tiered output head is a clear speed-up: +8.2 percent in `llama-bench` (62.72 to 67.86 tokens/s) and +5.1 percent on real text (60.40 to 63.48), MEASURED in run tier20261207T031310 with the published patch v2. Quality cost: mean KL 0.004191 against the full head, same top token 99.493 percent, perplexity +0.33 percent (MEASURED, 6,120 scored positions). The tiered head is 3.7 percent slower than the Q4_0 head on real text (clear), and the Q4_0 head has about 9 times its KL (0.0365); the pre-declared bar for recommending the tiered head over the Q4_0 head (97 percent of its real-text speed) was missed: 96.3 percent. R3 rests on the one counted run; in the discarded first run the order was reversed on real text (not clear). With the head switched off, or on a stock file, the patched program gives logits byte-identical to an unmodified build of the same source with the same compiler.**

Machine: Ryzen 7 5700G, 16 GB DDR4-3200, Windows 11, CPU only. Model: SmallThinker-4B-A0.6B-Instruct Q4_0 (Q6_K output head, 151,936 rows). Speed cells use 4 threads; the quality checks use 8 threads. Run on 2026-12-07.

Labels: MEASURED (run here, raw file named), CALCULATED (arithmetic from measured inputs), CLAIMED (someone else says so), SOURCE-READ (read in source code, nothing run).

## What is built

- **File** `st-tier-65536-q2k.gguf` (2,599,606,048 bytes, SHA256 `9aedc9bafb9cfe32024d92c348ab714301333addd353e6e9d633c6cdc9d85b3b`): the original GGUF plus two tensors and two metadata arrays; every original tensor is unchanged, only the header grows.
  - `output.pruned`: the 65,536 rows of `output.weight` for the kept token ids, byte copies (Q6_K, 82.58 MB).
  - `output.tail`: the other 86,400 rows, dequantised from Q6_K and requantised to Q2_K with ggml's own quantiser, no importance matrix (43.55 MB).
  - `pruned_head.ids` and `tiered_head.tail_ids`: kept ids and tail ids, both ascending; together they cover the vocabulary once (MEASURED from the file's metadata: 65,536 + 86,400 = 151,936, disjoint).
  - The full original `output.weight` stays in the file (memory-mapped, not read by the tiered graph).
- **Kept list inside the tested file: list v3, `keep3_65536` (not published).** MEASURED from the file's `pruned_head.ids`: the set is identical to that list. It was counted over chat, code and news text plus protected token classes. It shares 48,900 of its 65,536 ids with list v2, the list inside the pruned file of `results/session2_prune.md` (also read from that file's metadata), so the tiered and pruned files keep different tokens. List v3 is withheld because one of its sources, the AutoMapper repository, has licence terms that are unclear for this use. A recount without AutoMapper changes 281 of the 65,536 ids. That AutoMapper-free list is in `results/raw/session2_keep3_noautomapper/`; it is **not** the list inside the tested file. Sources and licences: `results/session2_sources.md`.
- **Program:** llama.cpp b13024 with the pruned-head patch extended. If `output.tail` exists, the graph computes both matrix products (exact rows and tail) and joins them; the host spreads the result through the combined id list into a full-vocabulary logit row. `LLAMA_PRUNED_HEAD=0` switches back to the full original head (read once at load). Only an unset variable or a value that reads as a non-zero number, such as `1`, leaves the head on; any other value, including `true` or an empty value, also switches it off (SOURCE-READ); the load log line ("in use" or "off") shows which state a run had.
  - Tiered v1 (`apply_patch_tiered.py`, not published as a patch file; no guards) produced the online check, the stock-file test, the first timing run, and the main project's 30-question run on this file. It is not patch v1 (`patches/llama-b13024-pruned-head.patch`, the pruned-head patch, which has no code for a tail).
  - Patch v2 (tiered v1 plus guards G1 to G5, `benchmarks/session2/README.md`) is the published patch and the program of the repeat timing run. Check B below shows that v2 gives byte-identical logits to tiered v1 with the head on, so tiered v1 results carry over to v2 through identical logits; the 30 questions were not re-run with v2.
  - Both are MSVC builds; the official b13024 release is a different compiler build.
  - The v2 build was configured with `-DLLAMA_USE_PREBUILT_UI=OFF`; its log shows "UI: embedded 0 assets" (nothing downloaded). The tiered v1 build (online check, stock-file test, first run, the 30-question answers) did fetch the prebuilt web UI, during its build at 02:04 to 02:08; it was never served (`results/session2_sources.md`, "Build-time download"; `benchmarks/session2/README.md`, "Build notes").

## When the rules were written (author's times; file times where noted)

The experiment README that holds the rules was re-created at 02:20:58 (last written 03:52:27), so the README times below (02:07:27, 02:15:57, 02:16:36, 02:48:53, 02:54:03) come from the author's notes and the session log (not published), not from a file that can be read now. File times that can be read (from the originals in `session2/exp_tier/` and `session2/models_tier/`; creation time unless noted): tiered file 02:04:41 (last written 02:04:47); `offline_pplpos.txt` last written 02:05:55; `run_online.ps1` 02:06:23; online reference `kld/base_off.txt` 02:08:31 (last written 02:09:54); comparison `kld/cmp_tier_vs_off.txt` 02:09:55 (last written 02:11:25); `run_stock2.ps1` 02:16:54; `kld/base_tierbin.txt` 02:16:58; `tier_ab.py` 02:25:45 (last written 02:48:53, `benchmarks/session2/DISCLOSURES.md` item 24); `window_tier.ps1` 02:26:18; `run_checks_v2.ps1` 02:48:33; `tier_ab2.py` 02:53:24; `window_tier2.ps1` 02:54:15.

- Online check rule: the author states it was written before the online number. By the author's notes the README was last saved at 02:07:27 at that point, after the tiered file (02:04:47) and before the online reference (finished 02:09:54) and the comparison (last written 02:11:25). The README has been re-created and extended since, so its file time cannot show the order for that line. The offline prediction for the same positions was saved at 02:05:55. The README's own clock times ("about 02:08", "02:12", "02:13") ran ahead of the computer clock; a correction note in it says so.
- Stock-file test: first criterion before the run; corrected criterion written at 02:16:36, before the two extra checks it added.
- First timing run: rules R1 to R5 written at 02:15:57; the run started at 02:26:24. The SHA256 of the README, the runner `tier_ab.py` and the window script were written into the session log at 02:26:18, before the first launch: README `07a5478601d177440a871a65bf37d1be6f622d0b28f304dee32d8e136cc4379c`, `tier_ab.py` `91d8a0454235c6b077dd71800666e1085dbc9234eca698cdf45490788a0842f7`, `window_tier.ps1` `8f7dd3c2b38cdf9f834a2aacd1f3df423e2dbadca4ada12eb8f30e73eb674eed`. Only `window_tier.ps1` still matches a published file. The README has been extended since. `tier_ab.py` as published has one later change, the `TIER_TB_BIN` override added at 02:48:53, after the first run; the default program path is the one that ran (`benchmarks/session2/DISCLOSURES.md` item 24).
- Checks A, B, C: rules written at 02:48:53, before the v2 build (started 02:52:42) and before any check ran.
- Repeat timing run: rules (R1 to R5 with v2, plus R6 and R7) written at 02:54:03, before any check result and before the run. Before the first launch (03:13), a text fault in that section was repaired: a PowerShell here-string had turned backtick sequences into control characters; wording unchanged. The SHA256 of the repaired README, `tier_ab2.py` and `window_tier2.ps1` were then written into the session log (03:13:03): README `bb097f2a05d567895c7c80268b477cdca85cbc3ebb2010dfd19f7abca8137354`, `tier_ab2.py` `a341eb1fd70f5143131e7b609ac47e5494010f26994028c89c5ff4256bb80ff0`, `window_tier2.ps1` `49c7482d88f321b3fd597e71e210aa9e4cd0fffd96adb4368b3b235e484ef780`. `window_tier2.ps1` matches the published file, and so does `tier_ab2.py` without its first line (a marked package note); the README does not (extended since).

## Online check (MEASURED; tiered v1)

`llama-perplexity` on the project's 12,288-token KL text, 24 windows of 512 tokens, batch 512, 8 threads, positions 256 to 510 of each window scored (6,120 positions). Reference: the same program and file with `LLAMA_PRUNED_HEAD=0` (full Q6_K head), so build differences cannot enter. Raw: `results/raw/session2_tier/kld/cmp_tier_vs_off.txt`, reference log `kld/base_off.txt`.

| quantity | offline prediction for the same positions | online | rule | verdict |
|---|---|---|---|---|
| mean KL | 0.00422 | 0.004191 +- 0.000218 | at most 0.012 | pass |
| same top token | 99.493% | 99.493 +- 0.091% | within 0.3 points of the prediction | pass |
| difference of the two KL values | | 0.00003 (CALCULATED) | at most 0.002 | pass |

Other online numbers: perplexity 11.0619 with the tiered head against 11.0251 with the full head, each program's own estimate, +0.33% (CALCULATED). The KL-mode printout gives 11.0619 against 11.0126 (ratio 1.00448), but its base value comes from the base file, which stores log-probabilities in 16 bits; the unmodified build compared with itself already shows a ratio of 1.00113 that way (stock-file test below), so +0.45% overstates the change. KL 99th percentile 0.059, maximum 0.384, median 0.0003. The reference logits (head off) are byte-identical to those of the unmodified build on the original file (`results/raw/session2_tier/kld_bin_sha256.txt`). The build computes what the offline analysis scored (offline prediction: `results/raw/session2_tier/offline_pplpos.txt`).

## Stock-file test (MEASURED; tiered v1)

On the original file (no tiered metadata), the patched program must behave exactly like an unmodified build of b13024 made with the same compiler and flags. Raw: `kld/base_stock.txt`, `kld/base_tierbin.txt`, `kld/cmp_tierbin_vs_stock.txt`, `kld/cmp_stock_vs_stock.txt`, `kld/greedy_stock.txt`, `kld/greedy_tierbin.txt`; SHA256 of the logits files in `kld_bin_sha256.txt` (computed at 03:49 from the files still on disk; the hash comparison at 02:17 to 02:20 was printed to the console only).

| check | unmodified build | patched program | verdict |
|---|---|---|---|
| base logits file (24 windows, 1,859,794,772 bytes), SHA256 | `3a89c817...5bf1d09` | `3a89c817...5bf1d09` | byte-identical |
| own perplexity estimate | 11.0251 | 11.0251 | identical |
| KL-mode comparison against the unmodified base file | -0.000000 / max 0.000061 / same top 100.000% (self-comparison) | the same prints | identical |
| 512-token greedy text (2,540 bytes), SHA256 | `328d9abd...` | `328d9abd...` | byte-identical |

The first criterion ("PPL(Q) and PPL(base) identical in every printed digit") compared the wrong pair: in KL mode, PPL(base) comes from the base file, which stores log-probabilities in 16 bits, so it differs from a program's own estimate even when a program is compared with itself (11.012580 against 11.025067; the maximum KL of 0.000061 has the same cause). The corrected, stricter criterion above was written before its two extra checks ran.

## Checks A, B, C (MEASURED; raw `checks_v2_stdout.txt`, logs in `kld/`, texts in `greedy/`)

Reference: the unmodified b13024 MSVC build (same compiler and flags). `llama-perplexity` as in the online check; greedy text with `llama-completion`, 128 tokens, 4 threads, on 3 prompts (an essay request, a code request, an all-capitals notice; `benchmarks/session2/exp_tier/prompts/`).
- **A, does the patch itself change any number with the head off? No.** Pruned-head patch v1 on the original file, and on the pruned file with `LLAMA_PRUNED_HEAD=0`: base logits files byte-identical to the unmodified build; greedy texts identical on all 3 prompts. For information: with the pruned head on, the code prompt gave the same text and the essay and capitals prompts differed (that head drops tokens).
- **B, do the v2 guards change any number? No.** v2 against the build it extends, with the head on: byte-identical logits on the pruned file (against patch v1) and on the tiered file (against tiered v1; perplexity 11.0619). v2 on the original file: byte-identical to the unmodified build.
- **C, micro-batch smaller than batch (`-ub 128 -b 512`):** the head-off logits are byte-identical to the unmodified build; the tiered head against the full head gives KL 0.004191, same top 99.493%, maximum KL 0.383723, the same as with the default micro-batch. Rule: within 0.002 and 0.3 points of the online check. Pass.

## First timing run tier20261207T022624: not used

Validity rule, written before the run: at most 3 measured launches may start with machine load above 30 percent. This run had 5 (seq 23, 29, 53, 75, 76; 33 to 42 percent). Seq 23 coincided with a source search by the experimenter; the cause of the other four is unknown. By the rule, R1 to R4 were not decided and the run was repeated. Its means, **not used for any claim**: `llama-bench` official original 61.9, official Q4_0-head file 68.8, unmodified MSVC build 60.8, tiered v1 program on the original file 59.9, tiered head 65.2, tiered file with the head off 60.9; real text official original 57.6, Q4_0 head 62.8, unmodified MSVC 56.1, patched on original 56.0, tiered head 63.7 tokens/s. Report: `results/raw/session2_tier/report_tier20261207T022624.md`.

Its text checks are deterministic and do not depend on load (MEASURED): every cell gave one text over its 5 launches; the patched program on the original file and the tiered head both gave the same 256-token text as the unmodified MSVC build; the official release differs from the MSVC builds from character 69 (a build difference, so answers must be compared within one build).

## Repeat timing run tier20261207T031310 (MEASURED; patch v2)

Runner `tier_ab2.py`: blocked and randomised, 5 blocks, a fresh random order of all 14 cells in each block (seed 2026120704), one throwaway warm-up per (program, model) per block. The warm-ups are `llama-bench` launches only: the five real-text cells (`llama-completion`) have none of their own, and the head-off cells `b_tb_off` and `b_tb_p65off` share the warm-up of their head-on cell (same program and file). 105 launches (70 measured), 03:13:12 to 03:30:04, none failed. bench = `llama-bench -p 0 -n 128 -r 3` (median of 3); cli = `llama-completion` on the chat prompt of `results/session2_gap.md`, 256 tokens, greedy, "eval time" rate (decode only). Machine load before each measured launch: median 6 percent, max 29; **none above 30 percent** (seven between 22 and 29: seq 12, 20, 53, 60, 74, 80, 100). Validity rule met. The other session made no tool calls during the window. Report: `results/session2_tier_launches.md`; raw `results/raw/session2_tier/launches2.jsonl` (program, model and the `LLAMA_*`/`GGML_*` environment of every launch).

Prediction written with the rule (CALCULATED from the speed model `ms per token = MB / 37 + 1.04`, 359.6 MB without the head): original 62.8, Q4_0 head 69.9, tiered head 70.6 tokens/s in `llama-bench`, so +12.4 percent for the tiered head. The model counts bytes only: it has no term for the extra concat node and the host-side scatter of 151,936 floats per token (stated with the rule before the run).

| cell | program and file | mean tokens/s | range | ms per token |
|---|---|---|---|---|
| b_off_orig | official; original | 62.72 | 60.7 to 64.6 | 15.94 |
| b_off_q40h | official; Q4_0-head file | 69.84 | 67.8 to 70.9 | 14.32 |
| b_st_orig | unmodified MSVC; original (see note below the table) | 61.90 | 61.2 to 62.8 | 16.15 |
| b_tb_orig | v2; original | 62.41 | 62.1 to 62.9 | 16.02 |
| b_tb_on | v2; tiered file | 67.86 | 66.1 to 69.0 | 14.74 |
| b_tb_off | v2; tiered file, `LLAMA_PRUNED_HEAD=0` | 62.72 | 61.1 to 63.6 | 15.94 |
| b_p1_p65on | v1; pruned file | 75.78 | 75.3 to 76.6 | 13.20 |
| b_tb_p65on | v2; pruned file | 75.21 | 73.6 to 76.4 | 13.30 |
| b_tb_p65off | v2; pruned file, `LLAMA_PRUNED_HEAD=0` | 61.85 | 59.4 to 62.8 | 16.17 |
| c_off_orig | official; original | 60.40 | 59.6 to 61.3 | 16.56 |
| c_off_q40h | official; Q4_0-head file | 65.91 | 65.2 to 66.6 | 15.17 |
| c_st_orig | unmodified MSVC; original | 59.58 | 57.0 to 60.8 | 16.78 |
| c_tb_orig | v2; original | 59.01 | 58.3 to 59.7 | 16.95 |
| c_tb_on | v2; tiered file | 63.48 | 62.7 to 64.5 | 15.75 |

Note on b_st_orig: `build_stock.ps1` builds `llama-perplexity` and `llama-completion` only; the `llama-bench` of the unmodified build was added to the same build folder, with the same configuration, by a build command run at about 02:15 that is not saved as a script (the build log shows it).

Declared comparisons ("clear" = the 95 percent Welch interval excludes zero AND the launch ranges do not overlap):

| base | test | difference | 95% interval | ranges overlap | verdict |
|---|---|---|---|---|---|
| b_st_orig | b_tb_orig | +0.8% | -0.6 to +2.3% | yes | not clear |
| c_st_orig | c_tb_orig | -1.0% | -4.2 to +2.3% | yes | not clear |
| b_off_orig | b_st_orig | -1.3% | -4.2 to +1.6% | yes | not clear |
| b_off_orig | b_tb_orig | -0.5% | -3.4 to +2.4% | yes | not clear |
| b_off_orig | b_tb_on | +8.2% | +5.1 to +11.3% | no | clear |
| b_off_q40h | b_tb_on | -2.8% | -5.2 to -0.4% | yes | not clear |
| b_tb_off | b_tb_on | +8.2% | +5.9 to +10.5% | no | clear |
| b_off_orig | b_off_q40h | +11.4% | +8.1 to +14.6% | no | clear |
| c_off_orig | c_tb_orig | -2.3% | -4.0 to -0.6% | yes | not clear |
| c_off_orig | c_tb_on | +5.1% | +3.2 to +7.0% | no | clear |
| c_off_q40h | c_tb_on | -3.7% | -5.3 to -2.0% | no | clear |
| b_tb_on | c_tb_on | -6.5% | -8.5 to -4.4% | no | clear |
| b_p1_p65on | b_tb_p65on | -0.8% | -2.5 to +1.0% | yes | not clear |
| b_tb_p65off | b_tb_p65on | +21.6% | +18.6 to +24.7% | no | clear |
| b_off_orig | b_tb_p65on | +19.9% | +16.8 to +23.0% | no | clear |
| b_off_orig | b_p1_p65on | +20.8% | +17.9 to +23.7% | no | clear |
| b_tb_p65on | b_tb_on | -9.8% | -11.8 to -7.7% | no | clear |

Verdicts by the rules written before the run:
- **R1, stock-file speed: pass.** The patch does not change speed on a stock file: unmodified MSVC against v2 on the original file, +0.8% (`llama-bench`) and -1.0% (real text), both not clear. The official release against the MSVC builds is a build difference, also not clear here.
- **R2, speed-up: pass.** Tiered head against the official original: +8.2% (`llama-bench`) and +5.1% (real text), both clear.
- **R3, against the Q4_0 head: no recommendation.** The tiered head's real-text speed is 96.3 percent of the Q4_0 head's (63.48 / 65.91, CALCULATED); the bar was 97 percent. Trade-off as measured: the tiered head is 3.7 percent slower than the Q4_0 head on real text (clear) and 2.8 percent slower in `llama-bench` (not clear); the tiered head has about 9 times lower KL (0.0042 against 0.0365). R3 rests on the one counted run; in the discarded first run the order was reversed on real text (63.7 against 62.8 tokens/s, +1.5 percent, not clear).
- **R4, speed-model check: an overhead, named as the next item.** 67.86 is 3.9 percent below the 70.6 prediction. The head's own gain in the same program and file (head off against on) is +8.2% (+5.9 to +10.5), against +12.4 percent predicted. The speed model fits the cells without a split head (original 62.72 measured against 62.8 predicted; Q4_0 head 69.84 against 69.9), so the tiered path costs about 0.57 ms per token more than its bytes predict (14.74 against 14.16 ms, CALCULATED). Candidates, none measured: the concat node and the host-side scatter (named before the run), and the second matrix product running a different kernel (Q2_K; named after the data).
- **R5, text: pass.** Every cell gave one text over its 5 launches. v2 on the original file and the tiered head both gave the same 256-token text (1,376 characters) as the unmodified MSVC build. The official release differs from the MSVC builds from character 69 (build difference); the Q4_0-head file differs from the official original from character 79.
- **R6, pruned speed carried to v2: yes.** v1 75.78 against v2 75.21 on the pruned file, -0.8% (-2.5 to +1.0), not clear. So the pruned head's speed in `results/session2_prune.md` (measured with v1) holds for the published patch.
- R7, for information: pruned head on against off in v2, +21.6%; official original against the pruned head, +19.9% (v2) and +20.8% (v1); tiered head against pruned head, -9.8% (the tiered head also reads the 43.55 MB tail per token); `llama-bench` to real text for the tiered head, -6.5%. All clear.

## Answer-quality tests (MEASURED by the main project, not part of this package)

The main project ran its 30-question tests (math, code, instructions; greedy) on this tiered file with tiered v1, after a head-off control on the pruned file with the same kind of build; see its quality pages. By check B, v2 gives the same logits as tiered v1 with the head on, so those answers stand for v2 without a re-run. During those server runs the user-level variable `LLAMA_ARG_SPEC_TYPE=ngram-simple` was set (see Environment).

## Environment

Every timing launch recorded its `LLAMA_*` and `GGML_*` variables. The user-level variable `LLAMA_ARG_SPEC_TYPE=ngram-simple` was set on the test PC (it predates the project). `llama-bench`, `llama-completion` and `llama-perplexity` do not read it (SOURCE-READ); `llama-server` does (n-gram self-speculation). It matters for the main project's 30-question runs, not for the numbers on this page.

## What was not tested

- Other thread counts (8 in the quality checks, 4 in the timing runs); prompts longer than 512 tokens; sampled output; logit bias; grammar-constrained sampling; embeddings; more than one slot with logits compared; `--no-mmap` or `--mlock` (both heads, and with the tiered file the tail, resident).
- Backend sampling: v2 refuses it and samples on the CPU (guard G1, SOURCE-READ, not run). A LoRA adapter on the output head: v2 stops with an assert (G2, not run).
- Real-text speed on one essay prompt of about 60 tokens with 256 generated tokens only; no warm `llama-server` cell; no sampled real-text cell.
- What the 0.57 ms per token of R4 consists of.
- Rescoring the top tail candidates with the exact rows (the offline analysis predicts same top 99.951 percent with one rescored candidate): not built.
- The tiered file cannot be rebuilt from this package alone: its kept list is withheld, and the Q2_K tail bytes were written by an offline analysis tool that is not in this package.

## Files

| package path | original path (session2/) | what it is |
|---|---|---|
| `patches/llama-b13024-pruned-tiered-head-v2.patch` | made from `src/llama.cpp-b13024-tiered2` | patch v2 (the published patch) |
| `benchmarks/session2/exp_tier/` | `exp_tier/` | the runners `tier_ab.py` (first run; as published it has one later change, the `TIER_TB_BIN` override added at 02:48:53 after that run; the default program path is the one that ran) and `tier_ab2.py` (repeat; its first line is a marked package note), the window scripts, the check scripts (`run_online.ps1`, `run_stock.ps1`, `run_stock2.ps1`, `run_checks_v2.ps1`), the patch scripts, the build scripts (`build_tiered.ps1` for tiered v1, `build_tiered2.ps1` for v2, `build_stock.ps1` for the unmodified source), the 3 prompts |
| `results/session2_tier_launches.md` | `exp_tier/report_tier20261207T031310.md` | the report written by the runner for the repeat run (every launch) |
| `results/raw/session2_tier/` | `exp_tier/` | `launches.jsonl` (first run), `launches2.jsonl` (repeat), both console outputs, the first run's report (not used), `checks_v2_stdout.txt`, `build_tiered2_stdout.txt` (the v2 build's console output, with "UI: embedded 0 assets"), `offline_pplpos.txt`, `kld/*.txt` (logs and the stock-test greedy texts; the 1.9 GB logits files are not included, their SHA256 are in `kld_bin_sha256.txt`), `greedy/` (texts of check A), `original_README.md` |

## How to reproduce

Set up the folder layout first (`benchmarks/session2/README.md`). You need the tiered file (not reproducible from this package, see above), the pruned file (`results/session2_prune.md`), the main project's Q4_0-head file, the official b13024 release, and three MSVC builds: patch v2, patch v1 (pruned head) and the unmodified b13024 source, all configured as in `build_tiered2.ps1` (which includes `-DLLAMA_USE_PREBUILT_UI=OFF`).

```powershell
cd session2\exp_tier
powershell -File run_checks_v2.ps1                 # checks A, B, C; about 10 minutes, heavy CPU
powershell -File window_tier2.ps1                  # the repeat timing run; about 17 minutes; keep the PC idle
python tier_ab2.py report tier20261207T031310      # rewrites the report of the published run from launches2.jsonl
```

`window_tier2.ps1` also deletes the project's timing lock file at the end; that is project housekeeping, not part of the measurement.
