# Experiment: tiered output head in llama.cpp (65,536 exact rows + Q2_K tail)

Status: rule written 2026-12-07 about 02:08 local, BEFORE the build, the file or any online number existed. The setting was chosen by the pre-declared rule of exp_list3 Part B (offline: KL 0.0044 on the KL text, same top 99.4%, head 126.1 MB).

## What is built
- File: the original GGUF plus two tensors and two metadata arrays (every original tensor unchanged, only the header grows):
  `output.pruned` = the 65,536 rows of `output.weight` for the ids in `exp_list3/keep3_65536.txt`, byte copies (Q6_K);
  `output.tail` = the other 86,400 rows, dequantised from Q6_K and quantised to Q2_K with ggml's own `ggml_quantize_chunk` (no importance matrix), exactly the bytes the offline analysis scored;
  `pruned_head.ids` (kept ids, ascending) and `tiered_head.tail_ids` (tail ids, ascending; together a partition of the vocabulary).
- Program: a copy of b13024 with the pruned-head patch (exp_prune) extended: if `output.tail` exists, the graph computes both matrix products and concatenates them; the host spreads the result through the combined id list. Switch: `LLAMA_PRUNED_HEAD=0` uses the full original head (read once at load). Made by `apply_patch_tiered.py`; built like the pruned-head program.

## Online check and its rule (written before data)
`llama-perplexity` on the project's 12,288-token KL text, batch 512, 8 threads. Reference = the same program and file with `LLAMA_PRUNED_HEAD=0` (full Q6_K head; same binary, so no build noise). Offline prediction = the headana tier block restricted to exactly the scored positions (positions 256 to 510 of each 512-token window, `HA_PPL_POS=1`).
- **PASS** (go on to a timing window and the 30-question tests) if: online mean KL <= 0.012, AND online "same top" within 0.3 points of the offline prediction for the same positions, AND |online KL - offline KL| <= 0.002. The last two show that the build computes what the analysis scored.
- **FAIL** otherwise; if the online and offline numbers disagree, the patch or the file is wrong and no speed number is reported.

## Offline KL vs online KL (what each number covers)
- Offline (exp_list3, headana): pure head error on 4,000 positions spread evenly over the WHOLE KL text (every position of every 512-token window, so also the early positions of each window), from hidden states written by headlab.
- Online (this experiment, llama-perplexity): positions 256 to 510 of each of the 24 windows only (6,120 positions), hidden states computed by the program in batches of 512. The offline prediction below is therefore recomputed for exactly those positions; that is the number the online result is compared with.

## Stock-file test (added 02:20 at the main session's request, before running it)
Requirement: with a GGUF that has no `pruned_head.ids` (any stock file) the patched program must behave exactly like b13024. By construction: `use_pruned_head` is false unless that metadata exists; then the graph calls `build_lora_mm(model.output, cur)` exactly as the original code, and the logits copy takes the original asynchronous path; the only other change is three `#include` lines and an unused parameter name.
Test: build the pristine b13024 source with the identical configuration (`build_stock.ps1` -> session2/build/stock). On the original file, `llama-perplexity` (same settings as above) from the stock build writes reference logits; the tiered build compares against them. **PASS only if mean KL prints 0.000000, same top 100.000%, and the perplexity estimate is identical in every printed digit.** Speed: a same-run timing cell (tiered program, original file) against (official program, original file); "same speed" = the comparison is not clear by the project's rule.

## Rescoring later (no file change needed)
The file keeps the original full `output.weight` (all 151,936 Q6_K rows, memory-mapped and not read by the tiered graph), so exact rescoring of tail rows can later read those rows directly. The tail ids are ascending in `tiered_head.tail_ids`; row j of `output.tail` is token tail_ids[j].

## Timing plan (rule to be written before the window; cells declared now)
llama-bench tg128 (empty chat) and llama-completion real text (the exp_gap prompt, 256 tokens, greedy), blocked and randomised as in exp_prune/exp_gap: official program + original file; official program + Q4_0-head file (`models/variants/SmallThinker-4B-A0.6B-head-q4_0.gguf`); tiered program + original file (stock-file speed test); tiered program + tiered file (head on); tiered program + tiered file with LLAMA_PRUNED_HEAD=0.

## Results

### File (made 02:12)
`session2/models_tier/st-tier-65536-q2k.gguf`: 65,536 rows Q6_K (82.58 MB) + 86,400 rows Q2_K (43.55 MB); tensors 323 -> 325; all checks of `tools/gguf_add_tiered_head.py` passed; tail bytes SHA256 `8347449a8850063e4e3326fc06a1815301f1a5b13deaccee1e546e134280dedb` (`exp_tier/tail/tail_q2_K.bin`, written by headana with HA_TIER_WRITE). File SHA256: to be added to MODEL_HASHES.md.

### Offline prediction for the scored positions (recorded 02:13, BEFORE the online run; `offline_pplpos.txt`)
6,120 positions (256 to 510 of each window): **mean KL 0.00422, same top 99.493%** (99.951% with rescoring m=1, 100% with m=3; not built).

### Online check (run 02:08-02:10 by file times; raw output `kld/cmp_tier_vs_off.txt`, reference `kld/base_off.txt`) - PASS
Same tiered program and tiered file; reference = `LLAMA_PRUNED_HEAD=0` (full Q6_K head). llama-perplexity, 24 windows of 512, positions 256-510 scored (6,120 positions).
| quantity | offline prediction (headana, same positions) | online (llama-perplexity) | rule | verdict |
|---|---|---|---|---|
| mean KL | 0.00422 | **0.004191 +/- 0.000218** (MEASURED) | <= 0.012 | pass |
| same top | 99.493% | **99.493 +/- 0.091%** (MEASURED) | within 0.3 points of offline | pass (difference 0.000) |
| abs(online KL - offline KL) | | 0.00003 (CALCULATED) | <= 0.002 | pass |
Other online numbers (MEASURED): PPL 11.0619 vs 11.0126 (ratio 1.00448 +/- 0.00129, i.e. +0.45%); KL 99th percentile 0.059 (offline 0.058), maximum 0.384; median 0.0003.
Meaning: the build computes what the offline analysis scored. The main session's recollection of the rule was "within 0.5 points"; the rule as written here is the stricter 0.3 points plus the KL-difference bound, and the result passes both.

### Correction note 2026-12-07 02:14 (clock times in this README)
The clock times written above as "about 02:08" (rule), "02:12" (file), "02:13" (offline prediction) and "02:20" (stock-file test) were my estimates and ran ahead of the computer clock. The file system times are the record: tiered file 02:04:47, offline prediction `offline_pplpos.txt` 02:05:55, this README (rule, stock-file test text) last written 02:07:27, online reference `kld/base_off.bin` finished 02:09:54, comparison finished 02:10:42. The order (rule and offline prediction before any online number) holds. Nothing above was rewritten.

## Timing run: cells, predictions and decision rule (written 2026-12-07 02:15:57 by the computer clock, BEFORE any timing launch)
Runner: `tier_ab.py` (llama-bench tg128 median of 3, and llama-completion on the exp_gap chat prompt, 256 tokens greedy, eval rate; 4 threads; 5 blocks, random order per block, seed 2026120703, one warm-up per (program, model) per block, not counted; 80 launches, 55 measured). Cells: official release + original file (b_off_orig, c_off_orig); official + Q4_0-head file (b_off_q40h, c_off_q40h); pristine b13024 built here with the tiered program's configuration + original file (b_st_orig, c_st_orig); tiered program + original file (b_tb_orig, c_tb_orig); tiered program + tiered file (b_tb_on, c_tb_on); tiered program + tiered file with LLAMA_PRUNED_HEAD=0 (b_tb_off). Added the pristine build cells because "official vs tiered program" mixes the patch with compiler and build differences; "pristine build vs tiered program" isolates the patch.

Predictions (CALCULATED from the speed model ms = MB/37 + 1.04, non-head bytes 359.6 MB): original 62.8; Q4_0 head (131 MB) 69.9; tiered head (126.1 MB) 70.6 tokens/s on llama-bench. The model has no term for the extra concat node and the host-side scatter of 151,936 floats per token.

Decision rule ("clear" = Welch 95% interval excludes zero AND launch ranges do not overlap):
- R1 stock-file speed (main session's condition 1): PASS if b_st_orig vs b_tb_orig AND c_st_orig vs c_tb_orig are both not clear. If either is clear, the patch changes speed on stock files: reported as a failure of condition 1, to be fixed before the tiered program is offered. b_off_orig vs b_st_orig and b_off_orig vs b_tb_orig are reported for information (build difference).
- R2 speed-up: the tiered head is a MEASURED speed-up if b_off_orig vs b_tb_on AND c_off_orig vs c_tb_on are both clear and positive.
- R3 against the Q4_0 head: recommend the tiered head over the Q4_0 head (its KL is about 9 times lower: 0.0042 vs 0.0365) if the mean of c_tb_on is at least 97% of the mean of c_off_q40h; otherwise report the trade-off without a recommendation.
- R4 speed-model check: if the mean of b_tb_on is more than 3% below 70.6, the head path has an overhead the model does not cover; b_tb_off vs b_tb_on (same program, same file) then gives the head's own gain, and the overhead becomes a named next item.
- R5 text checks (not speed): every c_tb_orig and c_st_orig text must be byte-identical to c_off_orig's text (a failure of c_tb_orig vs c_st_orig fails condition 1; a difference between the official release and the pristine build alone is reported as a build difference); every cell must give one distinct text over its 5 launches; for c_tb_on the first differing character against c_off_orig is reported (the head is lossy, so a difference is expected somewhere).
- Validity: the run counts only if no launch fails and at most 3 measured launches start with machine load above 30 percent; otherwise it is repeated once in a new window.

## Stock-file test: first result and a corrected criterion (written 2026-12-07 02:16:36, BEFORE the two extra checks below were run)
First run (`run_stock.ps1`, raw `kld/base_stock.txt`, `kld/cmp_tierbin_vs_stock.txt`; MEASURED): tiered program vs pristine b13024 on the original file: mean KL -0.000000, maximum KL 0.000061, same top 100.000%, PPL(Q) 11.025067, PPL(base) 11.012580.
The criterion written in `run_stock.ps1` ("PPL(Q) and PPL(base) identical in every printed digit") compared the wrong pair: in the KL mode of llama-perplexity, PPL(base) is computed from the base file, which stores log-probabilities compressed to 16 bits, while PPL(Q) is computed from the program's full-precision logits. The same 11.012580 vs 11.025067 pair, and a nonzero maximum KL, also appear in the tiered online check above, and they would appear for any program compared with itself. So that line cannot separate a correct patch from a wrong one. The README text ("the perplexity estimate is identical") meant each program's own estimate.
Corrected criterion (stricter, decided before running the checks): PASS only if (1) the base file written by the tiered program on the original file is byte-identical to `kld/base_stock.bin` written by the pristine build, AND (2) a pristine-vs-pristine comparison prints the same mean KL, maximum KL, same top and PPL(Q) as the tiered-vs-pristine comparison, AND (3) the 512-token greedy texts are byte-identical. Either outcome is reported.

### Stock-file test result (run 02:17-02:20, `run_stock2.ps1`; raw `kld/base_tierbin.txt`, `kld/cmp_stock_vs_stock.txt`, `kld/greedy_*.txt`) - PASS on exactness
| check | pristine b13024 | tiered program | verdict |
|---|---|---|---|
| base file (all logits of 24 windows, 1,859,794,772 bytes) SHA256 | `3a89c817…5bf1d09` | `3a89c817…5bf1d09` | byte-identical |
| own perplexity estimate | 11.0251 +/- 0.43476 | 11.0251 +/- 0.43476 | identical |
| KL-mode comparison against the pristine base file: mean KL / max KL / same top / PPL(Q) | -0.000000 / 0.000061 / 100.000% / 11.025067 (self-comparison) | -0.000000 / 0.000061 / 100.000% / 11.025067 | identical prints |
| 512-token greedy text on the exp_gap prompt (2,540 bytes) SHA256 | `328d9abd…7ab03404` | `328d9abd…7ab03404` | byte-identical |
All MEASURED. This confirms the explanation above: the 0.000061 maximum KL and the PPL(base) 11.012580 come from the 16-bit storage of the base file and appear identically when the pristine build is compared with itself. The speed half of condition 1 (same speed on stock files) is decided by R1 of the timing run.

## Timing run tier20261207T022624 (02:26:24-02:38:52; report `report_tier20261207T022624.md`) - DOES NOT COUNT (written 2026-12-07 02:40:43)
Validity rule (written before the run): at most 3 measured launches may start with machine load above 30 percent. This run has 5 (seq 23 b_st_orig 35%, 29 b_tb_on 42%, 53 c_st_orig 33%, 75 c_tb_on 41%, 76 b_st_orig 36%). Seq 23 coincided with a wide source search I ran (my mistake: reading during a timing run must stay minimal); the other four started while I made no tool calls, cause unknown. By the rule the run is repeated once in a new window; R1-R4 are not decided and none of its speed numbers is used for a claim. For the record only: mean tokens/s b_off_orig 61.9, b_off_q40h 68.8, b_st_orig 60.8, b_tb_orig 59.9, b_tb_on 65.2, b_tb_off 60.9; c_off_orig 57.6, c_off_q40h 62.8, c_st_orig 56.1, c_tb_orig 56.0, c_tb_on 63.7 (SD 1.3 to 3.3).

R5 text checks (deterministic, not affected by load; MEASURED from `launches.jsonl`):
- Every cell gave one distinct text over its 5 launches.
- c_tb_orig (tiered program, original file) = c_st_orig (pristine MSVC build): byte-identical (1,376 characters). Condition 1, text half: PASS.
- c_tb_on (tiered head ON) = c_st_orig: byte-identical. The tiered head changed nothing in this 256-token answer.
- The official release (Clang build) differs from both MSVC builds from character 69 (official: "Imagine a world where ...", MSVC: "**Introduction** ..."). This is a build difference, not a head effect; it means answer comparisons must use the same build (here: the tiered program with LLAMA_PRUNED_HEAD=0, or the pristine MSVC build).
- The Q4_0-head file (official program) differs from the official original from character 79.

Environment found in the run's meta: every launch inherited `LLAMA_ARG_SPEC_TYPE=ngram-simple` (a Windows user-level variable, not set by this session). llama-bench does not read it and llama-completion does not register `--spec-type` (LLAMA_EXAMPLE_COMPLETION), so these cells are not affected; llama-server is (n-gram self-speculation).

### Correction note 2026-12-07 02:42 (build download)
'What is built' and my messages said the tiered build's configure step tried a web-UI download that failed harmlessly. Wrong: the build log (build/build_tiered.log L261-L267) shows the 'latest' download of dist.tar.gz (2,723,948 B, SHA256 80b427eba4bd274988be848664c2adec1a5d135d51eab5a4db28e09f3dd4b0be) succeeded and was embedded in llama-server.exe (static web assets; not used with --no-webui; llama-perplexity, llama-completion and llama-bench do not contain it). It was not approved. Future builds set -DLLAMA_USE_PREBUILT_UI=OFF.

## Patch v2 (guards) and the review checks: rules (written 2026-12-07 02:48:53, BEFORE the v2 build and before any of these runs)
Patch v2 = `apply_patch_tiered2.py` (v1 + G1 backend-sampling refusal, G2 LoRA-on-output assert, G3 encode assert, G4 one-row copy buffer, G5 contiguity assert), built by `build_tiered2.ps1` with `-DLLAMA_USE_PREBUILT_UI=OFF`. Runner: `run_checks_v2.ps1` (llama-perplexity as in the online check, 8 threads; greedy llama-completion 128 tokens, 4 threads, on `prompts/p1_essay.txt`, `p2_code.txt`, `p3_caps.txt`).
Reference for "the patch itself": session2/build/stock (pristine b13024, same MSVC compiler and flags as the patched builds). The review suggested `tools/build/uninstrumented`, but that folder holds only llama-bench (no llama-perplexity or llama-completion), and its configuration is not the patched builds' one.
- A (review I9 c, pruned-head patch v1): PASS only if the logits file of the pruned program v1 is byte-identical to the pristine build's on the original file (A1) AND on the pruned file with LLAMA_PRUNED_HEAD=0 (A2), AND the greedy texts of v1 on the original file and of v1 head-off on the pruned file are byte-identical to the pristine build's on all 3 prompts. v1 head ON vs pristine is reported, not judged.
- B (guards change nothing): PASS only if v2 and v1 give byte-identical logits files with the head on, on the pruned file (B1) and on the tiered file (B2), AND v2 on the original file equals the pristine build (B3). If B fails, v2 is not used for timing and the difference is investigated.
- C (untested case -ub 128 < -b 512): PASS if v2 head on vs v2 head off (both -ub 128) gives mean KL within 0.002 of the -ub 512 online result (0.004191) and same top within 0.3 points of 99.493%.
- Repeat timing window (validity rule of the first run): same runner, cells, seed and decision rules R1-R5 as written above, with the tiered program cells (b_tb_*, c_tb_*) running v2 instead of v1 IF B passes (environment variable TIER_TB_BIN chooses the program folder; recorded per launch); if B fails, v1 as before.

## Repeat timing run: rules (written 2026-12-07 02:54:03 by the computer clock, BEFORE the repeat window and before checks A/B/C have results; replaces the last line of the section above)
At the main session's request the repeat window times the FINAL program, so that the published patch is the program that was timed, and adds cells so that the pruned-file speed carries over to it.
- Runner `tier_ab2.py` (a copy of `tier_ab.py`, which stays unchanged): TB = v2 (`session2/build/tiered2/bin`, built with LLAMA_USE_PREBUILT_UI=OFF). Added cells `b_p1_p65on` (pruned-head program v1 `session2/build/pruned/bin` + `models_prune/st-prune2-65536.gguf`, head on), `b_tb_p65on` (v2 + same file, head on), `b_tb_p65off` (v2 + same file, LLAMA_PRUNED_HEAD=0). 14 cells, 5 blocks, 7 warm-ups per block: 105 launches, 70 measured, about 17 minutes. New seed 2026120704 (the cell list changed, so the old order cannot be reused). Output `launches2.jsonl`, report `report_<run>.md`. [Note added for this package: `tier_ab.py` as published has one later change than the first run's file, the `TIER_TB_BIN` override added at 02:48:53, after the first run; the default program path is the one that ran (`benchmarks/session2/DISCLOSURES.md` item 24).]
- Start only if: check B passes (v2 gives byte-identical base logits to v1 with the head on, on the pruned and the tiered file, and to the pristine build on the original file); the v2 build log shows the web UI was not downloaded; no tool or subagent of mine is writing files; the main session has been told the window starts. SHA256 of this README, `tier_ab2.py` and the window script go into LOG.md before the first launch.
- R1 to R5 as written in the section of 02:15:57, with TB = v2. The reference prediction for R4 stays 70.6 tok/s (CALCULATED).
- R6 (main session's rule) pruned speed carried to v2: the pruned-file speed measured with v1 (73.7 in run prune20261207T010456, 75.7 in run gap20261207T013106) carries over to the published patch only if `b_p1_p65on` vs `b_tb_p65on` is NOT clear. If it is clear, both are reported and the published number is v2's.
- R7 (information, no verdict attached): `b_tb_p65off` vs `b_tb_p65on` (the pruned head's own gain in v2, same program and file), `b_off_orig` vs `b_tb_p65on` and vs `b_p1_p65on`, and `b_tb_p65on` vs `b_tb_on` (pruned head against tiered head).
- Validity: as before, the run counts only if no launch fails and at most 3 measured launches start with machine load above 30 percent; the loaded launches are named. If this repeat fails the validity rule too, both runs are reported as not counting, the verdicts are shown with and without the loaded launches, and no further timing of this question is done without the main session's decision.
- Text fix (before the first launch of the repeat run): the PowerShell here-string that wrote this section at 02:54:03 turned backtick sequences into control characters (tab, backspace, carriage return) and dropped other backticks; this section was restored to the intended text, wording unchanged.

## Patch v2 checks A/B/C: results (written 2026-12-07 03:06:57; raw output `checks_v2_stdout.txt`, files in `kld/` and `greedy/`; rules of 02:48:53)
All MEASURED. Reference: pristine b13024 MSVC build (`build/stock`), base logits file SHA256 3a89c817...5bf1d09, 1,859,794,772 bytes, PPL 11.0251.
- **A PASS (the patch itself changes no number when the head path is off):** A1 pruned-head program v1 on the original file: base file byte-identical to pristine (same SHA256). A2 v1 on the pruned file with LLAMA_PRUNED_HEAD=0: byte-identical to pristine. Greedy text, 128 tokens, 3 prompts (essay, code, all-caps notice): v1 on the original and v1 head-off on the pruned file give the same bytes as pristine on all 3. For information: v1 head ON on the pruned file gives the same text on the code prompt and a different text on the essay and caps prompts (the head is lossy).
- **B PASS (the v2 guards change no number):** B1 v2 vs v1, pruned file, head on: identical (8fa04ba5...6cf5). B2 v2 vs v1, tiered file, head on: identical (d335057a...0e33, PPL 11.0619). B3 v2 on the original file vs pristine: identical (3a89c817...).
- **C PASS (-ub 128 with -b 512, several micro-batches per batch):** v2, tiered file: head-off base file with -ub 128 is byte-identical to pristine at the default micro-batch; head on vs head off: KL 0.004191 +- 0.000218 (rule: within 0.002 of 0.004191), same top 99.493 +- 0.091% (rule: within 0.3 of 99.493), maximum KL 0.383723, PPL(Q) 11.061943, the same values as the -ub 512 online check.
- Consequence by the rule: the repeat timing window uses v2 (`tier_ab2.py`, TB = build/tiered2/bin).

## Repeat timing run tier20261207T031310: results (written 2026-12-07 03:31:01 by the computer clock; report `report_tier20261207T031310.md`, raw `launches2.jsonl`) - COUNTS
Run 03:13:12 to 03:30:04, 105 launches (70 measured, 35 warm-ups), no launch failed. Machine load before each measured launch: median 6 percent, max 29; **none above 30 percent** (above 20: seq 12, 20, 53, 60, 74, 80, 100 at 22 to 29 percent). Validity rule met. The main session made no tool calls during the window. Program per cell checked in the meta (v2 = session2/build/tiered2/bin for every b_tb_* and c_tb_* cell; v1 = session2/build/pruned/bin for b_p1_p65on). Environment of every launch: LLAMA_ARG_SPEC_TYPE=ngram-simple (not read by llama-bench or llama-completion), plus LLAMA_PRUNED_HEAD=0 in b_tb_off and b_tb_p65off only.

All MEASURED (tokens/s, 4 threads; bench = llama-bench tg128, median of 3; cli = llama-completion eval rate, 256 tokens greedy):
| cell | mean | range | ms per token |
|---|---|---|---|
| b_off_orig (official, original) | 62.72 | 60.7 to 64.6 | 15.94 |
| b_off_q40h (official, Q4_0-head file) | 69.84 | 67.8 to 70.9 | 14.32 |
| b_st_orig (pristine MSVC, original) | 61.90 | 61.2 to 62.8 | 16.15 |
| b_tb_orig (v2, original) | 62.41 | 62.1 to 62.9 | 16.02 |
| b_tb_on (v2, tiered head) | 67.86 | 66.1 to 69.0 | 14.74 |
| b_tb_off (v2, tiered file, head off) | 62.72 | 61.1 to 63.6 | 15.94 |
| b_p1_p65on (v1, pruned head) | 75.78 | 75.3 to 76.6 | 13.20 |
| b_tb_p65on (v2, pruned head) | 75.21 | 73.6 to 76.4 | 13.30 |
| b_tb_p65off (v2, pruned file, head off) | 61.85 | 59.4 to 62.8 | 16.17 |
| c_off_orig | 60.40 | 59.6 to 61.3 | 16.56 |
| c_off_q40h | 65.91 | 65.2 to 66.6 | 15.17 |
| c_st_orig | 59.58 | 57.0 to 60.8 | 16.78 |
| c_tb_orig | 59.01 | 58.3 to 59.7 | 16.95 |
| c_tb_on | 63.48 | 62.7 to 64.5 | 15.75 |

Verdicts by the rules written before the run:
- **R1 PASS (stock-file speed):** b_st_orig vs b_tb_orig +0.8% (-0.6 to +2.3), not clear; c_st_orig vs c_tb_orig -1.0% (-4.2 to +2.3), not clear. For information (build difference): official vs pristine MSVC -1.3% (llama-bench), not clear; official vs v2 on the original -0.5% (llama-bench) and -2.3% (real text, interval -4.0 to -0.6 but ranges overlap), not clear.
- **R2 PASS (MEASURED speed-up):** llama-bench official original 62.72 -> tiered head 67.86, **+8.2% (+5.1 to +11.3), clear**; real text 60.40 -> 63.48, **+5.1% (+3.2 to +7.0), clear**.
- **R3: no recommendation.** c_tb_on is 96.3% of c_off_q40h (63.48 / 65.91; the bar was 97%). Real text: the Q4_0 head is faster by 3.7% (clear); llama-bench: -2.8%, not clear. Trade-off as measured: the Q4_0 head is about 3 to 4% faster, the tiered head has about 9 times lower KL (0.0042 against 0.0365).
- **R4: overhead named.** b_tb_on 67.86 is 3.9% below the prediction 70.6 (more than 3%). The head's own gain in the same program and file: b_tb_off vs b_tb_on +8.2% (+5.9 to +10.5), clear, against a predicted +12.4% (70.6 / 62.8, CALCULATED). The model fits the cells without a split head (original 62.72 measured against 62.8 predicted; Q4_0 head 69.84 against 69.9), so the tiered head costs about 0.57 ms per token more than its bytes predict (14.74 - 14.16 ms, CALCULATED). Candidates (not measured): the second matrix product in Q2_K (a different kernel), the concat node, the host-side scatter of 151,936 floats. Named next item.
- **R5 PASS (text):** every cell gave one text over its 5 launches. c_tb_orig (v2, original) = c_st_orig (pristine MSVC): byte-identical, 1,376 characters. c_tb_on (tiered head) = c_st_orig: byte-identical (the tiered head changed nothing in this answer). The official release differs from the MSVC builds from character 69 (build difference, as in the first run); the Q4_0-head file differs from the official original from character 79.
- **R6: the pruned speed carries over to v2.** b_p1_p65on (v1) 75.78 vs b_tb_p65on (v2) 75.21: -0.8% (-2.5 to +1.0), not clear.
- R7 (information): pruned head in v2, head on vs off in the same file +21.6% (+18.6 to +24.7), clear; official original vs pruned head +19.9% (v2) and +20.8% (v1), clear; tiered head vs pruned head -9.8% (-11.8 to -7.7), clear (the tiered head reads 43.55 MB more per token). bench vs real text for the tiered head: -6.5%, clear.

## Notes added 2026-12-07 03:33:56 (after an independent review, 2026-12-07 [heading reworded for this package]; nothing above rewritten)
- Line 3 ("rule written ... BEFORE the build, the file or any online number existed") overstates what the files show. File times: tiered file 02:04:47, this README last saved 02:07:27 at that point, online reference finished 02:09:54. The files therefore show only that the rule could have been written before the online number; and because this README has been rewritten since (appended sections, the 03:13 text fix), the file times cannot show even that for line 3 itself. Read it as: the author states the rule was written before the online number.
- The repeat-rule section (02:54:03) had control characters where a PowerShell here-string turned backtick sequences into tab, backspace and carriage return (the review saw it at the mention of tier_ab2.py and report_<run>.md). It was restored before the first launch of the repeat run (03:13, logged in LOG.md with the SHA256 of the restored file); the wording is unchanged.
- The kept list inside the tested tiered file is exactly exp_list3/keep3_65536.txt (list v3): MEASURED by reading the file's pruned_head.ids metadata (65,536 ids, identical set; tail ids 86,400, disjoint, together the whole vocabulary of 151,936). It shares 48,900 ids with list v2 (keep2_65536.txt, which is exactly the list inside the pruned file st-prune2-65536.gguf, also read from its metadata). So the tiered and pruned files keep different tokens. keep3_65536 is not published (one source, AutoMapper, has unclear licence terms); the AutoMapper-free list keep3noAM_65536 shares 65,255 ids with it.
- The main session's 30-question run on the tiered file used the first tiered build (v1, session2/build/tiered). Check B shows v2 gives byte-identical logits to v1 with the head on (tiered file and pruned file), so those answers carry over to v2 through identical logits; the questions were not re-run with v2.
