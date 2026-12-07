# session2: disclosures

Paths are relative to the repository root. This file lives at `benchmarks/session2/DISCLOSURES.md`. The experiment pages (`results/session2_*.md`) and `benchmarks/session2/INDEX.md` point here by item number (items 1 to 32) or section number.

The session2 package was made with review notes that are not published (they name unfinished work). This is their public version. It keeps their item numbers 1 to 23 and adds items 24 to 32. Nothing was fixed in the originals or hidden in the package: where a page corrects an original, the page says so.

Labels as in the experiment pages: MEASURED (run here, raw file named), CALCULATED (arithmetic from measured inputs), CLAIMED (someone else says so), SOURCE-READ (read in source code, nothing run).

Who is who: "the session2 author" wrote this package. "The project's other session" coordinates the project, set some of the rules and bars used here, and publishes the pages. The original READMEs, scripts and notes copied as found call it "the main session"; the pages call its own experiments "the main project".

## 1. How the copies were made

- A packing script copied the files from the session2 working folders on 2026-12-07, in several passes from 02:50 (computer clock); the files of the kernel tests were staged at 04:23. An original can have changed after its copy. The session2 folders had no version control, so file creation and last-write times are the only record of when a file was written.
- Originals that changed while the package was made: `exp_head/README.md` and `exp_prune/README.md` (correction note added 02:01 to 02:02), `exp_head/headana.cpp` (changed 01:50 and 02:02; withheld, section 4), `tools/hash_models.py` (one entry added 02:12; left out of the copy, section 3).
- At 02:49 a note was appended to the original READMEs of the top-k, pruned-head, real-prompt and up-skip experiments. It pointed to an independent review and to the session's report, neither of which is published. In the copies its pointer sentence is replaced (section 3).
- The pages were corrected after independent reviews. Each correction is stated in the page it concerns.
- The files of part one, the B0 timing window and the speculation sweep (`results/session2_b0.md`, `results/session2_speculation.md`) were added to the package after the last of those runs ended at 06:19:21.

## 2. Inconsistencies found

**Item 1. `data_gen` holds 33 answers, not 32.**
- Values: `benchmarks/session2/exp_head/prompts_gen.txt` holds 32 prompts and one header line. `results/raw/session2_head/data_gen/stderr.txt` ends with "prompt 33 done (6652 positions)". The exp_head and exp_prune READMEs said 32 until the correction note of 02:02 (quoted in `results/session2_head.md` and `results/session2_prune.md`). `results/raw/session2_sparse/original_README.md` was not corrected and inherits the issue.
- Likely mechanism (SOURCE-READ, not tested). The header line contains the two characters `\n` ("one per line, \n = new line"). llama.cpp's common argument code processes escapes in the prompt by default (`params.escape = true`, `common/common.h` about line 594; `string_process_escapes`, `common/arg.cpp` about line 948). So the header becomes two lines. headlab (`exp_head/headlab.cpp` line 241) skips only lines that start with `#`, so the second half of the header became prompt src 0.
- Effect: the fit/test split is by src parity. `headana.cpp` (lines 341 to 344, not in this package) and `sparse_ana.cpp` (line 60) put src 0 in the fit half. So the test-half results do not include the extra answer. All-position results (the coverage table of exp_prune) and the data_gen replay of exp_sparse do include it. The effect on the percentages was not recomputed.

**Item 2. Threads of the gen dump: 8 against 6.**
- `results/raw/session2_head/original_README.md`, Data heading: "8 threads". `results/raw/session2_head/data_gen/stderr.txt` line 9: "n_threads = 6" (`run_dump.ps1` passes `-t 6` for gen). The text dump used 8 (`data_text/stderr.txt`). The dump is not a timing run, so the numbers should not depend on it; it is a wording error.

**Item 3. "256 greedy tokens each" against answers that stop early.**
- `original_README.md` of exp_head and exp_prune: "32 chat prompts, 256 greedy tokens each". `data_gen/stderr.txt` shows answers stop at the end-of-answer token. Example: prompt 7 has 1590 - 1482 = 108 positions. Total 6,652, not 33 x 256 = 8,448.

**Item 4. Residual term of the certified bound: 65 to 110 against 48.1 to 110.9.**
- `results/raw/session2_head/original_README.md` (quoted in `results/session2_head.md`): "65 to 110". The debug lines in `results/raw/session2_head/results_static_65536.err`: 48.1 to 110.9 across ranks 16 to 128; 65.9 to 110.9 for ranks 16 and 32 only. The verdict (0 percent certified) does not depend on it.

**Item 5. The exp_gap README is out of date.**
- `results/raw/session2_gap/original_README.md` line 3: "not run yet ... about 20 minutes, 45 launches". The raw file has 70 launches for the counted run (`results/raw/session2_gap/launches.jsonl`, run id gap20261207T013106) and the README has no results section. `results/session2_gap.md` takes its results from the raw files and the generated report.

**Item 6. The exp_head README is out of date.**
- `results/raw/session2_head/original_README.md` status line: "code written, not built or run yet", no results section. The proxy comparison it describes has no output file. `results/session2_head.md` takes its results from the raw files and the session log (not published).

**Item 7. Numbers with no raw file.**
- exp_prune offline coverage table: the output of `cover.py` was not kept. Only the v2 65,536 top1_in values can be checked (0.99813 and 0.99519 in `results/raw/session2_head/results_union_static_pred.txt`, matching 99.81% and 99.52%).
- exp_prune online check: the offline prediction "99.690 percent (19 misses)" for the same 6,120 positions has no output file. The measured side (99.690 +/- 0.071) is in `results/raw/session2_prune/kld/cmp_p2on_vs_p2off.txt`.
- exp_sparse: the session log's 10-token correctness check ("84.9 / 24.3 / 63.1 MB per token") and the v1 30-token smoke run (disclosed in the README) have no output files.
- exp_gap: the session log's 16-token check of the fixed `--load-mode none` cell has no output file.
- The pruned-head sanity texts (`sanity_*`) and the top-k sanity texts are kept, but their command lines were not recorded.

**Item 8. `gap_ab.py` names an option it does not use, and a time in a comment.**
- `benchmarks/session2/exp_gap/gap_ab.py` line 10 (docstring): "cli_greedy with --no-mmap". The code (line 79) passes `--load-mode none`, because b13024 has no `--no-mmap`. The comment there says "fixed 01:33", but the rerun that uses it has run id gap20261207T013106 (started 01:31:06), and the session log says the fix was made and checked before the lock was retaken at 01:31. In `launches.jsonl` all 5 `cli_nommap` launches belong to that rerun and use `--load-mode none`; no line contains `--no-mmap` (the failed launch of the stopped run has no line).

**Item 9. `gguf_add_pruned_head.py`: its docstring claimed more checks than the code makes.**
- Original docstring (lines 6 to 7): "sampled hashes of the start, middle and end of each tensor, and a full hash of output.weight vs the rows of output.pruned".
- Code (lines 74 to 83): for each original tensor it compares 256 bytes at offset 0 and at offset 4096 (no middle, no end, no hash). Then it compares a SHA256 of the kept rows as read from the source with a SHA256 of `output.pruned` as written (not a full hash of `output.weight`). The printed "checks passed" lines were not kept.
- Status: the docstring of the package copy states what the code does (marked in the docstring; the code is unchanged). The original is unchanged.

**Item 10. Header line of the v2 kept lists.**
- `results/raw/session2_prune/keep2_32768.txt` (and `keep2_49152.txt`, `keep2_65536.txt`) line 1: "6339 forced (special + single byte)". The v1 lists say "549 forced (special + single byte)". 6,339 includes the 5,856 ASCII tokens without a letter or digit that v2 forces in (549 + 5,856 = 6,405; the 66 difference is presumably the overlap with the single-byte tokens, not checked). The label "(special + single byte)" is out of date for v2.

**Item 11. A rounded value in session2's plan.**
- The speed table of session2's plan file (not published): 332 MB per token gives "112" tokens/s at 41.7 GB/s. `results/raw/session2_calc/framing_output.txt` gives 111.7 for 330 MB; the model gives 111.1 for 332 MB (332 / 41.7 + 1.04 = 9.00 ms, CALCULATED). `results/session2_calc.md` uses the script's numbers.

**Item 12. exp_sparse names the wrong position count.**
- `results/raw/session2_sparse/original_README.md` line 7: "`exp_head/results_sparse.txt`, 6,652 chat steps": 75.4% off. `results/raw/session2_head/results_sparse.txt` line 1: "positions read 18940" (both sets, 12,288 + 6,652), and line 9: the 0.7543 is "on the test half". `results/session2_sparse.md` states the raw file's version.

**Item 13. 72.5 percent and 61.6 MB have no matching raw value.**
- `results/raw/session2_sparse/original_README.md` line 8: "skipping 72.5% of them saves about 61.6 MB" (0.725 x 85 = 61.6). The raw values: 75.43% off on the test half (`results_sparse.txt`), 74.7% off in the gen replay (1 - 0.2528, `results/raw/session2_sparse/results_gen.txt`), 76.5% off in the text replay (1 - 0.2350, `results_text.txt`). `results/session2_calc.md` uses 0.76. The CALCULATED bound is copied unchanged into `results/session2_sparse.md`, as found.

**Item 14. "(partial)" in the exp_prune coverage table is not explained.**
- `results/raw/session2_prune/original_README.md` lines 51 to 52: the v1 32,768 and 65,536 gen top1_in values are marked "(partial)", and nothing in the README or the session log says what is partial.
- Status: an independent review re-ran `cover.py` on the dumps and found that these v1 gen rows came from part of the chat set. Full-set values, as given by the project's other session from that review and not recomputed for this package: 93.13 / 9.2 / 6.8 at 32,768 rows and 98.39 / 53.5 / 1.55 at 65,536 (top-1 / top-40 / dropped mass), against 94.9 / 11.1 / 5.1 and 98.45 / 54.8 / 1.5 in the original. `results/session2_prune.md` shows the full-set values and says what the original showed.

**Item 15. Clock times written by the author are estimates.**
- The session log (not published), entry 02:00 to 02:20: some clock times the author wrote earlier ran ahead of the computer clock, and file system times are the record. The cases named there are not in this package.
- An independent review found more: the exp_gap fix note "01:33" (the rerun started 01:31:06, `gap_ab.py` saved 01:30:49), exp_topk "00:38" (the first launch, a warm-up, was at 00:37:36), exp_sparse "01:27, BEFORE the real run" (the first replay ran 01:26:05 to 01:27:57).
- Status: every "rule written before the data" statement in the experiment pages says what the author states, whether the file system can confirm it, and what the files do confirm (spec files, seeded launch order, script file times). File times were read from file metadata (creation and last-write times).

**Item 16. Two small differences between figures of the project's other session and the raw files (raw files used).**
- Head off against the official build: the project's other session wrote "61.86 vs 61.85". `results/session2_prune_launches.md` prints 61.86 (p65k-off) and 61.84 (official-orig). The package uses 61.84.
- 2 experts, perplexity against llama.cpp's base: the project's other session wrote "+48.0%". From `kld_s2.jsonl`: 16.322582 / 11.03287 = +47.945%, which rounds to +47.9%. The package uses +47.9%. The other three (+7.4%, +11.9%, +55.2%) match (CALCULATED: 7.359, 11.897, 55.186).
- Status: the project's other session agreed that the raw values are right.

**Item 17. Perplexity cost of the tiered head: +0.45 percent against +0.33 percent.**
- `exp_tier/README.md` line 46 (raw copy `results/raw/session2_tier/original_README.md`): perplexity 11.0619 against 11.0126, +0.45%. That is PPL(Q)/PPL(base) from the KL mode of `llama-perplexity` (`kld/cmp_tier_vs_off.txt`: 1.004482). PPL(base) comes from the base file, which stores log-probabilities in 16 bits, and reads low even when a program is compared with itself: `kld/cmp_stock_vs_stock.txt` prints PPL(Q)/PPL(base) = 1.001134 for the unmodified build against its own reference.
- The programs' own estimates on the same positions: 11.0619 with the tiered head (`kld/base_tierv1_on.txt`, `kld/base_v2_tieron.txt`) against 11.0251 with the head off (`kld/base_off.txt`), +0.33% (CALCULATED: 11.0619 / 11.0251 = 1.00334).
- Status: `results/session2_tier.md` gives +0.33 percent and explains why the KL-mode ratio overstates the change.

**Item 18. `build_stock.ps1` does not build the `llama-bench` of the `b_st_*` cells.**
- `exp_tier/build_stock.ps1` builds only `llama-perplexity` and `llama-completion`. The `b_st_orig` cells of both timing runs ran `llama-bench` from `session2/build/stock` (program field of both launch files). That build folder's log (not published) shows 4 later build steps of `llama-bench` in the same folder (`llama-bench.exe` written 02:15:27); the command is not in any script.
- Status: disclosed in the `exp_tier/` row of `benchmarks/session2/README.md` and under the repeat-run table of `results/session2_tier.md`; the script is unchanged. A rerun needs `llama-bench` added to its `--target` list.

**Item 19. The stock-file test's base-file hash comparison has no saved output.**
- `run_stock2.ps1` printed the SHA256 of `kld/base_stock.bin` and `kld/base_tierbin.bin` to the console; that output was not saved.
- Status: `results/raw/session2_tier/kld_bin_sha256.txt` gives the SHA256 of every logits file that was still on disk, computed afterwards, including `base_tierbin.bin`.

**Item 20. Files the tier material names that were not in the package.**
- `run_online.ps1` (ran the online check; its path is in the error lines of `kld/base_off.txt` and `kld/cmp_tier_vs_off.txt`) and `build_tiered2_stdout.txt` (its line "-- UI: embedded 0 assets" is the source of that statement in `results/session2_tier.md`). Status: both are now in the package (`benchmarks/session2/exp_tier/run_online.ps1`, `results/raw/session2_tier/build_tiered2_stdout.txt`).
- Named in `results/raw/session2_tier/original_README.md` and not in the package by design: the tool and the analysis code that wrote the tiered file and its tail; the file of kept list v3 and the rule of the later experiment that chose the tiered setting; the session log; session2's model hash list.

**Item 21. The tiered experiment's `original_README.md` copy keeps its references to the later kept-list experiment.**
- Lines 3 (the setting was chosen by that experiment's rule, with its offline numbers), 7 and 152 (the kept list file), 18 (the offline analysis). In the other copies such references were removed (section 3). Here they are part of the record that `results/session2_tier.md` also states, so they are left as found. The same folder name appears in line 5 of `results/raw/session2_tier/offline_pplpos.txt` (the path of the kept-list file), left as found for the same reason.

**Item 22. `results/session2_sources.md` and `benchmarks/session2/README.md` said nothing derived from AutoMapper is published.**
- Wording before the review: "nothing derived from it is in this package"; the list of withheld files ("Withheld: ... the tiered-head result files built on them (`tier_keep3_*.txt`)") is unchanged. `results/session2_tier.md` publishes the measurements of the tiered file, whose list `keep3_65536` was counted with AutoMapper included, and the package holds `offline_pplpos.txt` (a tiered-head offline result on that list; no ids or counts in it).
- Status: both files say that no ids, counts or text derived from AutoMapper are published, and that the tiered file's measurements are (marked "[Added after an independent review (2026-12-07):]" in the sources file). This is a licence judgment call (section 5).

**Item 23. Smaller points.**
- The "Files" table of `results/session2_tier.md` did not name `build_stock.ps1` and `build_tiered.ps1`. Status: it names all build and check scripts.
- `apply_patch_tiered2.py` (docstring) and `run_checks_v2.ps1` (comment) name an unpublished independent review by its internal file name. Left as found.
- `window_tier.ps1` and `window_tier2.ps1` delete the project's timing lock file at the end (stated in `results/session2_tier.md` for the second).

**Item 24. The published `tier_ab.py` is not byte-identical to the file that ran the first tiered timing run.**
- Before the first launch, at 02:26:18, the session log recorded the SHA256 of `tier_ab.py` as `91d8a0454235c6b077dd71800666e1085dbc9234eca698cdf45490788a0842f7`. At 02:48:53, after that run, a `TIER_TB_BIN` override was added for the repeat run (line 26: an environment variable that can choose the folder of the tiered program; the session log records the change at that time). The published file is this later version (SHA256 `ddf8cc5d0c3b5682...`). Without the variable the program path is the one that ran, so the first run's behaviour is not affected (and that run is not used for any claim).
- `tier_ab2.py` (its docstring) and the repeat-run rule in `results/raw/session2_tier/original_README.md` (written 02:53 to 02:54, after the change) say that `tier_ab.py` is or stays unchanged. That does not hold against the first run's file. Both copies carry a marked note (section 3), and `results/session2_tier.md` prints every SHA256 logged before the two runs and says which still match a published file.

**Item 25. "Exact" in the up-skip page was too broad.**
- `results/session2_sparse.md` said "This is exact: no quality cost" (Idea and Results) and "exact skip" in its title, from the reasoning that a row times 0 adds 0. The op built later (section "Exactness of the built op" there) gives logits files (16-bit log-probabilities at every position) and texts that are byte-identical to those of the dense op in the same plain weight layout (E1), but that layout shifts the output against the stock program, which computes the up weights with a repacked kernel: mean KL 0.005231, same top 96.683 percent (E2, MEASURED).
- Status: the title, both sentences, the result line, `results/session2_calc.md` (two rows and a sentence) and `results/session2_head.md` (one line) say so; the original README copy carries the note that was appended to the original at 04:20:57 (it says "bit for bit" and cites E0 and E1: read it as byte-identical logits files (16-bit log-probabilities of every token at every position) and byte-identical texts for E1; for E0 the evidence is identical KL result lines and byte-identical texts, since no logits file of mode 3 was written). The kernel README copy (`results/raw/session2_kernel/original_README.md`, lines 18, 42 and 106) says "bit for bit" for E0 too, on the same evidence; left as found. Found by the session2 author when reading the kernel results, before any timing.

**Item 26. Null fields in `results/raw/session2_kernel/results.json`.**
- `mean_kld`, `mean_ppl_q` and `mean_ppl_base` are null: the patterns of `run_tests.py` expect one space after the plus-minus sign, and llama-perplexity prints three. So `ppl_q_P3_vs_P2` compares null with null, and `prints_0.000000_and_100.000%` is false. `mode_logged` and `op_logged` are null for the reason in item 27. `run_tests.py` is unchanged (its SHA256 was logged before the tests).
- The values cited in the pages come from the raw `.out` files (`results/raw/session2_kernel/e_runs/`) and from check V. Explained in `results/raw/session2_kernel/original_README.md` (note of 04:20:57).

**Item 27. The logs of the kernel tests cannot show which up op ran.**
- llama.cpp's memory-fit step loads the model first and turns libllama's info and warning lines into debug lines, which the `-lv 4` of the tests does not print (SOURCE-READ, `common/fit.cpp` and `common/log.cpp`). The op prints its mode and op lines once per process, during that step.
- Check V (rule written before it ran) reran the same binary for 8 tokens at `-lv 5`: mode 1 logs the sparse op, mode 2 the dense op, modes 0 and 3 no op line, and no log has a fallback warning (`results/raw/session2_kernel/check_v/`). A first attempt started no program, because the script gave Windows a relative program path it did not resolve; `check_v_run.py` as published passes the absolute path (the recorded command stays relative). The three check V scripts ran as `vcheck_rule.py`, `vcheck_run.py` and `vcheck_result.py` and were renamed when copied into `session2/kernel_sparse/`; content unchanged (their first lines still give the old names).

**Item 28. The kernel README says `sparse_up.diff` has CRLF line endings; it has LF.**
- `results/raw/session2_kernel/original_README.md` line 69 (as found): "the b13024 zip has CRLF line endings and so does the diff". The published diff, byte-identical to the original, has 381 lines and no carriage return (MEASURED); the five source files it changes have CRLF line endings.
- An independent review checked that it applies cleanly to pristine copies of the five files (`git apply --check`, also with `core.autocrlf=false`, and GNU `patch -p1 --dry-run`); applied, the five files were byte-identical to the source tree that was built. `benchmarks/session2/INDEX.md` states the LF endings; the original README stays as found.

**Item 29. The replay-based speeds of the up-row skip are retracted as model speeds.**
- `results/session2_sparse.md` gave a CALCULATED effect of about -0.8 ms per token from the replay benchmark (pruned file 73.7 to about 78 tokens/s, original 61.8 to about 65, "+5 to +6 percent"). `results/session2_calc.md` lists the row-granular up skip in two rows of its first-principles table (486 MB, 70.5 tokens/s; 306 MB, 107.4 tokens/s with a head preview).
- The B0 timing window then timed the built op (`results/session2_b0.md`, MEASURED, `llama-bench`, original file, 4 threads, rule written before the data). The op was 0.153 ms per token slower than the stock path of the same program (-1.0 percent, interval -2.8 to +0.9, not clear). The skip itself saves 0.141 ms against the dense op in the same layout (0.475 ms at 3 threads), and the plain layout costs 0.294 ms (not clear; at 3 threads 0.534 ms, -3.1 percent, clear).
- Status: both pages carry a marked note at the place of the claim. The replay results, the exactness results and the original README copy are unchanged. Found by the session2 author's own timing run.

**Item 30. Rule files of part one, the B0 window and the speculation sweep: SHA256 values logged before the runs.**
- The session log (not published) recorded these values before each run:
  - 05:20:17, full values: part one's README `e02349f0a5568aeb5633e95938972f75bb002fd7fcd0f9e4473f40541932408c` and `run_part1.py` `2a7432cab8f9bae1d4ad622afb5d64e91605eec157101c7e1bad82c907ee7e38`. The first step started 05:20:27.
  - 05:27:29, first 16 hex digits: the B0 window's README `5b4c6bf00ff6c408`, `prompts.json` `52c806fa2fcffd8b` and `b0_window.py` `2279e9274f6b1048`. The window started 05:28:20.
  - 05:49:12, first 16 hex digits: the sweep's README `a021389149abee80`, `prompts.json` `ec6f24094cc83a95`, `make_prompts.py` `b9579d6e8e249749` and `s1_window.py` `89bcaa92939a41c4`. The first S1a launch started 05:49:23.
  - 06:00:41: `selection.json` `28c741df102be1bd`, written 06:00:26 by the fixed rule. The first S1b launch started 06:01:07.
- Full SHA256 values of the published copies, which are byte-identical to the originals:
  - `results/raw/session2_b0/original_README.md` `5b4c6bf00ff6c4086c471073a03781b8d8e435204d5a609ba39bc2cf62b520f7`;
  - `benchmarks/session2/exp_b0/prompts.json` `52c806fa2fcffd8bc7fa330eb2aee1de8da5becbf8a62bad5d5fd6bdb7092552`;
  - `benchmarks/session2/exp_b0/b0_window.py` `2279e9274f6b104855baee1de51cb99eee8346b245d1a3a5730e8751a3925f13`;
  - `results/raw/session2_speculation/original_README.md` `a021389149abee8075434ced54a1988a3ed485f589cf1c555e4c09722a4811a2`;
  - `benchmarks/session2/exp_s1/prompts.json` `ec6f24094cc83a9589ee2dca34c1d118c232343706fba8e352a99659156bf5c6`;
  - `benchmarks/session2/exp_s1/make_prompts.py` `b9579d6e8e2497496387c108a51ab5092822ff103ceae0a17c0005a51e5fd0e0`;
  - `benchmarks/session2/exp_s1/s1_window.py` `89bcaa92939a41c48fdded2b7adc499998d522ac9a831e720be9933b893ad62d`;
  - `results/raw/session2_speculation/selection.json` `28c741df102be1bd3533a120e14c4c239072603ec983e9faa1112c211960bc76`;
  - part one's two files as logged above (`results/raw/session2_b0/part_one/original_README.md`, `benchmarks/session2/exp_nr_quant/run_part1.py`);
  - written after the data, for identification only: `benchmarks/session2/exp_s1/analyze_s1.py` `22c2d28579b0fe19a72f13530b5e9852122bcd8ad76efc860e6c810d7971ccdc` and `benchmarks/session2/exp_s1/check_kept.py` `c5186ecfe0835147a6dca4c638c449a204f5c3e21a115f1777d0276a3e031f68`.
- The files' last-write times agree: part one 05:18:57 and 05:19:55; the B0 window 05:23:17 to 05:24:35; the sweep 05:45:38 to 05:47:20.
- `analyze_s1.py` and `check_kept.py` were written after S1b. Their outputs describe and explain the results; no decision rests on them. `check_kept.py` was corrected twice before the published run: printing the result failed on a character the Windows console could not show, and the tokenizer's space mark was then shown as a symbol. The counts did not change between the first and the published run.

**Item 31. What the new raw folders do not hold.**
- The console output of part one, of the B0 window and of S1a went to the session's temporary task output and was not kept. Part one's step records are `steps.jsonl` and `results.json`, and every launch value of the two windows is in the launch files and reports. S1b's console output is `confirm_stdout.txt`.
- Deleted after hashing, with the agreement of the project's other session: part one's 1.86 GB base logits file and the three variant models (`results/raw/session2_b0/part_one/large_files_sha256.txt`).
- The original READMEs name `package_notes/NEXT_STEPS.md` (session2's plan) and `exp_b0/RESULTS.md` (session2's result note on the window). Neither is published; the window's results are in `results/session2_b0.md` and `results/session2_speculation.md`.
- Machine load in the sweep:
  - In S1a (screening only), launches 0, 7 and 15 began above 30 percent (45, 47 and 34).
  - In S1b, launch 0 began at 57 percent, and launch 3's load is null in `launches.jsonl` (not recorded).
  - The sweep's README has no load rule. With both S1b launches left out, every S1b decision is unchanged (`results/raw/session2_speculation/analysis_s1.md`, section C).

**Item 32. The pruned head miscopies identifiers outside its kept list, in Python, Roblox Luau and JSON (found after `results/session2_prune.md` was published).**
- MEASURED in the speculation sweep (`results/session2_speculation.md`, S1b, v2 program, pruned file, one prompt per type, 6 head-on requests each: 3 without and 3 with speculation), against the head-off answers of the same program:
  - Luau: `FindFirstChild("Coins")` copied as `FindFirstChild("Coin")` without speculation and as `FindFirstChild("playerstats")` with it. The head-on answer without speculation also:
    - indents with spaces instead of the script's tabs;
    - renames `getCoins` to `getCoinPlayer`, and then indexes the function (`getCoinPlayer[player]`) instead of calling it;
    - writes `script:FindFirstChild("pad")` for `script.Parent` and `hit:FindFirstChild("character")` for `hit.Parent`;
    - calls `Players:FindPlayerFromCharacter`, which is not a Roblox API (the script calls `Players:GetPlayerFromCharacter`);
    - drops the `PlayerRemoving` cleanup;
    - like the official answer, does not add the requested feature (the official answer is the input script byte for byte).
  - JSON edit: seven keys renamed that the head-off answer copies exactly (`max_players` became `max_users`, `round_length_seconds` `round_duration`, `friendly_fire` `friendly`, `voice_chat` `voice`, `difficulty` `diff`, `bonus_per_capture` `capture`, `admins` `managers`) and one key invented (`"harbor_diff": "hard"`); all 6 requests.
  - Python code prompt: `summarize_order` for `summarize_orders`, the keys `"quantity"` and `"discount"` written as `"Quantity"` and `"Discount"` (the code would raise a KeyError), and the requested rename not done (the official answer did not make it either: it is the input code unchanged up to the 256-token cap); all 6 requests.
  - Python refactor: `monthly_payout` where the task asked for `monthly_payment`, and the second function `schedule` left out (142 tokens against 247); all 6 requests.
  - Summary: wording changed ("The librarians" became "The staff").
  - On the JSON, Python and summary prompts the head-on answers are the same with and without speculation, so the text check of the speculation rule passed although the answers are wrong copies.
- Outside the 65,536 kept ids (`results/raw/session2_speculation/check_kept.md`, MEASURED): 10.3 percent of the Luau prompt's tokens and 13.3 percent of the official program's Luau answer tokens, among them `Coins` (id 69602), `FirstChild` (id 85661) and the tab-indented `\tlocal` and `\tlast` (these two counted in a post-hoc re-run of the same tokenization; `check_kept.md` lists only 8 example tokens per prompt); 1.2 to 1.6 percent on the two Python prompts (among them `_orders`, `quantity`, `discount`, `_payment`); 3.4 and 3.5 percent on the JSON edit.
- Likely cause (post-hoc check, not tested by restoring the tokens): these tokens are not in the kept list. The list was counted on four sources: English instruction data, GSM8K, the Python standard library and the llama.cpp sources. Python was one of them, so the miscopied names are identifiers that were rare in its four sources, not only names from other languages.
- Status: `results/session2_prune.md` keeps its statements and has a marked bullet added to its list of costs.

## 3. Changes made in the published copies (all marked where the reader sees them)

Original READMEs (`results/raw/session2_*/original_README.md`):
- `session2_prune` line 80 and `session2_head` line 38: in the 02:02 correction note, one sentence and one clause that name later, unfinished work are replaced by bracketed markers (2 places in each file).
- `session2_topk` line 52, `session2_prune` line 83, `session2_gap` line 29, `session2_sparse` line 62: the 02:49 note's pointer sentence (it named an unpublished review file and the session's report) is replaced by a marked line saying the corrections are applied in the package's results files and listed in this file.
- `session2_gap` and `session2_tier`: the heading of the notes of 03:33:56 is reworded for this package (marked); the original names the review by an internal name.
- `session2_tier`: a marked note after the runner line of the repeat-run rule (item 24).
- `session2_sparse`: the note of 04:20:57 on the exactness of the built op, appended to the original, is appended here too (its path pointer changed to the package page, marked "[pointer changed for this package]").
- `session2_b0`, `session2_b0/part_one` and `session2_speculation`: as found, byte-identical to the originals (SHA256 in item 30).
- `session2_tier` (apart from the two changes above) and `session2_kernel` are otherwise as found. Both name files that are not in this package (for the tiered experiment, items 20 and 21).

Scripts (`benchmarks/session2/`):
- The seven build scripts name the Visual Studio `vcvars64.bat` through `$env:ProgramFiles` instead of a literal drive path. `exp_prune/build_pruned.ps1`, `exp_tier/build_tiered.ps1` and `kernel_sparse/build_sparse.ps1` configure with `-DLLAMA_USE_PREBUILT_UI=OFF`, which the builds that ran did not have (marked in the scripts; `benchmarks/session2/README.md`, "Build notes").
- `tools/hash_models.py`: the seventh entry, added at 02:12 for a model of an unfinished experiment, is removed, so the list is the six files that produced the hashes cited here.
- `tools/gguf_add_pruned_head.py`: docstring (item 9).
- `exp_topk/kld_s2.py`: in 6 regular expressions `:` is written `[:]` (5 x `KLD[:]\s`, 1 x `top p[:]\s`). Same matches, checked on the 7 KL outputs in the package before the change was kept; the original text matched the privacy scan's drive-path pattern.
- `exp_tier/tier_ab2.py`: one marked comment line added at the top (item 24). Without that line the file is byte-identical to the one whose SHA256 was logged before the repeat run.

Raw data:
- Absolute paths made relative to the project root (forward slashes inside JSON): `results/raw/session2_gap/launches.jsonl` (115 places), `run_gap_stdout.txt` (4), `results/raw/session2_head/run_dump_stdout.txt` (12), `data_text/stderr.txt` (1), `data_gen/stderr.txt` (1); `results/raw/session2_tier/offline_pplpos.txt` and 15 `llama-perplexity` logs in `kld/` (27 places). Every line of the jsonl files was checked: each original line re-serialises to itself, then parse, rewrite, dump, parse again.
- `results/raw/session2_kernel/e_runs/`: in the 13 P and G `.log` files the absolute project folder is replaced by `<project>\` (16 places).
- The absolute project folder is replaced by `<project>\` in `results/raw/session2_b0/part_one/` (4 logs, 16 places) and `results/raw/session2_speculation/server_logs/` (69 logs, 69 places); nothing else in them is changed. In each server log the one place is the model file's path in the `loading model` line; no other file path is in them. `results/raw/session2_b0/part_one/large_files_sha256.txt` is converted from UTF-8 with a byte-order mark to UTF-8 without; the text is unchanged. The launch files, reports, `selection.json`, `confirm_stdout.txt` and the two analysis outputs are copied unchanged (they hold relative paths only).
- Pages: `results/session2_sparse.md` and `results/session2_calc.md` carry marked notes on the retraction (item 29); `results/session2_prune.md` carries a marked bullet on the identifiers outside its kept list (item 32).
- Encodings converted to UTF-8 without a byte-order mark: from UTF-16 LE the 5 `kld_st-*.txt` logs and the 4 `data_text/*`, `data_gen/*` logs; from UTF-8 with a byte-order mark `window_gap2.ps1`, `run_gap_stdout.txt`, `run_gap2_stdout.txt`, `results_gen.txt`, `results_text.txt`. The text is unchanged. The greedy text files of the tiered experiment are byte-exact copies (byte-order mark kept), because their SHA256 values are cited.
- llama-bench JSON: no host or user fields were present; `model_filename` holds file names only; `cpu_info` kept.
- Launch reports: the raw-data path is mapped to `results/raw/session2_*` (marked), with title notes in `results/session2_gap_launches.md` (3 of 9 cells use the patched build) and `results/session2_tier_launches.md` (which build each cell ran), and a top note in `results/raw/session2_tier/report_tier20261207T022624.md` (first run, does not count by its validity rule, not used).

## 4. Left out on purpose

- `exp_head/headana.cpp`, which wrote `results_static_65536.*` (the certified-fallback result). Code of a later, unfinished experiment was added to it after that result (01:10 to 02:02), and no copy from before those changes was found. It is withheld rather than published in a form that did not run.
- The session overview files (report, session log, plan, sources list, model hash list): they mention unfinished work and research notes. The SHA256 values of the model hash list are repeated in the experiment pages; the sources and licences are in `results/session2_sources.md`.
- Files of later or unfinished experiments, other research notes, and everything on the never-include list: model files, built programs, the Python environment, llama.cpp sources, downloaded text, binary dumps.
- Derived files withheld for licence reasons: every token-count table, and the files derived with AutoMapper (`results/session2_sources.md`).
- From part one, the B0 window and the speculation sweep: the smoke tests (the part-one quantizer dry run, 1 B0 and 17 S1 server logs), the console output of part one (its records are `steps.jsonl` and `results.json`), of the B0 window and of S1a (not kept, item 31), and session2's own result notes per experiment (the pages take their numbers from the generated reports and raw files).
- Large or redundant raw files: the base logits file (1.86 GB) and the three variant models of part one (deleted after hashing, `results/raw/session2_b0/part_one/large_files_sha256.txt`), the 1.9 GB logits files of the tiered experiment and the three 1.86 GB logits files of the kernel tests (SHA256 values in `results/raw/session2_tier/kld_bin_sha256.txt` and `results/raw/session2_kernel/kld_base_sha256.txt`; the kernel files were deleted after hashing), the `.err` logs of the tiered experiment, the Q2_K tail bytes, the kernel tests' smoke runs and exit-code files, and the full check V logs (about 550 KB each; the lines that matter are in `check_v/V_lines.txt`).

## 5. Licence judgment calls

- The kept lists `keep_*.txt` (v1) and `keep2_*.txt` (v2) are derived from downloaded third-party text (Stanford Alpaca CC BY-NC 4.0, Databricks Dolly 15k CC BY-SA 3.0, GSM8K train MIT) and local files (the Python standard library, PSF License Version 2; the llama.cpp b13024 sources, MIT). They hold token ids only, no text. v2 was allowed by the project's other session; v1 comes from the same sources and is published on the same basis.
- No token-count table is published until the owner decides (they are the closest thing to the NC and SA licensed chat data): exp_prune's `counts.json` (same sources as v1 and v2, without AutoMapper or Leipzig) and the counts of the AutoMapper-free v3 list.
- AutoMapper: its licence (the Reciprocal Public License 1.5 or a commercial licence with access terms) is unclear for this use, so no ids, counts or text derived from it are published. The measurements of the tiered file are published, although its kept list was counted with AutoMapper included (item 22).
- The AutoMapper-free v3 list is published: its sources are 15 public code repositories (MIT, Apache-2.0 or dual licences, from the licence files in the downloaded archives) and the Leipzig news corpora (terms page https://wortschatz.uni-leipzig.de/en/usage). The downloadable corpora are CC BY: on 2026-12-07 the session that maintains this repository read the terms page in a browser (nothing was downloaded or accepted; the page showed no gate). It says: "The data and applications provided by the project are protected by copyright. They are made available free of charge for private and scientific use under the Creative Commons licence CC BY-NC." and "The text corpora offered for download are made available under the Creative Commons licence CC BY." We rely on the second, more specific sentence. The session2 author did not open the page.
- The sanity texts (`sanity_*.out`) contain model output, kept as evidence for the failure they show.
- The prebuilt web UI that b13024's build downloaded (`results/session2_sources.md`, "Build-time download") was embedded only in builds that are not published, and never served. Its licence was not checked.

## 6. What was and was not tested for this package

- Patches: `patches/llama-b13024-pruned-head.patch` and `patches/llama-b13024-pruned-tiered-head-v2.patch` were applied with `git apply` to clean copies of the 3 files of the b13024 source; each result is byte-identical to the source tree that was built and measured. `benchmarks/session2/kernel_sparse/sparse_up.diff` was written by `make_diff.py`, which checked that it applies to the pristine source; an independent review applied it to pristine copies and got the built files byte for byte (item 28). None was built or run from the package.
- The recomputed means of the top-k, pruned-head and real-prompt launch files match their three speed reports.
- Each hand-over of the package came with a privacy scan of the whole package (user name, computer name, email parts, owner name, user paths, drive paths) and a check that every file is listed in `benchmarks/session2/INDEX.md` and every listed file exists.
- When part one, the B0 window and the speculation sweep were added: the scripts and original READMEs are byte-identical to the originals, and their SHA256 values match those logged before the runs (item 30). The decision tables of `results/session2_b0.md` and `results/session2_speculation.md` are copied from the generated reports; the CALCULATED values there come from `analyze_s1.py` and the speed model. Privacy scan and INDEX check as above.
- Not done: no experiment was rerun from the package, no script was run from the package layout, and the reproduce commands marked "reconstructed" were not executed.
