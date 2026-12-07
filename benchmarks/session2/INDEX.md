# Index of the session2 package

Paths are relative to the repository root. This file lives at `benchmarks/session2/INDEX.md`. One line per file of the session2 package. Start with the experiment READMEs in `results/session2_*.md`; `benchmarks/session2/DISCLOSURES.md` lists the inconsistencies found, the changes made in the published copies, what was left out and why, and what was tested.

## Package files
- `benchmarks/session2/INDEX.md`: this list.
- `benchmarks/session2/DISCLOSURES.md`: inconsistencies found in the session2 material (items 1 to 32, cited by the experiment pages), changes made in the published copies, what was left out and why, licence judgment calls, what was and was not tested for this package.

## Patches
- `patches/llama-b13024-pruned-tiered-head-v2.patch`: patch v2, the pruned-head change plus an optional low-bit tail and guards G1 to G5 (3 files under `src/`); the patch to use; checks A, B, C and its timing in `results/session2_tier.md`.
- `patches/llama-b13024-pruned-head.patch`: patch v1, the pruned-output-head change that produced the measurements (3 files under `src/`); no guards, do not use with backend sampling.

## Sources and licences
- `results/session2_sources.md`: third-party sources, licences, Leipzig attribution lines, what is withheld and why.

## Experiment READMEs (plain language; every number labelled MEASURED, CALCULATED or CLAIMED)
- `results/session2_calc.md`: first-principles arithmetic of bytes per token against tokens per second (no measurements).
- `results/session2_topk.md`: experts per token reduced from 4 to 3 or 2 (speed and KL divergence); fails the quality rule.
- `results/session2_prune.md`: pruned-vocabulary output head (65,536 of 151,936 rows); 73.7 tokens/s; at the line of its quality rule (fails by one position without a junk answer), never a candidate; it miscopies identifiers outside its kept list, in Python, Roblox Luau and JSON (`results/session2_speculation.md`, `benchmarks/session2/DISCLOSURES.md` item 32).
- `results/session2_gap.md`: real-prompt speed (llama-completion, llama-server) against llama-bench, for the original and the pruned file.
- `results/session2_sparse.md`: skipping inactive expert up rows: replay benchmark (row-granular skip passes its rule, group-of-8 skip fails) and the exactness check of the built op (exact against the dense op in the same plain layout; against the stock program mean KL 0.005231, same top 96.683 percent); its replay speeds are retracted as model speeds after the B0 timing run (`results/session2_b0.md`, `benchmarks/session2/DISCLOSURES.md` item 29).
- `results/session2_head.md`: offline head and expert studies: certified fallback (dead), the authors' head predictor and its union with the static list, expert neuron sparsity.
- `results/session2_tier.md`: tiered output head (65,536 exact rows plus a Q2_K tail, patch v2): +8.2 percent in llama-bench and +5.1 percent on real text, both clear; KL 0.004191; no recommendation over the Q4_0 head (96.3 percent of its real-text speed, bar 97); checks A, B, C.
- `results/session2_b0.md`: the built up-skip op timed in `llama-bench` (B0: FAIL, 0.153 ms per token slower than the stock path at 4 threads); `--no-repack` (KL 0.005989, 7.6 percent slower); experts requantized to Q3_K or Q2_K from Q4_0 (all fail the quality bar).
- `results/session2_speculation.md`: n-gram self-speculation in the official `llama-server` on six narrow prompts (S0, S1a, S1b): 2 to 2.5 times the decode speed (112 to 139 tokens/s) on answers that copy the prompt: on the code and Luau prompts the model reproduced its input instead of making the requested change (pure copies, the best case for drafting), and a summary quoted its text; answers that made a requested change gained less (the one code-prompt answer with the rename 1.15 times, on session2's v2 build; a JSON edit 1.3 to 1.5 times, 73 to 83 tokens/s); the gain on the requested code and Luau edits was not measured; nothing on free text, harmful on one refactor prompt (-5.8 percent with this PC's setting, -38.4 percent with key 8, draft 48); ngram-simple changed one greedy text; ngram-mod kept every text on the official program but changed two on session2's v2 build; with the pruned head the gain mostly disappears; how to turn it on and off (`--spec-type`, `LLAMA_ARG_SPEC_TYPE`).

- `docs/REACHING_100.md`: the push for 100 tokens/s (exp_100): 100 and more only as the total of 8 or 16 requests at once (106 to 152 tokens/s, about 10 to 15 each) or on answers that copy their input; not for one ordinary chat.
- `papers/06-qwen-coder-edit-speculation.md`: Qwen2.5-Coder-1.5B writes above 100 tokens/s (110 to 145) on four of six code-edit tasks with n-gram speculation (exp_100q); writing speed only (77 to 92 counting the prompt), one of the six edits exactly right; the 3B stays below 80; not for chat.

## Generated speed reports (every launch listed)
- `results/session2_topk_launches.md`: speed report of the top-k run.
- `results/session2_prune_launches.md`: speed report of the pruned-head run.
- `results/session2_gap_launches.md`: speed report of the real-prompt run (run gap20261207T013106; 3 of its 9 cells use the patched build).
- `results/session2_tier_launches.md`: speed report of the counted tiered-head run (run tier20261207T031310; patch v2 cells and one patch v1 cell, marked title note).

## Scripts: `benchmarks/session2/`
- `benchmarks/session2/README.md`: folder layout the scripts expect, inputs from the main repository, changes made for this package, limits and untested cases of the pruned-head patch, build notes, third-party data and licences.
- `benchmarks/session2/requirements.txt`: numpy version for the two predictor scripts.
- `benchmarks/session2/window_0124.ps1`: timing window of 01:24 (first real-prompt run, then the two replay runs).
- `benchmarks/session2/window_gap2.ps1`: timing window of the real-prompt rerun (01:31).
- `benchmarks/session2/tools/gguf_meta.py`: reads GGUF metadata (used by the other GGUF tools).
- `benchmarks/session2/tools/gguf_set_u32.py`: copies a GGUF file and changes one uint32 metadata value (experts per token).
- `benchmarks/session2/tools/gguf_add_pruned_head.py`: copies a GGUF file and adds the pruned output head.
- `benchmarks/session2/tools/hash_models.py`: computes the SHA256 values of the derived model files.
- `benchmarks/session2/calc/framing.py`: the arithmetic of `results/session2_calc.md`.
- `benchmarks/session2/exp_topk/speed_ab_s2.py`: blocked, randomized llama-bench runner (top-k run).
- `benchmarks/session2/exp_topk/spec_topk.json`: declared cells and comparisons of the top-k speed run.
- `benchmarks/session2/exp_topk/kld_s2.py`: runs and parses llama-perplexity KL divergence against the stored reference.
- `benchmarks/session2/exp_topk/run_kld.ps1`: runs the five KL measurements of the top-k experiment.
- `benchmarks/session2/exp_prune/apply_patch.py`: applies the pruned-head change to a copy of the b13024 source.
- `benchmarks/session2/exp_prune/build_pruned.ps1`: builds the patched programs.
- `benchmarks/session2/exp_prune/download.ps1`: downloads the text sources and the authors' head predictor (not in the package).
- `benchmarks/session2/exp_prune/build_keep.py`: prepares the text, counts tokens and writes the kept-token lists.
- `benchmarks/session2/exp_prune/cover.py`: offline coverage of a kept list on the head-study dumps.
- `benchmarks/session2/exp_prune/speed_ab_s2.py`: blocked, randomized llama-bench runner (pruned-head run).
- `benchmarks/session2/exp_prune/spec_prune.json`: declared cells and comparisons of the pruned-head speed run.
- `benchmarks/session2/exp_gap/gap_ab.py`: blocked runner for real-prompt speed against llama-bench.
- `benchmarks/session2/exp_gap/prompt.txt`: the real prompt of the real-prompt run.
- `benchmarks/session2/exp_sparse/upskip_bench.cpp`: replay benchmark of dense, row-sparse and group-of-8 up-row reads.
- `benchmarks/session2/exp_sparse/build.ps1`: builds the replay benchmark.
- `benchmarks/session2/exp_head/headlab.cpp`: dumps hidden states, top tokens and expert routes for the text and chat sets.
- `benchmarks/session2/exp_head/sparse_ana.cpp`: expert routing and neuron sparsity analysis of the dumps.
- `benchmarks/session2/exp_head/build.ps1`: builds the head-study tools.
- `benchmarks/session2/exp_head/run_dump.ps1`: runs the two dumps.
- `benchmarks/session2/exp_head/prompts_gen.txt`: the chat prompts of the gen set.
- `benchmarks/session2/exp_head/powerinfer_pred.py`: evaluates the authors' head predictor on the dumps.
- `benchmarks/session2/exp_head/union_static_pred.py`: evaluates the union of the static kept list and the predictor.
- `benchmarks/session2/exp_tier/apply_patch_tiered.py`: applies the tiered-head change (tiered v1, not published as a patch file; no guards) to a copy of the b13024 source.
- `benchmarks/session2/exp_tier/apply_patch_tiered2.py`: applies patch v2 (tiered v1 plus guards G1 to G5) to a copy of the b13024 source.
- `benchmarks/session2/exp_tier/build_tiered.ps1`: builds the tiered v1 programs (package copy configures with `-DLLAMA_USE_PREBUILT_UI=OFF`, marked; the build that ran did not have it).
- `benchmarks/session2/exp_tier/build_tiered2.ps1`: builds the v2 programs (already with `-DLLAMA_USE_PREBUILT_UI=OFF`).
- `benchmarks/session2/exp_tier/build_stock.ps1`: builds the unmodified b13024 source with the same configuration (reference for the stock-file test and checks A, B).
- `benchmarks/session2/exp_tier/run_stock.ps1`: stock-file test, first run (KL comparison and 512-token greedy texts).
- `benchmarks/session2/exp_tier/run_stock2.ps1`: stock-file test with the corrected criterion (base-file byte comparison, self-comparison).
- `benchmarks/session2/exp_tier/run_online.ps1`: the online check of the tiered head (head off as reference, head on compared; llama-perplexity, 8 threads).
- `benchmarks/session2/exp_tier/run_checks_v2.ps1`: checks A, B, C (patch v1, tiered v1 and v2).
- `benchmarks/session2/exp_tier/tier_ab.py`: blocked, randomized runner of the first tiered-head timing run (not used); as published it has one later change, the `TIER_TB_BIN` override added at 02:48:53 after that run (the default program path is the one that ran; `benchmarks/session2/DISCLOSURES.md` item 24).
- `benchmarks/session2/exp_tier/tier_ab2.py`: runner of the counted repeat run (patch v2, 14 cells); also rewrites its report. First line: a marked package note on `tier_ab.py`.
- `benchmarks/session2/exp_tier/window_tier.ps1`: timing window of the first run.
- `benchmarks/session2/exp_tier/window_tier2.ps1`: timing window of the repeat run (also deletes the project's timing lock file at the end).
- `benchmarks/session2/exp_tier/prompts/p1_essay.txt`: greedy-text prompt of check A (essay request).
- `benchmarks/session2/exp_tier/prompts/p2_code.txt`: greedy-text prompt of check A (code request).
- `benchmarks/session2/exp_tier/prompts/p3_caps.txt`: greedy-text prompt of check A (all-capitals notice).
- `benchmarks/session2/kernel_sparse/sparse_up.diff`: the sparse up change as a unified diff against b13024 (5 files under `src/`; LF line endings, while the five b13024 source files are CRLF: `git apply` applies it to the CRLF source and gives the built files byte for byte, checked by an independent review; the original README says CRLF, `benchmarks/session2/DISCLOSURES.md` item 28).
- `benchmarks/session2/kernel_sparse/apply_sparse.py`: makes the same change with anchored edits (each must match exactly once); this is how the tested source was made.
- `benchmarks/session2/kernel_sparse/make_diff.py`: wrote `sparse_up.diff` from the changed copy and checked that it applies to the pristine source.
- `benchmarks/session2/kernel_sparse/prepare_source.ps1`: copies the pristine b13024 source and applies `sparse_up.diff`.
- `benchmarks/session2/kernel_sparse/build_sparse.ps1`: builds the sparse programs (package copy: `vcvars64.bat` through `$env:ProgramFiles` and `-DLLAMA_USE_PREBUILT_UI=OFF`, both marked; the build that ran had neither).
- `benchmarks/session2/kernel_sparse/run_tests.py`: runs the exactness steps (S, G, P) one at a time and writes `results.json`; unchanged (its SHA256 is in the session log).
- `benchmarks/session2/kernel_sparse/prompt.txt`: the greedy-text prompt of the G steps and check V.
- `benchmarks/session2/kernel_sparse/check_v_rule.py`: appended the purpose and rule of check V to the README before it ran.
- `benchmarks/session2/kernel_sparse/check_v_run.py`: runs check V (8 tokens per mode at `-lv 5`, under the lock).
- `benchmarks/session2/kernel_sparse/check_v_result.py`: writes `check_v/V_lines.txt` and appends the result of check V to the README.
- `benchmarks/session2/exp_nr_quant/run_part1.py`: part one: N0, N1, builds and tensor checks of V1 to V3, their KL runs; takes and deletes the project's lock (`results/session2_b0.md`).
- `benchmarks/session2/exp_b0/b0_window.py`: the B0/S0 timing window: plan, smoke, run (takes and deletes the lock), report (B0 in `results/session2_b0.md`, S0 in `results/session2_speculation.md`).
- `benchmarks/session2/exp_b0/prompts.json`: the warm-up and the three S0 prompts (essay, code rewrite, JSON).
- `benchmarks/session2/exp_s1/s1_window.py`: runner of the speculation sweep: plan, smoke, screen (S1a), select, confirm (S1b), report (takes and deletes the lock for the windows).
- `benchmarks/session2/exp_s1/make_prompts.py`: writes `prompts.json` (copies the S0 warm-up, essay and code prompts from `exp_b0/prompts.json`, adds four).
- `benchmarks/session2/exp_s1/prompts.json`: the warm-up and the six prompts of the sweep.
- `benchmarks/session2/exp_s1/analyze_s1.py`: post-hoc description of both windows (text identity across programs, geometric means, load sensitivity, draft acceptance, absolute speeds, where texts differ).
- `benchmarks/session2/exp_s1/check_kept.py`: post-hoc check of which prompt and answer tokens are outside the pruned file's kept set (official `llama-tokenize`, metadata `pruned_head.ids`).

- `benchmarks/session2/exp_100/README.md`: setup and rules of the 100 tokens/s runs (probe, then confirm).
- `benchmarks/session2/exp_100/probe_batched.ps1`: probe with `llama-batched-bench` (SmallThinker and Qwen3-4B); takes and deletes the lock.
- `benchmarks/session2/exp_100/probe2_batched.ps1`: second probe (Ling, LFM2.5, 32 sequences); takes and deletes the lock.
- `benchmarks/session2/exp_100/server_confirm.py`: the confirm run in `llama-server` with 1 to 16 clients; takes and deletes the lock.
- `benchmarks/session2/exp_100/summarize.py`: prints the table of a `launches.jsonl` and the start of a few answers.

- `benchmarks/session2/exp_100q/README.md`: rules of the Qwen2.5-Coder edit runs (probe, then confirm) and publishing notes.
- `benchmarks/session2/exp_100q/spec_probe.py`: exploratory probe of speculation settings on shortened code and a chat question.
- `benchmarks/session2/exp_100q/confirm.py`: the confirm run (6 edit tasks, 2 models, with and without speculation); takes and deletes the lock.
- `benchmarks/session2/exp_100q/resume.py`: runs the confirm cells missing after the run was stopped; takes and deletes the lock.
- `benchmarks/session2/exp_100q/analyze.py`: summarizes the confirm results.
- `benchmarks/session2/exp_100q/demo.py`: the demonstration run behind `demo.png`.
- `benchmarks/session2/exp_100q/chain.ps1`: runs `resume.py`, then grades both coder models.
- `benchmarks/session2/exp_100q/run_eval_local.py`: copy of `benchmarks/quality/run_eval.py` with only its paths changed.
- `benchmarks/session2/exp_100q/inputs/exp_100/server_confirm.py`: edited file 1 (a copy of `exp_100/server_confirm.py`).
- `benchmarks/session2/exp_100q/inputs/exp_s3/checks.py`: edited file 2, the checker code of a planned, not yet run edit test.
- `benchmarks/session2/exp_100q/inputs/exp_s3/test_checks.py`: edited file 3, the tests of that checker.

## Raw data: Qwen2.5-Coder edit runs (exp_100q; not included: the server logs and run metadata)
- `benchmarks/session2/exp_100q/confirm/results.jsonl`: the 48 results: load, speed, token counts, timings, draft counts, correctness and the full answer text.
- `benchmarks/session2/exp_100q/spec/results.jsonl`: the 36 probe results.
- `benchmarks/session2/exp_100q/demo_runs.jsonl`: the demonstration run.
- `benchmarks/session2/exp_100q/demo.png`: picture of the demonstration run.
- `benchmarks/session2/exp_100q/quality/quality_coder1.5b_gsm8k.jsonl`: Qwen2.5-Coder-1.5B, 30 math questions.
- `benchmarks/session2/exp_100q/quality/quality_coder1.5b_humaneval.jsonl`: Qwen2.5-Coder-1.5B, 30 coding tasks.
- `benchmarks/session2/exp_100q/quality/quality_coder1.5b_ifeval.jsonl`: Qwen2.5-Coder-1.5B, 30 instruction prompts.
- `benchmarks/session2/exp_100q/quality/quality_coder3b_gsm8k.jsonl`: Qwen2.5-Coder-3B, 30 math questions.
- `benchmarks/session2/exp_100q/quality/quality_coder3b_humaneval.jsonl`: Qwen2.5-Coder-3B, 30 coding tasks.
- `benchmarks/session2/exp_100q/quality/quality_coder3b_ifeval.jsonl`: Qwen2.5-Coder-3B, 30 instruction prompts.

## Raw data: 100 tokens/s runs (exp_100; not included: the server logs)
- `benchmarks/session2/exp_100/confirm/launches.jsonl`: the 15 launches: load before, tokens, wall time, and every answer with its timings, text and reasoning text.
- `benchmarks/session2/exp_100/probe/load.txt`: times, machine load and exit codes of the first probe.
- `benchmarks/session2/exp_100/probe/st_t4.jsonl`: SmallThinker, 4 threads, 1 to 16 sequences.
- `benchmarks/session2/exp_100/probe/st_t6.jsonl`: SmallThinker, 6 threads.
- `benchmarks/session2/exp_100/probe/st_t8.jsonl`: SmallThinker, 8 threads.
- `benchmarks/session2/exp_100/probe/q3_t6.jsonl`: Qwen3-4B-Instruct, 6 threads.
- `benchmarks/session2/exp_100/probe/q3_t8.jsonl`: Qwen3-4B-Instruct, 8 threads.
- `benchmarks/session2/exp_100/probe2/load.txt`: times, machine load and exit codes of the second probe.
- `benchmarks/session2/exp_100/probe2/ling_t8.jsonl`: Ling-3.0-tiny, 8 threads.
- `benchmarks/session2/exp_100/probe2/lfm8_t8.jsonl`: LFM2.5-8B-A1B, 8 threads.
- `benchmarks/session2/exp_100/probe2/q3_t8.jsonl`: Qwen3-4B-Instruct, 32 sequences.
- `benchmarks/session2/exp_100/probe2/st32_t8.jsonl`: SmallThinker, 32 sequences.

## Raw data: first-principles arithmetic
- `results/raw/session2_calc/framing_output.txt`: output of `framing.py`.

## Raw data: experts per token (top-k)
- `results/raw/session2_topk/topk_launches.jsonl`: every speed launch (llama-bench JSON plus run fields).
- `results/raw/session2_topk/run_topk_stdout.txt`: console output of the speed run.
- `results/raw/session2_topk/kld_s2.jsonl`: parsed KL results, one line per model file.
- `results/raw/session2_topk/run_kld_stdout.txt`: console output of the KL runs.
- `results/raw/session2_topk/kld_st-orig-self.txt`: KL log, original file against its own reference (control).
- `results/raw/session2_topk/kld_st-k3.txt`: KL log, 3 experts per token.
- `results/raw/session2_topk/kld_st-k2.txt`: KL log, 2 experts per token.
- `results/raw/session2_topk/kld_st-q40head-k3.txt`: KL log, Q4_0 head with 3 experts.
- `results/raw/session2_topk/kld_st-q40head-k2.txt`: KL log, Q4_0 head with 2 experts.
- `results/raw/session2_topk/sanity_st-k3.out`: sample text with 3 experts.
- `results/raw/session2_topk/sanity_st-k3.err`: log of that sample run.
- `results/raw/session2_topk/sanity_st-k2.out`: sample text with 2 experts.
- `results/raw/session2_topk/sanity_st-k2.err`: log of that sample run.
- `results/raw/session2_topk/original_README.md`: the experiment's original README (one marked replacement, see `benchmarks/session2/DISCLOSURES.md` section 3).

## Raw data: pruned output head (withheld: `counts.json`, the token counts, until the licence questions in `benchmarks/session2/README.md` are decided)
- `results/raw/session2_prune/prune_launches.jsonl`: every speed launch.
- `results/raw/session2_prune/run_prune_stdout.txt`: console output of the speed run.
- `results/raw/session2_prune/kld/base_p2off.txt`: llama-perplexity log, pruned head off (reference logits).
- `results/raw/session2_prune/kld/cmp_p2on_vs_p2off.txt`: llama-perplexity log, pruned head on against head off (the online check).
- `results/raw/session2_prune/online_p2_65536.txt`: first check against the official build's reference (not used, see README).
- `results/raw/session2_prune/sanity_0.out`: sample text, pruned head switched off (full head).
- `results/raw/session2_prune/sanity_0.err`: log of that sample run.
- `results/raw/session2_prune/sanity_1.out`: sample text, pruned head on (list v1, 32,768 rows).
- `results/raw/session2_prune/sanity_1.err`: log of that sample run.
- `results/raw/session2_prune/count_stdout.txt`: console output of the token count.
- `results/raw/session2_prune/keep_8192.txt`: kept-token list v1, 8,192 ids.
- `results/raw/session2_prune/keep_16384.txt`: kept-token list v1, 16,384 ids.
- `results/raw/session2_prune/keep_24576.txt`: kept-token list v1, 24,576 ids.
- `results/raw/session2_prune/keep_32768.txt`: kept-token list v1, 32,768 ids (the timed v1 file).
- `results/raw/session2_prune/keep_49152.txt`: kept-token list v1, 49,152 ids.
- `results/raw/session2_prune/keep_65536.txt`: kept-token list v1, 65,536 ids.
- `results/raw/session2_prune/keep2_32768.txt`: kept-token list v2, 32,768 ids.
- `results/raw/session2_prune/keep2_49152.txt`: kept-token list v2, 49,152 ids.
- `results/raw/session2_prune/keep2_65536.txt`: kept-token list v2, 65,536 ids (the timed v2 file).
- `results/raw/session2_prune/keep2_ascii.txt`: every pure-ASCII token plus the forced tokens, 94,779 ids.
- `results/raw/session2_prune/original_README.md`: the experiment's original README (two marked removals and one marked replacement, see `benchmarks/session2/DISCLOSURES.md` section 3).

## Extra: kept list v3 recounted without AutoMapper (not the list inside the timed and tested tiered file; see `results/session2_sources.md`)
- `results/raw/session2_keep3_noautomapper/keep3noAM_32768.txt`: 32,768 token ids.
- `results/raw/session2_keep3_noautomapper/keep3noAM_49152.txt`: 49,152 token ids.
- `results/raw/session2_keep3_noautomapper/keep3noAM_65536.txt`: 65,536 token ids (281 differ from the withheld exact list).
- `results/raw/session2_keep3_noautomapper/keep3noAM_81920.txt`: 81,920 token ids.
- `results/raw/session2_keep3_noautomapper/keep3noAM_102400.txt`: the 102,400 request, 91,349 token ids.

## Raw data: real-prompt speed
- `results/raw/session2_gap/launches.jsonl`: every launch of both runs (7 of the stopped run, not used; 70 of the counted run).
- `results/raw/session2_gap/run_gap_stdout.txt`: console output of the stopped first run.
- `results/raw/session2_gap/run_gap2_stdout.txt`: console output of the counted rerun.
- `results/raw/session2_gap/original_README.md`: the experiment's original README (one marked replacement and one reworded heading, see `benchmarks/session2/DISCLOSURES.md` section 3; includes the note of 03:33:56 on `server_warm`, added after an independent review, 2026-12-07).

## Raw data: up-row skip replay
- `results/raw/session2_sparse/results_gen.txt`: replay on the chat set (3,000 tokens).
- `results/raw/session2_sparse/results_text.txt`: replay on the text set (3,000 tokens).
- `results/raw/session2_sparse/original_README.md`: the experiment's original README (one marked replacement, see `benchmarks/session2/DISCLOSURES.md` section 3; a note of 2026-12-07 04:20:57 on the exactness of the built op appended, as in the original).

## Raw data: exactness of the built up-skip op (kernel_sparse; not included: the three 1.86 GB logits files, deleted after hashing; the smoke runs; the exit-code files; the full check V logs of about 550 KB each)
- `results/raw/session2_kernel/original_README.md`: the experiment's original README, as found (exactness rule written before any test, test plan, build and its web-UI download disclosure, results, X1, check V and its rule; names files that are not in this package).
- `results/raw/session2_kernel/results.json`: parsed results of `run_tests.py` (binary SHA256 values, buffer sizes per step, E0/E1/E2 comparisons); some fields are null where its patterns did not match, see `benchmarks/session2/DISCLOSURES.md` item 26.
- `results/raw/session2_kernel/steps.jsonl`: one line per program run of `run_tests.py`: step, mode (`LLAMA_SPARSE_UP`), command, exit code, end time (includes the smoke runs S0 to S3, whose outputs are not included).
- `results/raw/session2_kernel/run_tests_stdout.txt`: console output of the test run (steps S0 to P7, then the analysis).
- `results/raw/session2_kernel/run_tests_g6_stdout.txt`: console output of the run of step G6 (then the analysis with G6).
- `results/raw/session2_kernel/kld_base_sha256.txt`: SHA256 of the three logits files of modes 0, 1 and 2 (computed 04:07:44; the files were deleted afterwards).
- `results/raw/session2_kernel/e_runs/P1.out`: llama-perplexity, mode 2 (dense op), writing its logits file: standard output.
- `results/raw/session2_kernel/e_runs/P1.log`: llama-perplexity, mode 2 (dense op), writing its logits file: log (standard error; the project folder shown as `<project>\`).
- `results/raw/session2_kernel/e_runs/P2.out`: control: mode 2 against its own logits file: standard output.
- `results/raw/session2_kernel/e_runs/P2.log`: control: mode 2 against its own logits file: log (standard error; the project folder shown as `<project>\`).
- `results/raw/session2_kernel/e_runs/P3.out`: E1: mode 1 (sparse op) against the mode 2 logits file: standard output.
- `results/raw/session2_kernel/e_runs/P3.log`: E1: mode 1 (sparse op) against the mode 2 logits file: log (standard error; the project folder shown as `<project>\`).
- `results/raw/session2_kernel/e_runs/P4.out`: llama-perplexity, mode 1, writing its logits file: standard output.
- `results/raw/session2_kernel/e_runs/P4.log`: llama-perplexity, mode 1, writing its logits file: log (standard error; the project folder shown as `<project>\`).
- `results/raw/session2_kernel/e_runs/P5.out`: llama-perplexity, mode 0 (stock), writing its logits file: standard output.
- `results/raw/session2_kernel/e_runs/P5.log`: llama-perplexity, mode 0 (stock), writing its logits file: log (standard error; the project folder shown as `<project>\`).
- `results/raw/session2_kernel/e_runs/P6.out`: E2: mode 1 against the mode 0 logits file: standard output.
- `results/raw/session2_kernel/e_runs/P6.log`: E2: mode 1 against the mode 0 logits file: log (standard error; the project folder shown as `<project>\`).
- `results/raw/session2_kernel/e_runs/P7.out`: E0: mode 3 (MUL_MAT_ID on plain up weights) against the mode 2 logits file: standard output.
- `results/raw/session2_kernel/e_runs/P7.log`: E0: mode 3 (MUL_MAT_ID on plain up weights) against the mode 2 logits file: log (standard error; the project folder shown as `<project>\`).
- `results/raw/session2_kernel/e_runs/G1.out`: 512-token greedy text, mode 2: standard output.
- `results/raw/session2_kernel/e_runs/G1.log`: 512-token greedy text, mode 2: log (standard error; the project folder shown as `<project>\`).
- `results/raw/session2_kernel/e_runs/G2.out`: 512-token greedy text, mode 1: standard output.
- `results/raw/session2_kernel/e_runs/G2.log`: 512-token greedy text, mode 1: log (standard error; the project folder shown as `<project>\`).
- `results/raw/session2_kernel/e_runs/G3.out`: 512-token greedy text, mode 0: standard output.
- `results/raw/session2_kernel/e_runs/G3.log`: 512-token greedy text, mode 0: log (standard error; the project folder shown as `<project>\`).
- `results/raw/session2_kernel/e_runs/G4.out`: 512-token greedy text, mode 3: standard output.
- `results/raw/session2_kernel/e_runs/G4.log`: 512-token greedy text, mode 3: log (standard error; the project folder shown as `<project>\`).
- `results/raw/session2_kernel/e_runs/G5.out`: 512-token greedy text, mode 1, 3 threads: standard output.
- `results/raw/session2_kernel/e_runs/G5.log`: 512-token greedy text, mode 1, 3 threads: log (standard error; the project folder shown as `<project>\`).
- `results/raw/session2_kernel/e_runs/G6.out`: 512-token greedy text, mode 2, 3 threads: standard output.
- `results/raw/session2_kernel/e_runs/G6.log`: 512-token greedy text, mode 2, 3 threads: log (standard error; the project folder shown as `<project>\`).
- `results/raw/session2_kernel/e_runs/X1.out`: X1: mode 0 with 3 threads against the mode 0 logits file (8 threads): standard output.
- `results/raw/session2_kernel/e_runs/X1.log`: X1: mode 0 with 3 threads against the mode 0 logits file (8 threads): log (standard error; the project folder shown as `<project>\`).
- `results/raw/session2_kernel/check_v/V_lines.txt`: check V: the log lines that show which up op ran, per mode, with line numbers (the full logs of about 550 KB each are not included).
- `results/raw/session2_kernel/check_v/meta.json`: check V: binary SHA256, `LLAMA_*`/`GGML_*` environment, commands, exit codes, the extracted lines.
- `results/raw/session2_kernel/check_v/V0.out`: check V: 8-token text, mode 0.
- `results/raw/session2_kernel/check_v/V1.out`: check V: 8-token text, mode 1.
- `results/raw/session2_kernel/check_v/V2.out`: check V: 8-token text, mode 2.
- `results/raw/session2_kernel/check_v/V3.out`: check V: 8-token text, mode 3.

## Raw data: the B0/S0 timing window (exp_b0; not included: the console output, not kept; the smoke runs; its 15 S0 server logs are listed under the speculation sweep)
- `results/raw/session2_b0/original_README.md`: the window's original README, as found (cells, order and rules of B0 and S0, written before the data; names `package_notes/NEXT_STEPS.md`, not published).
- `results/raw/session2_b0/launches.jsonl`: every launch of run b020261207T052820 (10 warm-ups, 40 B0, 15 S0): command, `LLAMA_*`/`GGML_*` environment, machine load before it, values; S0 lines hold every request with its text.
- `results/raw/session2_b0/report_b020261207T052820.md`: generated report of the window: B0 and S0 tables, comparisons, decisions, every launch.

## Raw data: part one of results/session2_b0.md, KL only (exp_nr_quant; not included: the 1.86 GB base logits file and the three variant models, deleted after hashing; the smoke runs)
- `results/raw/session2_b0/part_one/original_README.md`: the experiment's original README, as found (setup, steps and rules written before the data; names session2's plan `package_notes/NEXT_STEPS.md`, not published).
- `results/raw/session2_b0/part_one/steps.jsonl`: one line per step of `run_part1.py`: environment and program SHA256 at the start, each command with exit code and times, the SHA256 check of N0, the tensor checks of V1 to V3, the lock removal.
- `results/raw/session2_b0/part_one/results.json`: parsed KL results of N1 and V1 to V3, with the expert bytes of each variant.
- `results/raw/session2_b0/part_one/N0.out`: llama-perplexity writing the base logits file (original file, repack on): standard output.
- `results/raw/session2_b0/part_one/N0.log`: llama-perplexity writing the base logits file (original file, repack on): log (standard error; the project folder shown as `<project>\`).
- `results/raw/session2_b0/part_one/N1.out`: `--no-repack` against the N0 base: standard output.
- `results/raw/session2_b0/part_one/N1.log`: `--no-repack` against the N0 base: log (standard error).
- `results/raw/session2_b0/part_one/V1.out`: V1 (experts Q3_K) against the N0 base: standard output.
- `results/raw/session2_b0/part_one/V1.log`: V1 (experts Q3_K) against the N0 base: log (standard error).
- `results/raw/session2_b0/part_one/V2.out`: V2 (gate and up Q3_K) against the N0 base: standard output.
- `results/raw/session2_b0/part_one/V2.log`: V2 (gate and up Q3_K) against the N0 base: log (standard error).
- `results/raw/session2_b0/part_one/V3.out`: V3 (experts Q2_K) against the N0 base: standard output.
- `results/raw/session2_b0/part_one/V3.log`: V3 (experts Q2_K) against the N0 base: log (standard error).
- `results/raw/session2_b0/part_one/build_V1.out`: llama-quantize making V1 (gate, up, down Q3_K): standard output.
- `results/raw/session2_b0/part_one/build_V1.log`: llama-quantize making V1: log, every tensor with its type (standard error; the project folder shown as `<project>\`).
- `results/raw/session2_b0/part_one/build_V2.out`: llama-quantize making V2 (gate and up Q3_K): standard output.
- `results/raw/session2_b0/part_one/build_V2.log`: llama-quantize making V2: log, every tensor with its type (standard error; the project folder shown as `<project>\`).
- `results/raw/session2_b0/part_one/build_V3.out`: llama-quantize making V3 (gate, up, down Q2_K): standard output.
- `results/raw/session2_b0/part_one/build_V3.log`: llama-quantize making V3: log, every tensor with its type (standard error; the project folder shown as `<project>\`).
- `results/raw/session2_b0/part_one/large_files_sha256.txt`: SHA256 and size of the base logits file and the three variant models, computed before they were deleted.

## Raw data: speculation sweep (exp_s1, and the S0 server logs of exp_b0; not included: the S1a console output, not kept; the 17 smoke-test server logs)
- `results/raw/session2_speculation/server_logs/b020261207T052820_s004_s_none.log`: llama-server log of S0 launch 4 (cell s_none) in the B0/S0 window, run b020261207T052820 (the project folder shown as `<project>\`).
- `results/raw/session2_speculation/server_logs/b020261207T052820_s006_s_simple.log`: llama-server log of S0 launch 6 (cell s_simple) in the B0/S0 window, run b020261207T052820 (the project folder shown as `<project>\`).
- `results/raw/session2_speculation/server_logs/b020261207T052820_s007_s_mod.log`: llama-server log of S0 launch 7 (cell s_mod) in the B0/S0 window, run b020261207T052820 (the project folder shown as `<project>\`).
- `results/raw/session2_speculation/server_logs/b020261207T052820_s019_s_none.log`: llama-server log of S0 launch 19 (cell s_none) in the B0/S0 window, run b020261207T052820 (the project folder shown as `<project>\`).
- `results/raw/session2_speculation/server_logs/b020261207T052820_s020_s_simple.log`: llama-server log of S0 launch 20 (cell s_simple) in the B0/S0 window, run b020261207T052820 (the project folder shown as `<project>\`).
- `results/raw/session2_speculation/server_logs/b020261207T052820_s022_s_mod.log`: llama-server log of S0 launch 22 (cell s_mod) in the B0/S0 window, run b020261207T052820 (the project folder shown as `<project>\`).
- `results/raw/session2_speculation/server_logs/b020261207T052820_s034_s_simple.log`: llama-server log of S0 launch 34 (cell s_simple) in the B0/S0 window, run b020261207T052820 (the project folder shown as `<project>\`).
- `results/raw/session2_speculation/server_logs/b020261207T052820_s037_s_mod.log`: llama-server log of S0 launch 37 (cell s_mod) in the B0/S0 window, run b020261207T052820 (the project folder shown as `<project>\`).
- `results/raw/session2_speculation/server_logs/b020261207T052820_s038_s_none.log`: llama-server log of S0 launch 38 (cell s_none) in the B0/S0 window, run b020261207T052820 (the project folder shown as `<project>\`).
- `results/raw/session2_speculation/server_logs/b020261207T052820_s041_s_none.log`: llama-server log of S0 launch 41 (cell s_none) in the B0/S0 window, run b020261207T052820 (the project folder shown as `<project>\`).
- `results/raw/session2_speculation/server_logs/b020261207T052820_s043_s_simple.log`: llama-server log of S0 launch 43 (cell s_simple) in the B0/S0 window, run b020261207T052820 (the project folder shown as `<project>\`).
- `results/raw/session2_speculation/server_logs/b020261207T052820_s049_s_mod.log`: llama-server log of S0 launch 49 (cell s_mod) in the B0/S0 window, run b020261207T052820 (the project folder shown as `<project>\`).
- `results/raw/session2_speculation/server_logs/b020261207T052820_s057_s_none.log`: llama-server log of S0 launch 57 (cell s_none) in the B0/S0 window, run b020261207T052820 (the project folder shown as `<project>\`).
- `results/raw/session2_speculation/server_logs/b020261207T052820_s061_s_simple.log`: llama-server log of S0 launch 61 (cell s_simple) in the B0/S0 window, run b020261207T052820 (the project folder shown as `<project>\`).
- `results/raw/session2_speculation/server_logs/b020261207T052820_s064_s_mod.log`: llama-server log of S0 launch 64 (cell s_mod) in the B0/S0 window, run b020261207T052820 (the project folder shown as `<project>\`).
- `results/raw/session2_speculation/original_README.md`: the experiment's original README, as found (setup, prompts, settings, selection rule and decision rules, written before the data; names `exp_b0/RESULTS.md`, not published).
- `results/raw/session2_speculation/launches.jsonl`: every launch of both windows (S1a s1a20261207T054921, 18; S1b s1b20261207T060105, 36): command, `LLAMA_*`/`GGML_*` environment, load before it, warm-up, and every request with its timings, draft counts, text and text SHA256.
- `results/raw/session2_speculation/report_s1a20261207T054921.md`: generated report of S1a (screening, single requests; no decision rests on it).
- `results/raw/session2_speculation/selection.json`: output of the fixed selection rule on S1a, written before S1b: reference texts, picks, ratios, confirmation set, composition setting.
- `results/raw/session2_speculation/report_s1b20261207T060105.md`: generated report of S1b: tables, decisions by the rules, composition table, every launch.
- `results/raw/session2_speculation/confirm_stdout.txt`: console output of the S1b run (the S1a console output was not kept, item 31).
- `results/raw/session2_speculation/analysis_s1.md`: output of `analyze_s1.py` (written after both windows; descriptive, no decision rests on it).
- `results/raw/session2_speculation/check_kept.md`: output of `check_kept.py`: tokens of the prompts and answers outside the pruned file's kept set.
- `results/raw/session2_speculation/server_logs/s1a20261207T054921_000_mapk_k4_d16.log`: llama-server log of launch 0 (cell mapk_k4_d16) of run s1a20261207T054921 (the project folder shown as `<project>\`).
- `results/raw/session2_speculation/server_logs/s1a20261207T054921_001_mod_k16_d32_min4.log`: llama-server log of launch 1 (cell mod_k16_d32_min4) of run s1a20261207T054921 (the project folder shown as `<project>\`).
- `results/raw/session2_speculation/server_logs/s1a20261207T054921_002_none.log`: llama-server log of launch 2 (cell none) of run s1a20261207T054921 (the project folder shown as `<project>\`).
- `results/raw/session2_speculation/server_logs/s1a20261207T054921_003_mod_k24_d64_min48.log`: llama-server log of launch 3 (cell mod_k24_d64_min48) of run s1a20261207T054921 (the project folder shown as `<project>\`).
- `results/raw/session2_speculation/server_logs/s1a20261207T054921_004_mapk_k12_d48.log`: llama-server log of launch 4 (cell mapk_k12_d48) of run s1a20261207T054921 (the project folder shown as `<project>\`).
- `results/raw/session2_speculation/server_logs/s1a20261207T054921_005_sim_k12_d16.log`: llama-server log of launch 5 (cell sim_k12_d16) of run s1a20261207T054921 (the project folder shown as `<project>\`).
- `results/raw/session2_speculation/server_logs/s1a20261207T054921_006_sim_k4_d8.log`: llama-server log of launch 6 (cell sim_k4_d8) of run s1a20261207T054921 (the project folder shown as `<project>\`).
- `results/raw/session2_speculation/server_logs/s1a20261207T054921_007_sim_k4_d48.log`: llama-server log of launch 7 (cell sim_k4_d48) of run s1a20261207T054921 (the project folder shown as `<project>\`).
- `results/raw/session2_speculation/server_logs/s1a20261207T054921_008_sim_k8_d16.log`: llama-server log of launch 8 (cell sim_k8_d16) of run s1a20261207T054921 (the project folder shown as `<project>\`).
- `results/raw/session2_speculation/server_logs/s1a20261207T054921_009_sim_k8_d32.log`: llama-server log of launch 9 (cell sim_k8_d32) of run s1a20261207T054921 (the project folder shown as `<project>\`).
- `results/raw/session2_speculation/server_logs/s1a20261207T054921_010_none.log`: llama-server log of launch 10 (cell none) of run s1a20261207T054921 (the project folder shown as `<project>\`).
- `results/raw/session2_speculation/server_logs/s1a20261207T054921_011_sim_k4_d32.log`: llama-server log of launch 11 (cell sim_k4_d32) of run s1a20261207T054921 (the project folder shown as `<project>\`).
- `results/raw/session2_speculation/server_logs/s1a20261207T054921_012_sim_k4_d16.log`: llama-server log of launch 12 (cell sim_k4_d16) of run s1a20261207T054921 (the project folder shown as `<project>\`).
- `results/raw/session2_speculation/server_logs/s1a20261207T054921_013_sim_k12_d32.log`: llama-server log of launch 13 (cell sim_k12_d32) of run s1a20261207T054921 (the project folder shown as `<project>\`).
- `results/raw/session2_speculation/server_logs/s1a20261207T054921_014_sim_k8_d8.log`: llama-server log of launch 14 (cell sim_k8_d8) of run s1a20261207T054921 (the project folder shown as `<project>\`).
- `results/raw/session2_speculation/server_logs/s1a20261207T054921_015_none.log`: llama-server log of launch 15 (cell none) of run s1a20261207T054921 (the project folder shown as `<project>\`).
- `results/raw/session2_speculation/server_logs/s1a20261207T054921_016_sim_k12_d48.log`: llama-server log of launch 16 (cell sim_k12_d48) of run s1a20261207T054921 (the project folder shown as `<project>\`).
- `results/raw/session2_speculation/server_logs/s1a20261207T054921_017_sim_k8_d48.log`: llama-server log of launch 17 (cell sim_k8_d48) of run s1a20261207T054921 (the project folder shown as `<project>\`).
- `results/raw/session2_speculation/server_logs/s1b20261207T060105_000_sim_k12_d16.log`: llama-server log of launch 0 (cell sim_k12_d16) of run s1b20261207T060105 (the project folder shown as `<project>\`).
- `results/raw/session2_speculation/server_logs/s1b20261207T060105_001_sim_k12_d48.log`: llama-server log of launch 1 (cell sim_k12_d48) of run s1b20261207T060105 (the project folder shown as `<project>\`).
- `results/raw/session2_speculation/server_logs/s1b20261207T060105_002_none.log`: llama-server log of launch 2 (cell none) of run s1b20261207T060105 (the project folder shown as `<project>\`).
- `results/raw/session2_speculation/server_logs/s1b20261207T060105_003_mod_k16_d32_min4.log`: llama-server log of launch 3 (cell mod_k16_d32_min4) of run s1b20261207T060105 (the project folder shown as `<project>\`).
- `results/raw/session2_speculation/server_logs/s1b20261207T060105_004_sim_k8_d48.log`: llama-server log of launch 4 (cell sim_k8_d48) of run s1b20261207T060105 (the project folder shown as `<project>\`).
- `results/raw/session2_speculation/server_logs/s1b20261207T060105_005_mod_k24_d64_min48.log`: llama-server log of launch 5 (cell mod_k24_d64_min48) of run s1b20261207T060105 (the project folder shown as `<project>\`).
- `results/raw/session2_speculation/server_logs/s1b20261207T060105_006_p_off_none.log`: llama-server log of launch 6 (cell p_off_none) of run s1b20261207T060105 (the project folder shown as `<project>\`).
- `results/raw/session2_speculation/server_logs/s1b20261207T060105_007_p_off_best.log`: llama-server log of launch 7 (cell p_off_best) of run s1b20261207T060105 (the project folder shown as `<project>\`).
- `results/raw/session2_speculation/server_logs/s1b20261207T060105_008_p_on_none.log`: llama-server log of launch 8 (cell p_on_none) of run s1b20261207T060105 (the project folder shown as `<project>\`).
- `results/raw/session2_speculation/server_logs/s1b20261207T060105_009_p_on_best.log`: llama-server log of launch 9 (cell p_on_best) of run s1b20261207T060105 (the project folder shown as `<project>\`).
- `results/raw/session2_speculation/server_logs/s1b20261207T060105_010_sim_k8_d48.log`: llama-server log of launch 10 (cell sim_k8_d48) of run s1b20261207T060105 (the project folder shown as `<project>\`).
- `results/raw/session2_speculation/server_logs/s1b20261207T060105_011_p_on_none.log`: llama-server log of launch 11 (cell p_on_none) of run s1b20261207T060105 (the project folder shown as `<project>\`).
- `results/raw/session2_speculation/server_logs/s1b20261207T060105_012_mod_k16_d32_min4.log`: llama-server log of launch 12 (cell mod_k16_d32_min4) of run s1b20261207T060105 (the project folder shown as `<project>\`).
- `results/raw/session2_speculation/server_logs/s1b20261207T060105_013_p_off_best.log`: llama-server log of launch 13 (cell p_off_best) of run s1b20261207T060105 (the project folder shown as `<project>\`).
- `results/raw/session2_speculation/server_logs/s1b20261207T060105_014_none.log`: llama-server log of launch 14 (cell none) of run s1b20261207T060105 (the project folder shown as `<project>\`).
- `results/raw/session2_speculation/server_logs/s1b20261207T060105_015_p_off_none.log`: llama-server log of launch 15 (cell p_off_none) of run s1b20261207T060105 (the project folder shown as `<project>\`).
- `results/raw/session2_speculation/server_logs/s1b20261207T060105_016_mod_k24_d64_min48.log`: llama-server log of launch 16 (cell mod_k24_d64_min48) of run s1b20261207T060105 (the project folder shown as `<project>\`).
- `results/raw/session2_speculation/server_logs/s1b20261207T060105_017_sim_k12_d16.log`: llama-server log of launch 17 (cell sim_k12_d16) of run s1b20261207T060105 (the project folder shown as `<project>\`).
- `results/raw/session2_speculation/server_logs/s1b20261207T060105_018_sim_k12_d48.log`: llama-server log of launch 18 (cell sim_k12_d48) of run s1b20261207T060105 (the project folder shown as `<project>\`).
- `results/raw/session2_speculation/server_logs/s1b20261207T060105_019_p_on_best.log`: llama-server log of launch 19 (cell p_on_best) of run s1b20261207T060105 (the project folder shown as `<project>\`).
- `results/raw/session2_speculation/server_logs/s1b20261207T060105_020_mod_k16_d32_min4.log`: llama-server log of launch 20 (cell mod_k16_d32_min4) of run s1b20261207T060105 (the project folder shown as `<project>\`).
- `results/raw/session2_speculation/server_logs/s1b20261207T060105_021_p_off_none.log`: llama-server log of launch 21 (cell p_off_none) of run s1b20261207T060105 (the project folder shown as `<project>\`).
- `results/raw/session2_speculation/server_logs/s1b20261207T060105_022_sim_k12_d48.log`: llama-server log of launch 22 (cell sim_k12_d48) of run s1b20261207T060105 (the project folder shown as `<project>\`).
- `results/raw/session2_speculation/server_logs/s1b20261207T060105_023_p_on_best.log`: llama-server log of launch 23 (cell p_on_best) of run s1b20261207T060105 (the project folder shown as `<project>\`).
- `results/raw/session2_speculation/server_logs/s1b20261207T060105_024_mod_k24_d64_min48.log`: llama-server log of launch 24 (cell mod_k24_d64_min48) of run s1b20261207T060105 (the project folder shown as `<project>\`).
- `results/raw/session2_speculation/server_logs/s1b20261207T060105_025_p_off_best.log`: llama-server log of launch 25 (cell p_off_best) of run s1b20261207T060105 (the project folder shown as `<project>\`).
- `results/raw/session2_speculation/server_logs/s1b20261207T060105_026_sim_k12_d16.log`: llama-server log of launch 26 (cell sim_k12_d16) of run s1b20261207T060105 (the project folder shown as `<project>\`).
- `results/raw/session2_speculation/server_logs/s1b20261207T060105_027_sim_k8_d48.log`: llama-server log of launch 27 (cell sim_k8_d48) of run s1b20261207T060105 (the project folder shown as `<project>\`).
- `results/raw/session2_speculation/server_logs/s1b20261207T060105_028_p_on_none.log`: llama-server log of launch 28 (cell p_on_none) of run s1b20261207T060105 (the project folder shown as `<project>\`).
- `results/raw/session2_speculation/server_logs/s1b20261207T060105_029_none.log`: llama-server log of launch 29 (cell none) of run s1b20261207T060105 (the project folder shown as `<project>\`).
- `results/raw/session2_speculation/server_logs/s1b20261207T060105_030_sim_k8_d48.log`: llama-server log of launch 30 (cell sim_k8_d48) of run s1b20261207T060105 (the project folder shown as `<project>\`).
- `results/raw/session2_speculation/server_logs/s1b20261207T060105_031_none.log`: llama-server log of launch 31 (cell none) of run s1b20261207T060105 (the project folder shown as `<project>\`).
- `results/raw/session2_speculation/server_logs/s1b20261207T060105_032_sim_k12_d16.log`: llama-server log of launch 32 (cell sim_k12_d16) of run s1b20261207T060105 (the project folder shown as `<project>\`).
- `results/raw/session2_speculation/server_logs/s1b20261207T060105_033_mod_k16_d32_min4.log`: llama-server log of launch 33 (cell mod_k16_d32_min4) of run s1b20261207T060105 (the project folder shown as `<project>\`).
- `results/raw/session2_speculation/server_logs/s1b20261207T060105_034_mod_k24_d64_min48.log`: llama-server log of launch 34 (cell mod_k24_d64_min48) of run s1b20261207T060105 (the project folder shown as `<project>\`).
- `results/raw/session2_speculation/server_logs/s1b20261207T060105_035_sim_k12_d48.log`: llama-server log of launch 35 (cell sim_k12_d48) of run s1b20261207T060105 (the project folder shown as `<project>\`).

## Raw data: head and expert studies
- `results/raw/session2_head/run_dump_stdout.txt`: console output of the two dumps.
- `results/raw/session2_head/data_text/stdout.txt`: result line of the text dump.
- `results/raw/session2_head/data_text/stderr.txt`: log of the text dump.
- `results/raw/session2_head/data_gen/stdout.txt`: result line of the chat dump.
- `results/raw/session2_head/data_gen/stderr.txt`: log of the chat dump (positions after each answer).
- `results/raw/session2_head/results_static_65536.txt`: certified fallback result (0 percent certified at every rank).
- `results/raw/session2_head/results_static_65536.err`: debug lines of the bound's parts.
- `results/raw/session2_head/results_powerinfer_pred.txt`: the authors' head predictor on both sets.
- `results/raw/session2_head/results_union_static_pred.txt`: static list plus predictor on both sets.
- `results/raw/session2_head/results_sparse.txt`: expert routing weights, neuron sparsity and group-skip shares.
- `results/raw/session2_head/original_README.md`: the experiment's original README (two marked removals, see `benchmarks/session2/DISCLOSURES.md` section 3).

## Raw data: tiered output head (not included: the 1.9 GB logits files `kld/*.bin`, the `.err` logs, the Q2_K tail bytes, the builds and the model files)
- `results/raw/session2_tier/launches.jsonl`: every launch of the first timing run tier20261207T022624 (not used: validity rule failed).
- `results/raw/session2_tier/launches2.jsonl`: every launch of the counted repeat run tier20261207T031310 (program, model and `LLAMA_*`/`GGML_*` environment per launch).
- `results/raw/session2_tier/run_stdout.txt`: console output of the first timing run.
- `results/raw/session2_tier/run2_stdout.txt`: console output of the repeat timing run.
- `results/raw/session2_tier/report_tier20261207T022624.md`: report of the first timing run (marked top note: does not count, not used).
- `results/raw/session2_tier/checks_v2_stdout.txt`: console output of checks A, B, C (logits-file SHA256 values and verdicts).
- `results/raw/session2_tier/build_tiered2_stdout.txt`: console output of the v2 build (patched files, "UI: embedded 0 assets", the built programs).
- `results/raw/session2_tier/kld_bin_sha256.txt`: SHA256 of every saved logits file (the files themselves are not published).
- `results/raw/session2_tier/offline_pplpos.txt`: offline prediction for the 6,120 scored positions (recorded before the online check).
- `results/raw/session2_tier/kld/base_off.txt`: llama-perplexity log, tiered file with the head off (tiered v1; reference of the online check).
- `results/raw/session2_tier/kld/cmp_tier_vs_off.txt`: llama-perplexity log, tiered head on against off (tiered v1; the online check).
- `results/raw/session2_tier/kld/base_stock.txt`: llama-perplexity log, unmodified MSVC build on the original file (reference of the stock-file test and checks A, B).
- `results/raw/session2_tier/kld/cmp_tierbin_vs_stock.txt`: tiered v1 program on the original file against the unmodified build's reference (stock-file test, first run).
- `results/raw/session2_tier/kld/base_tierbin.txt`: tiered v1 program on the original file, writing its own reference (stock-file test, corrected criterion).
- `results/raw/session2_tier/kld/cmp_stock_vs_stock.txt`: unmodified build against its own reference (self-comparison of the stock-file test).
- `results/raw/session2_tier/kld/greedy_stock.txt`: 512-token greedy text, unmodified build, original file (byte-exact copy).
- `results/raw/session2_tier/kld/greedy_tierbin.txt`: 512-token greedy text, tiered v1 program, original file (byte-exact copy).
- `results/raw/session2_tier/kld/base_prunedv1_orig.txt`: check A1 log, pruned-head program v1 on the original file.
- `results/raw/session2_tier/kld/base_prunedv1_p65off.txt`: check A2 log, v1 on the pruned file with the head off.
- `results/raw/session2_tier/kld/base_prunedv1_p65on.txt`: check B1 log, patch v1 on the pruned file with the head on.
- `results/raw/session2_tier/kld/base_v2_p65on.txt`: check B1 log, v2 on the pruned file with the head on.
- `results/raw/session2_tier/kld/base_tierv1_on.txt`: check B2 log, tiered v1 on the tiered file with the head on.
- `results/raw/session2_tier/kld/base_v2_tieron.txt`: check B2 log, v2 on the tiered file with the head on.
- `results/raw/session2_tier/kld/base_v2_orig.txt`: check B3 log, v2 on the original file.
- `results/raw/session2_tier/kld/base_v2_tieroff_ub128.txt`: check C log, v2 on the tiered file with the head off, `-ub 128`.
- `results/raw/session2_tier/kld/cmp_v2_tieron_vs_off_ub128.txt`: check C log, v2 tiered head on against off, `-ub 128`.
- `results/raw/session2_tier/greedy/p1_essay_stock.txt`: check A greedy text (128 tokens), unmodified build, original file, essay prompt.
- `results/raw/session2_tier/greedy/p1_essay_p1orig.txt`: check A greedy text, pruned-head program v1, original file, essay prompt.
- `results/raw/session2_tier/greedy/p1_essay_p1off.txt`: check A greedy text, v1, pruned file with the head off, essay prompt.
- `results/raw/session2_tier/greedy/p1_essay_p1on.txt`: greedy text for information, v1, pruned file with the head on, essay prompt.
- `results/raw/session2_tier/greedy/p2_code_stock.txt`: check A greedy text, unmodified build, original file, code prompt.
- `results/raw/session2_tier/greedy/p2_code_p1orig.txt`: check A greedy text, v1, original file, code prompt.
- `results/raw/session2_tier/greedy/p2_code_p1off.txt`: check A greedy text, v1, pruned file with the head off, code prompt.
- `results/raw/session2_tier/greedy/p2_code_p1on.txt`: greedy text for information, v1, pruned file with the head on, code prompt.
- `results/raw/session2_tier/greedy/p3_caps_stock.txt`: check A greedy text, unmodified build, original file, all-capitals prompt.
- `results/raw/session2_tier/greedy/p3_caps_p1orig.txt`: check A greedy text, v1, original file, all-capitals prompt.
- `results/raw/session2_tier/greedy/p3_caps_p1off.txt`: check A greedy text, v1, pruned file with the head off, all-capitals prompt.
- `results/raw/session2_tier/greedy/p3_caps_p1on.txt`: greedy text for information, v1, pruned file with the head on, all-capitals prompt.
- `results/raw/session2_tier/original_README.md`: the experiment's original README (two marked package changes: a note on `tier_ab.py` at the end of the runner line of the repeat-run rule, and one reworded heading; names files that are not in this package, see `benchmarks/session2/DISCLOSURES.md` items 20 and 21).
