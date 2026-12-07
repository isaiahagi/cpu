# results

Every number in the papers comes from a file in this folder. Summaries are written for people; the raw data they were made from is in [raw](raw). Files are listed in the order of the project phases.

## environment and method

| File | What it shows |
|---|---|
| [environment.md](environment.md) | The test computer (processor, memory, power plan) and what else was running when the project started. |
| [build_info.md](build_info.md) | The exact llama.cpp source, compiler and flags of our self-built test programs. |
| [parity_gate.md](parity_gate.md) | Check that our self-built program runs within 5 percent of the official llama.cpp build, so the two can be compared. |

## phase 1: memory speed and eight models (papers 1 and 2)

| File | What it shows |
|---|---|
| [membw_summary.md](membw_summary.md) | How fast the processor can read memory with 1 to 16 threads (best: about 41.7 GB/s). |
| [speed_stats.md](speed_stats.md), [speed_stats.csv](speed_stats.csv), [summary.csv](summary.csv) | Tokens per second for the eight models at many thread counts and context lengths. |
| [quality_summary_n30.md](quality_summary_n30.md) | Scores of the eight models on the first 30 questions of GSM8K, HumanEval and IFEval. |

## phase 2: long context (papers 3 and 4)

| File | What it shows |
|---|---|
| [opprof_summary.md](opprof_summary.md) | Time per operation inside one generated token (empty context, 2048 and 8192 tokens). The attention step is where the added time goes. |
| [context_probe.md](context_probe.md) | Speed against context length for three models. |
| [fa_confirmation.md](fa_confirmation.md), [phase2_ctx_test.md](phase2_ctx_test.md) | Flash attention on against off, blocked and randomized. |
| [phase2_thread_test.md](phase2_thread_test.md) | Whether more threads remove the extra time at long context. |
| [phase2_generalize.md](phase2_generalize.md) | Flash attention off on two other models. |
| [phase2_accuracy_fa0.md](phase2_accuracy_fa0.md) | Question-level answers with flash attention on and off. |

## phase 3: new kernel (paper 5), quality checks and the model survey

| File | What it shows |
|---|---|
| [phase3_kernel_speed.md](phase3_kernel_speed.md), [phase3_kernel_st.md](phase3_kernel_st.md) | Speed of the new attention kernel on SmallThinker: old code, new kernel, flash attention off and the official build, at empty, 2048 and 8192 tokens (the second file lists every launch). |
| [phase3_kernel_llama_speed.md](phase3_kernel_llama_speed.md), [phase3_kernel_llama.md](phase3_kernel_llama.md) | The same test on a second model, Llama 3.2 3B. |
| [phase3_kernel_threads.md](phase3_kernel_threads.md) | The old code and the new kernel at 4, 5 and 6 threads with 2048 tokens of chat: the gain was 33 to 36 percent at each thread count. |
| [phase3_kl_controls.md](phase3_kl_controls.md) | One rule applied to every answer-shift result (new kernel, flash attention off, output heads) on one common text, with thread-count controls. |
| [phase3_kernel_correctness.md](phase3_kernel_correctness.md) | The tests we ran on the new long-context attention kernel: llama.cpp's own flash-attention tests, a float64 comparison, and whole-model answer comparisons. Logs in [phase3_kernel_tests](phase3_kernel_tests). |
| [phase3_fa_off_kld.md](phase3_fa_off_kld.md) | How far flash attention off moves the model's answers (at the edge of the noise level). |
| [phase3_head_kld.md](phase3_head_kld.md) | What happens to the answers if the output head is stored with fewer bits. |
| [phase3_head_fast2.md](phase3_head_fast2.md), [phase3_head_fast.md](phase3_head_fast.md) | Speed of the output head in 5.5 and 4.5 bits: the repeat run (used) and the first run (disturbed by other work, not used). |
| [phase3_knobs_fast.md](phase3_knobs_fast.md) | Thread, priority and polling settings for `llama-bench`: no clear change in a short run. |
| [phase3_quality_heads.md](phase3_quality_heads.md) | Answers on 30 questions per test with the output head in 5.5 and 4.5 bits, question by question. |
| [phase3_quality_pruned_head.md](phase3_quality_pruned_head.md) | Answers on 30 questions per test with the pruned and the tiered output head, with a control that switches the head off. |
| [phase3_quality_small.md](phase3_quality_small.md) | Answers of the four smaller new models on 30 questions per test. |
| [phase3_sparsity_routing.md](phase3_sparsity_routing.md) | How many expert neurons are switched off in SmallThinker and how much neighbouring tokens reuse the same experts. |
| [phase3_pc_noise.md](phase3_pc_noise.md) | Other programs on the PC cut the measured memory read speed by 40 to 48 percent. |
| [phase3_st_threads.md](phase3_st_threads.md) | SmallThinker at 3, 4, 5 and 6 threads, with an empty chat and with 2048 tokens of chat (official llama.cpp, quiet PC): 4 threads gave the highest speed at an empty chat (64.5 tokens/s), 5 threads at 2048 tokens (+6 percent over 4); the file says which differences are clear. |
| [phase3_survey_table.md](phase3_survey_table.md), [phase3_survey.md](phase3_survey.md), [phase3_survey_thread_sweep.md](phase3_survey_thread_sweep.md) | Speed of seven models (six new ones and SmallThinker as the reference) with the same method: summary table, every launch, and the quick thread test that picked each thread count. |
| [phase3_survey_big_table.md](phase3_survey_big_table.md), [phase3_survey_big.md](phase3_survey_big.md), [phase3_survey_big_thread_sweep.md](phase3_survey_big_thread_sweep.md) | The same for the three big models: Qwen4-35B-A3B, Inkling 2 Mini and Ternary-Bonsai-27B (empty chat only, 64 tokens, 2 repeats per launch). |
| [phase3_survey_old_table.md](phase3_survey_old_table.md), [phase3_survey_old.md](phase3_survey_old.md), [phase3_survey_old_thread_sweep.md](phase3_survey_old_thread_sweep.md) | The eight models of paper 2 measured again on the quiet PC (empty chat, the thread counts of paper 2). |
| [phase3_quality_probe.md](phase3_quality_probe.md) | A 10-question math quiz for Qwen4-35B-A3B (10 right) and Inkling 2 Mini (9 right), next to the same questions answered by the paper 2 models. |
| [proof](proof) | Real CPU-only runs: the full log of each run, an image drawn from the log, and real screenshots of a live Qwen4-35B-A3B answer with a stats window ([how to read them](../docs/RUN_ON_CPU.md)). |

## phase 3: second research session (ways to read fewer bytes per token)

A second research session worked on speed levers for SmallThinker: fewer experts per token, a pruned and a tiered output head, real-prompt speed against `llama-bench`, and a replay of skipping switched-off neurons. Its pages are plain-language experiment reports with every number labelled MEASURED, CALCULATED or CLAIMED. All levers, with their costs, are summarised in [../docs/SPEED_LEVERS.md](../docs/SPEED_LEVERS.md); every file of the package is listed in [../benchmarks/session2/INDEX.md](../benchmarks/session2/INDEX.md), the scripts and build notes are in [../benchmarks/session2](../benchmarks/session2) and the patches in [../patches](../patches).

| File | What it shows |
|---|---|
| [session2_topk.md](session2_topk.md), [session2_topk_launches.md](session2_topk_launches.md) | Three or two experts per token instead of four: faster (+13 and +26 percent) and fails the answer-shift rule. |
| [session2_prune.md](session2_prune.md), [session2_prune_launches.md](session2_prune_launches.md) | The pruned output head (65,536 of 151,936 rows kept): +19 to +22 percent, how the kept lists were built, and the top-token coverage. |
| [session2_tier.md](session2_tier.md), [session2_tier_launches.md](session2_tier_launches.md) | The tiered output head (65,536 exact rows and a 2-bit tail), the checks that the patch changes no number when the head is off, and the counted timing run: +8.2 percent in `llama-bench`, +5.1 percent in real text. |
| [session2_gap.md](session2_gap.md), [session2_gap_launches.md](session2_gap_launches.md) | Speed on a real prompt against `llama-bench`, for the original and the pruned file. |
| [session2_speculation.md](session2_speculation.md) | N-gram speculation in `llama-server` on six prompt types: 2 to 2.5 times faster decoding on a code and a Luau prompt whose answers reproduced the input (the model did not make the requested change), 1.3 to 1.5 times on a JSON edit, nothing on a free essay, a slowdown on a rename-only refactor with some settings, and why it does not combine with the pruned head (the pruned head miscopies identifiers). |
| [session2_b0.md](session2_b0.md) | The neuron-skip prototype timed (not faster), what turning weight repacking off costs (7.6 percent and a KL of 0.006), and experts re-quantised to Q3_K or Q2_K from the local file (fail the quality bar). |
| [session2_sparse.md](session2_sparse.md) | A replay of skipping the switched-off neurons in the expert up matrices: the row-wise skip passes its rule (calculated +5 to +6 percent from the replay; retracted as a model speed, because the built op timed later was not faster, see `session2_b0.md`), the group-of-8 skip fails. A prototype op is exact against a dense op in the same layout, mean KL 0.0052 against the stock program. |
| [session2_head.md](session2_head.md) | Offline output-head and expert studies, including the exact fallback that certified nothing. |
| [session2_calc.md](session2_calc.md) | First-principles arithmetic of bytes per token against tokens per second. |
| [session2_sources.md](session2_sources.md) | Third-party text sources, their licences, attribution lines, what is withheld and why, and the unapproved build-time download. |

## raw

[raw](raw) holds one line per program launch (`*_launches.jsonl`), per-model quality answers (`quality_*`, with `quality_draft_counts.json`), memory tests (`membw_*`), the Phase 3 measurements (`phase3_*`) and the second research session's data (`session2_*` folders). Each speed line records the model, context length, thread count, every repeat, the start and end time and, in Phase 3, the whole-machine processor load just before the launch. Launches made after the Phase 3 kernel runs also record the program, the flags and the `GGML_FA_*` switches in effect; the earlier kernel runs do not (the cell names, such as `stock` and `fa0`, are in the spec file and the results table). The Phase 3 speed-test launch files are added here as each test finishes. Times in the memory files are UTC; elsewhere they are local time.
