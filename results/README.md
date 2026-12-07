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
| [phase3_sparsity_routing.md](phase3_sparsity_routing.md) | How many expert neurons are switched off in SmallThinker and how much neighbouring tokens reuse the same experts. |
| [phase3_pc_noise.md](phase3_pc_noise.md) | Other programs on the PC cut the measured memory read speed by 40 to 48 percent. |
| [phase3_st_threads.md](phase3_st_threads.md) | SmallThinker at 3, 4, 5 and 6 threads, with an empty chat and with 2048 tokens of chat (official llama.cpp, quiet PC): 4 threads gave the highest speed at an empty chat (64.5 tokens/s), 5 threads at 2048 tokens (+6 percent over 4); the file says which differences are clear. |
| [phase3_survey_table.md](phase3_survey_table.md), [phase3_survey.md](phase3_survey.md), [phase3_survey_thread_sweep.md](phase3_survey_thread_sweep.md) | Speed of seven models (six new ones and SmallThinker as the reference) with the same method: summary table, every launch, and the quick thread test that picked each thread count. |
| [phase3_survey_big_table.md](phase3_survey_big_table.md), [phase3_survey_big.md](phase3_survey_big.md), [phase3_survey_big_thread_sweep.md](phase3_survey_big_thread_sweep.md) | The same for the three big models: Qwen4-35B-A3B, Inkling 2 Mini and Ternary-Bonsai-27B (empty chat only, 64 tokens, 2 repeats per launch). |
| [phase3_survey_old_table.md](phase3_survey_old_table.md), [phase3_survey_old.md](phase3_survey_old.md), [phase3_survey_old_thread_sweep.md](phase3_survey_old_thread_sweep.md) | The eight models of paper 2 measured again on the quiet PC (empty chat, the thread counts of paper 2). |
| [phase3_quality_probe.md](phase3_quality_probe.md) | A 10-question math quiz for Qwen4-35B-A3B (10 right) and Inkling 2 Mini (9 right), next to the same questions answered by the paper 2 models. |
| [proof](proof) | Real CPU-only runs: the full log of each run, an image drawn from the log, and real screenshots of a live Qwen4-35B-A3B answer with a stats window ([how to read them](../docs/RUN_ON_CPU.md)). |

## raw

[raw](raw) holds one line per program launch (`*_launches.jsonl`), per-model quality answers (`quality_*`), memory tests (`membw_*`) and the Phase 3 measurements (`phase3_*`). Each speed line records the model, context length, thread count, every repeat, the start and end time and, in Phase 3, the whole-machine processor load just before the launch. Launches made after the Phase 3 kernel runs also record the program, the flags and the `GGML_FA_*` switches in effect; the earlier kernel runs do not (the cell names, such as `stock` and `fa0`, are in the spec file and the results table). The Phase 3 speed-test launch files are added here as each test finishes. Times in the memory files are UTC; elsewhere they are local time.
