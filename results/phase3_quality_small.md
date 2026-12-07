### Phase 3: how well the four smaller new models answer (measured, 30 questions per test)

The same test as paper 2, run on 2026-12-06 and 2026-12-07 for the four smaller models added in Phase 3: the first 30 questions of GSM8K (grade-school math), HumanEval (code) and IFEval (instruction following) in the fixed seeded order, greedy answers (temperature 0), thinking mode off, `benchmarks/quality/run_eval.py` with the settings of paper 2. Each cell is the number of questions answered correctly out of 30. The paper 2 models are shown for comparison; the same counting of `"ok": true` in the raw files reproduces their published percentages.

| Model | GSM8K (math) | HumanEval (code) | IFEval (instructions) | Speed with an empty chat (tokens/s, each model with its own thread count: 4 or 6) |
|---|---|---|---|---|
| Ling-3.0-tiny | 28 (93%) | 27 (90%) | 23 (77%) | 36.3 |
| Gemma-4-E2B | 27 (90%) | 29 (97%) | 23 (77%) | 22.9 |
| LFM2.5-8B-A1B | 26 (87%) | 26 (87%) | 19 (63%) | 35.9 |
| LFM3-1.7B | 25 (83%) | 25 (83%) | 20 (67%) | 32.2 |
| SmallThinker-4B-A0.6B (paper 2) | 23 (77%) | 30 (100%) | 25 (83%) | 61.3 (6 threads, survey), 62.8 to 64.5 (4 threads) |
| Qwen3-4B-Instruct (paper 2) | 28 (93%) | 29 (97%) | 24 (80%) | 13.5 |
| Llama-3.2-3B (paper 2) | 26 (87%) | 25 (83%) | 19 (63%) | 17.7 |

**What this shows and what it does not.**

- Thirty questions are few. The 95 percent interval (Wilson) is about 10 to 16 points on each side: 28 of 30 is 79 to 98 percent, 23 of 30 is 59 to 88, 19 of 30 is 46 to 78. A difference of four or five questions between two models is not evidence that one is better.
- All four new models answer these questions about as well as the paper 2 models of similar size. Ling-3.0-tiny and Gemma-4-E2B are at the top of the new group (23 of 30 or more on instructions, 27 or more on math and code). None of them is clearly better or worse than SmallThinker, which is faster than all of them.
- The DeepSeek-R1 distills were not tested: they think out loud before answering and need much longer answers than this test allows. Qwen4-35B-A3B and Inkling 2 Mini only had the 10-question math quiz ([phase3_quality_probe.md](phase3_quality_probe.md)). Ternary-Bonsai-2.5-27B was not tested (too slow).
- The speeds in the last column are from the survey ([phase3_survey_table.md](phase3_survey_table.md)), not from this test.
- The server ran with n-gram self-speculation switched on by a Windows user setting on the test PC, as it did in paper 2 (see [How we measure](../docs/HOW_WE_MEASURE.md)). With greedy decoding this should not change the answers in exact arithmetic, but it changes the batch shapes, which probably contributes to the answer texts that differ between two identical runs (not tested). In these four runs 8 to 22 percent of the tokens written came from accepted drafts (`results/raw/quality_draft_counts.json`).

Raw answers: `results/raw/quality_<model>_gsm8k.jsonl`, `_humaneval.jsonl` and `_ifeval.jsonl` for `lfm2.5-8b-a1b-q4_0`, `ling-3.0-tiny-q4km`, `lfm3-1.7b-q4km` and `gemma-4-e2b-q4km`.
