### Phase 3: a small math quiz for the two biggest models (measured)

Qwen4-35B-A3B (the smallest file, UD-IQ1_S) and Inkling 2 Mini (UD-IQ2_XXS) are heavily compressed, so a speed number alone says nothing about whether they still work. We gave both the first 10 questions of the GSM8K test (grade-school math word problems), using the same programs and settings as paper 2's quality test: `benchmarks/quality/run_eval.py`, one question at a time, greedy answers (temperature 0), thinking mode off, at most 1024 generated tokens per answer, a final line "Final answer: N" that is compared with the known answer. The questions are the first 10 of the fixed, seeded order that paper 2 used for its first 30, so the older models can be compared on the same questions.

| Model | Right out of the first 10 | Notes |
|---|---|---|
| Qwen4-35B-A3B (UD-IQ1_S, 21.3 GB file) | **10** | every answer finished and shows its working; 9.1 tokens/s written in total, 3.0 minutes for all ten |
| Inkling 2 Mini (UD-IQ2_XXS) | **9** | one answer (question 4, index 3) used all 1024 tokens without giving a final answer and was counted wrong; 7.8 tokens/s, 8.8 minutes |
| Llama-3.2-3B | 10 | paper 2 run, same questions |
| Qwen3-4B-Instruct | 10 | paper 2 run |
| Qwen3.5-4B | 10 | paper 2 run |
| Ternary-Bonsai-2 4B | 9 | paper 2 run |
| SmallThinker-4B-A0.6B | 9 | paper 2 run (8 in the control rerun and 8 with flash attention off, both from paper 4's test) |
| Ternary-Bonsai-2 2B | 7 | paper 2 run |
| Qwen3.5-2B | 7 | paper 2 run |
| BitNet b1.58 2B4T (community file) | 0 | paper 2 run; the file prints nonsense |

**What this shows and what it does not.**

- Qwen4-35B-A3B got 10 of the 10 questions right and Inkling 2 Mini 9. That is all it shows: ten questions are too few to say how smart either model is at this compression.
- Ten questions are very few. With 10 of 10 right the true rate could be as low as about 72 percent (95 percent Wilson interval 72 to 100 percent), and with 9 of 10 as low as about 60 percent (60 to 98 percent). A difference of one or two questions between models is not evidence that one is better.
- GSM8K is the easiest of the three tests we use. This says nothing about code, instruction following, long answers or knowledge.
- The older models' numbers come from paper 2's runs of the same harness; the two big models were run on 2026-12-06 after the Phase 3 survey.
- The server ran with n-gram self-speculation switched on by a Windows user setting on the test PC (see [How we measure](../docs/HOW_WE_MEASURE.md)). Its log shows draft steps in 3 of the 10 Qwen4 requests (18 of 180 drafted tokens accepted, about 1 percent of the 1,656 tokens written) and in 7 of the 10 Inkling requests (359 of 1,152 accepted, about 9 percent of the 4,110 tokens written); the counts are in `results/raw/quality_draft_counts.json`, made by `benchmarks/phase3/draft_counts.py` from the server logs, which are not published because they hold local paths. The tokens per second in the table therefore come from runs with the drafter on and are not clean speed measurements; the speeds of the survey come from `llama-bench`, which ignores the setting.

Raw answers: `results/raw/quality_qwen4-35b-a3b-iq1s_gsm8k.jsonl` and `results/raw/quality_inkling-2-mini-iq2xxs_gsm8k.jsonl` (the text of every answer, the number of tokens and the time).
