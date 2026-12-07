### Phase 3: do the lower-bit output heads change how well SmallThinker answers? (measured, 30 questions per test)

SmallThinker-4B-A0.6B (Q4_0 file) keeps its output head in Q6_K. The files with the head stored in fewer bits ([phase3_head_kld.md](phase3_head_kld.md)) are faster ([phase3_head_fast2.md](phase3_head_fast2.md)). Here is what they do to answers, with the same test as paper 2: the first 30 questions of GSM8K (math), HumanEval (code) and IFEval (instruction following), greedy answers, thinking mode off, `benchmarks/quality/run_eval.py`. Each cell is the number of questions answered correctly out of 30.

| Output head | Speed in the timing run (tokens/s, empty chat) | Math (GSM8K) | Code (HumanEval) | Instructions (IFEval) |
|---|---|---|---|---|
| original, Q6_K | 61.5 | 23 | 30 | 25 |
| original, control rerun (paper 4) | | 23 | 30 | 25 |
| Q5_K (5.5 bits) | 65.9 (+7.3%, clear) | 21 | 30 | 25 |
| Q4_K (4.5 bits) | 68.8 (+11.9%, clear) | 19 | 30 | 23 |
| Q4_0 (4.5 bits) | 69.4 (+13.0%, clear) | not run | not run | not run |

**Question by question** (`benchmarks/phase3/diff_answers.py`, every run against the first original run, all answered by the same official llama-server). "Identical" counts answer texts that are the same character for character (math / code / instructions, of 30 each); "worse" and "better" count questions that went from right to wrong and from wrong to right; p is the exact two-sided sign test on those two counts (chosen after seeing the data, not corrected for the number of comparisons).

| Run | Identical text | Worse | Better | p |
|---|---|---|---|---|
| original, control rerun | 24 / 30 / 27 | 1 | 1 | 1.00 |
| original, flash attention off | 11 / 23 / 6 | 6 | 1 | 0.125 |
| Q5_K head | 6 / 26 / 8 | 4 | 2 | 0.69 |
| Q4_K head | 3 / 20 / 3 | 9 | 3 | 0.146 |

Both heads change most answer texts (only 6 of 30 math answers are identical with Q5_K, 3 of 30 with Q4_K), but so does flash attention off, which should not matter; none of the three changes is clear against the control rerun or against each other.

**What this shows and what it does not.**

- The scores of the lower-bit heads are at or a little below the original: math goes 23, 21, 19 and instructions 25, 25, 23 as the head gets smaller, and code stays 30 of 30. Each step is inside the noise of 30 questions: the original itself scored 22 to 23 of 30 on math and 21 to 25 on instructions in three runs (paper 2, its control rerun and the run with flash attention off, which changes the answers by about as much as these heads do), and the 95 percent interval of 23 of 30 is 59 to 88 percent.
- The direction matches what the answer-shift test measured (the top token changes for 1 token in 21 with the Q5_K head and 1 in 12 with Q4_K, [phase3_head_kld.md](phase3_head_kld.md)), but 30 questions cannot confirm it. A test with far more questions would be needed to say whether the 4.5-bit head costs a few points of math.
- The Q4_0 head was not run through the question sets (the Q4_K head has the same size and the better answer-shift result).
- One model, one set of 30 questions per test, one run each.
- The server ran with n-gram self-speculation switched on by a Windows user setting on the test PC, in every run of this table (see [How we measure](../docs/HOW_WE_MEASURE.md)).

Raw answers: `results/raw/quality_smallthinker-head-q5k_<task>.jsonl` and `quality_smallthinker-head-q4k_<task>.jsonl`.
