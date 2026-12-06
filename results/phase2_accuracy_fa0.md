### Phase 2 accuracy check: flash attention off vs default (SmallThinker-4B-A0.6B Q4_0, greedy, same harness)

Same items and same harness as the existing default run (first 30 items of each task in the fixed order, 6 slots, 8 threads, no thinking flag). Only the server flag -fa off differs. Scores use the harness scorers: GSM8K final number match, HumanEval pass on the unit tests, IFEval strict prompt level (loose shown on its own row).
With 30 items per task a difference of one or two questions is well within chance. The McNemar test only uses the questions where exactly one run is right. Identical text counts show how often the two runs produced exactly the same answer text (parallel slots can make greedy outputs differ slightly even with the same flags, so a control run with identical flags is the fair baseline when it is available).

#### smallthinker-4b-a0.6b-q4_0_fa0 compared with smallthinker-4b-a0.6b-q4_0

| task | n paired | smallthinker-4b-a0.6b-q4_0 correct | smallthinker-4b-a0.6b-q4_0_fa0 correct | only smallthinker-4b-a0.6b-q4_0 right | only smallthinker-4b-a0.6b-q4_0_fa0 right | both right | both wrong | McNemar exact p | identical output text | truncated (smallthinker-4b-a0.6b-q4_0 / smallthinker-4b-a0.6b-q4_0_fa0) | mean tokens (smallthinker-4b-a0.6b-q4_0 / smallthinker-4b-a0.6b-q4_0_fa0) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| gsm8k | 30 | 23 | 22 | 2 | 1 | 21 | 6 | 1.000 | 11 of 30 | 0 / 0 | 197 / 220 |
| humaneval | 30 | 30 | 30 | 0 | 0 | 30 | 0 | 1.000 | 23 of 30 | 0 / 0 | 101 / 105 |
| ifeval | 30 | 25 | 21 | 4 | 0 | 21 | 5 | 0.125 | 6 of 30 | 3 / 3 | 325 / 314 |
| ifeval (loose, prompt level) | 30 | 26 | 23 | | | | | | | | |

#### control: smallthinker-4b-a0.6b-q4_0_ctl compared with smallthinker-4b-a0.6b-q4_0 (same flags as the default run, repeated)

| task | n paired | smallthinker-4b-a0.6b-q4_0 correct | smallthinker-4b-a0.6b-q4_0_ctl correct | only smallthinker-4b-a0.6b-q4_0 right | only smallthinker-4b-a0.6b-q4_0_ctl right | both right | both wrong | McNemar exact p | identical output text | truncated (smallthinker-4b-a0.6b-q4_0 / smallthinker-4b-a0.6b-q4_0_ctl) | mean tokens (smallthinker-4b-a0.6b-q4_0 / smallthinker-4b-a0.6b-q4_0_ctl) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| gsm8k | 30 | 23 | 23 | 1 | 1 | 22 | 6 | 1.000 | 24 of 30 | 0 / 0 | 197 / 197 |
| humaneval | 30 | 30 | 30 | 0 | 0 | 30 | 0 | 1.000 | 30 of 30 | 0 / 0 | 101 / 101 |
| ifeval | 30 | 25 | 25 | 0 | 0 | 25 | 5 | 1.000 | 27 of 30 | 3 / 4 | 325 / 330 |
| ifeval (loose, prompt level) | 30 | 26 | 26 | | | | | | | | |

