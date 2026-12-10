# exp_smart100: can a smart model reach 100 tokens/s in one chat here? (owner's ask, 2026-12-10 about 15:15)

Status: PILOT only (one launch per setting, 4 prompts); no formal run and no rules for a formal run were written. Every number here is labelled pilot.

## Arithmetic first (CALCULATED, model ms/token = MB/37 + 1.04)
100 tokens/s leaves about 330 MB per token. Qwen3.5-4B (80 of 90 questions, paper 7) reads about 2.3 GB per token: at most about 16 tokens/s plain. The smartest model that reads little per token in this project is SmallThinker-4B-A0.6B (78 of 90 in paper 2: 23 math, 30 code, 25 instructions), 551 MB per token; with the lossless 91,349-row head (the published AutoMapper-free v3 list `keep3noAM_102400.txt`, same token table as Qwen3-0.6B) 476 MB: about 72 tokens/s at most.

## Pilot chats (`pilot_cfg.json`, runner `chat_bench.py`, run chat20261210T152233; 4 threads, 256 tokens, greedy, first 4 prompts of exp_q35)
| setting | mean tokens/s | per reply |
|---|---|---|
| official program, stock file | 56.8 | 55.8 to 57.4 |
| session2 build, 91,349-row head | 66.1 | 63.4 to 67.3 |
| same, threads pinned to odd logical processors + greedy-only chain | 62.6 | 62.2 to 62.8 (same text as unpinned in 4 of 4) |
| 91,349-row head, 3 experts per token (1-byte change), pinned + greedy-only chain | 75.3 | 74.4 to 76.9 |
| 91,349-row head + Qwen3-0.6B (91,349-row head) as draft model, 3 drafts | 28.8 | 25.0 to 34.6 (56% of drafts accepted) |

## 30-question tests (`scores_30q.md`; the paper 2 method, session2 build prunedq3)
| setting | math | code | instructions | total of 90 |
|---|---|---|---|---|
| 91,349-row head | 19 | 30 | 24 | 73 |
| 91,349-row head, 3 experts | 21 | 30 | 19 | 70 |
For comparison only (other runs, other builds): official program 23 / 30 / 25 = 78 (paper 2); session2 pruned build with its head switched off 21 / 30 / 24 = 75 (README result 11). No head-off control was run in this build, so the 2 to 5 point gap of the trimmed head is not separated from build and run noise.
