### Phase 3 speed A/B: head_fast (tokens per second, tg128)

**Disturbed by other work, not used for any claim.** 5 of its 20 measured launches began with the machine more than 30 percent busy (median load 16 percent), and the original head ran at 58 tokens/s against 63 to 64 on a quiet PC; no comparison came out clear. The run was repeated as head_fast2 with 6 blocks and a new seed; that repeat was specified after seeing this run. With the launches above 30 percent removed the verdicts of this run change, so it is disturbed in the strict sense.

Run id: head_fast20261207T001007. llama-bench, 3 repeats per launch, 5 blocks. Each block: one throwaway warm-up per distinct (program, model) at the deepest depth, then every (cell, depth) once in random order (seed 71). Per-launch value = median of the repeats.

| cell | depth | launches | mean | median | SD | min to max | ms per token |
|---|---|---|---|---|---|---|---|
| orig-q6k | 0 | 5 | 58.10 | 57.95 | 2.86 | 55.1 to 62.7 | 17.21 |
| head-q5k | 0 | 5 | 60.44 | 59.19 | 3.03 | 57.9 to 65.6 | 16.55 |
| head-q4k | 0 | 5 | 64.18 | 65.07 | 4.42 | 57.1 to 68.7 | 15.58 |
| head-q40 | 0 | 5 | 64.52 | 65.62 | 4.22 | 58.5 to 70.0 | 15.50 |

### Comparisons (declared in the spec before the run)

| depth | base | test | mean diff | percent of base | 95 percent interval (percent of base) | Mann-Whitney p | ranges | verdict |
|---|---|---|---|---|---|---|---|---|
| 0 | orig-q6k | head-q5k | +2.34 | +4.0% | -3.4% to +11.4% | 0.222 | overlap | not clear |
| 0 | orig-q6k | head-q4k | +6.08 | +10.5% | +0.9% to +20.1% | 0.056 | overlap | not clear |
| 0 | orig-q6k | head-q40 | +6.42 | +11.1% | +1.8% to +20.3% | 0.016 | overlap | not clear |

CPU load of the whole machine just before each measured launch (percent): median 16, max 40. Launches with load above 30: [6, 16, 21, 29, 39].
Flag check: launches whose reported depth or thread count did not match the request: none. flash_attn values seen: ['-1']. build_commit seen: 2ed8d0971. GGML_FA_* switches in effect (per launch, as recorded): ['{}'].

### Every launch (warm-ups marked)

| seq | block | pos | warmup | cell | depth | start | repeats | median | load |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 1 | 0 | yes | orig-q6k | 0 | 2026-12-07T00:10:09 | 58.4 | 58.44 | 15.0 |
| 2 | 1 | 0 | yes | head-q40 | 0 | 2026-12-07T00:10:17 | 61.0 | 61.04 | 5.0 |
| 3 | 1 | 0 | yes | head-q4k | 0 | 2026-12-07T00:10:24 | 66.0 | 66.01 | 3.0 |
| 4 | 1 | 0 | yes | head-q5k | 0 | 2026-12-07T00:10:31 | 64.1 | 64.06 | 17.0 |
| 5 | 1 | 1 |  | head-q5k | 0 | 2026-12-07T00:10:38 | 56.8, 60.5, 67.0 | 60.50 | 5.0 |
| 6 | 1 | 2 |  | orig-q6k | 0 | 2026-12-07T00:10:48 | 56.6, 52.1, 61.8 | 56.60 | 34.0 |
| 7 | 1 | 3 |  | head-q40 | 0 | 2026-12-07T00:11:00 | 59.2, 62.8, 64.0 | 62.84 | 16.0 |
| 8 | 1 | 4 |  | head-q4k | 0 | 2026-12-07T00:11:11 | 65.0, 60.1, 63.3 | 63.31 | 24.0 |
| 9 | 2 | 0 | yes | orig-q6k | 0 | 2026-12-07T00:11:23 | 62.3 | 62.32 | 7.0 |
| 10 | 2 | 0 | yes | head-q40 | 0 | 2026-12-07T00:11:30 | 64.0 | 64.00 | 36.0 |
| 11 | 2 | 0 | yes | head-q4k | 0 | 2026-12-07T00:11:37 | 62.8 | 62.81 | 5.0 |
| 12 | 2 | 0 | yes | head-q5k | 0 | 2026-12-07T00:11:44 | 60.8 | 60.81 | 11.0 |
| 13 | 2 | 1 |  | head-q5k | 0 | 2026-12-07T00:11:52 | 58.2, 59.0, 61.0 | 59.05 | 24.0 |
| 14 | 2 | 2 |  | head-q40 | 0 | 2026-12-07T00:12:02 | 65.6, 63.4, 66.6 | 65.62 | 7.0 |
| 15 | 2 | 3 |  | orig-q6k | 0 | 2026-12-07T00:12:13 | 53.6, 55.1, 58.3 | 55.13 | 8.0 |
| 16 | 2 | 4 |  | head-q4k | 0 | 2026-12-07T00:12:25 | 65.1, 62.5, 68.7 | 65.07 | 40.0 |
| 17 | 3 | 0 | yes | orig-q6k | 0 | 2026-12-07T00:12:36 | 56.7 | 56.74 | 7.0 |
| 18 | 3 | 0 | yes | head-q40 | 0 | 2026-12-07T00:12:42 | 67.9 | 67.93 | 4.0 |
| 19 | 3 | 0 | yes | head-q4k | 0 | 2026-12-07T00:12:49 | 67.3 | 67.31 | 9.0 |
| 20 | 3 | 0 | yes | head-q5k | 0 | 2026-12-07T00:12:56 | 61.6 | 61.57 | 5.0 |
| 21 | 3 | 1 |  | head-q5k | 0 | 2026-12-07T00:13:03 | 57.4, 61.2, 57.9 | 57.86 | 40.0 |
| 22 | 3 | 2 |  | head-q40 | 0 | 2026-12-07T00:13:13 | 59.4, 67.1, 65.6 | 65.62 | 25.0 |
| 23 | 3 | 3 |  | orig-q6k | 0 | 2026-12-07T00:13:25 | 57.0, 58.1, 62.4 | 58.05 | 8.0 |
| 24 | 3 | 4 |  | head-q4k | 0 | 2026-12-07T00:13:37 | 68.7, 61.5, 68.9 | 68.65 | 12.0 |
| 25 | 4 | 0 | yes | orig-q6k | 0 | 2026-12-07T00:13:47 | 56.2 | 56.18 | 11.0 |
| 26 | 4 | 0 | yes | head-q40 | 0 | 2026-12-07T00:13:53 | 68.2 | 68.16 | 26.0 |
| 27 | 4 | 0 | yes | head-q4k | 0 | 2026-12-07T00:14:00 | 68.3 | 68.26 | 7.0 |
| 28 | 4 | 0 | yes | head-q5k | 0 | 2026-12-07T00:14:08 | 63.2 | 63.24 | 3.0 |
| 29 | 4 | 1 |  | head-q5k | 0 | 2026-12-07T00:14:15 | 56.8, 59.2, 63.3 | 59.19 | 34.0 |
| 30 | 4 | 2 |  | head-q40 | 0 | 2026-12-07T00:14:25 | 64.6, 55.6, 58.5 | 58.52 | 12.0 |
| 31 | 4 | 3 |  | head-q4k | 0 | 2026-12-07T00:14:37 | 55.9, 67.0, 66.7 | 66.74 | 3.0 |
| 32 | 4 | 4 |  | orig-q6k | 0 | 2026-12-07T00:14:48 | 60.5, 58.0, 56.8 | 57.95 | 3.0 |
| 33 | 5 | 0 | yes | orig-q6k | 0 | 2026-12-07T00:15:00 | 62.2 | 62.19 | 16.0 |
| 34 | 5 | 0 | yes | head-q40 | 0 | 2026-12-07T00:15:06 | 64.6 | 64.64 | 3.0 |
| 35 | 5 | 0 | yes | head-q4k | 0 | 2026-12-07T00:15:14 | 63.7 | 63.72 | 5.0 |
| 36 | 5 | 0 | yes | head-q5k | 0 | 2026-12-07T00:15:22 | 66.4 | 66.38 | 23.0 |
| 37 | 5 | 1 |  | head-q40 | 0 | 2026-12-07T00:15:29 | 70.6, 70.0, 68.7 | 69.99 | 15.0 |
| 38 | 5 | 2 |  | head-q5k | 0 | 2026-12-07T00:15:42 | 66.9, 65.6, 62.4 | 65.60 | 13.0 |
| 39 | 5 | 3 |  | head-q4k | 0 | 2026-12-07T00:15:52 | 52.6, 57.1, 67.5 | 57.12 | 32.0 |
| 40 | 5 | 4 |  | orig-q6k | 0 | 2026-12-07T00:16:05 | 62.7, 63.3, 60.3 | 62.74 | 25.0 |

Raw per launch data: results/raw/phase3_head_fast_launches.jsonl (filter on the run id above).
