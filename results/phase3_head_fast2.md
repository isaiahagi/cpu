### Phase 3 speed A/B: head_fast2 (tokens per second, tg128)

Repeat of [head_fast](phase3_head_fast.md), which was disturbed by other work (see there). Same cells and the same declared comparisons, 6 blocks instead of 5 and a new seed; the repeat was specified after seeing the first run. Without its one launch that began above 30 percent load the gains are +7.4%, +12.0% and +13.1% (all still clear). The original head ran at 61.5 here (mean), a little below the 63.7 average of earlier quiet runs; against 63.7 the gains are about 4 points smaller.

Run id: head_fast220261207T002633. llama-bench, 3 repeats per launch, 6 blocks. Each block: one throwaway warm-up per distinct (program, model) at the deepest depth, then every (cell, depth) once in random order (seed 73). Per-launch value = median of the repeats.

| cell | depth | launches | mean | median | SD | min to max | ms per token |
|---|---|---|---|---|---|---|---|
| orig-q6k | 0 | 6 | 61.47 | 62.51 | 2.66 | 56.4 to 63.3 | 16.27 |
| head-q5k | 0 | 6 | 65.93 | 66.09 | 1.52 | 63.5 to 67.9 | 15.17 |
| head-q4k | 0 | 6 | 68.78 | 68.67 | 1.21 | 67.2 to 70.7 | 14.54 |
| head-q40 | 0 | 6 | 69.43 | 69.39 | 1.06 | 67.6 to 70.7 | 14.40 |

### Comparisons (declared in the spec before the run)

| depth | base | test | mean diff | percent of base | 95 percent interval (percent of base) | Mann-Whitney p | ranges | verdict |
|---|---|---|---|---|---|---|---|---|
| 0 | orig-q6k | head-q5k | +4.46 | +7.3% | +2.6% to +12.0% | 0.002 | no overlap | clear |
| 0 | orig-q6k | head-q4k | +7.31 | +11.9% | +7.3% to +16.5% | 0.002 | no overlap | clear |
| 0 | orig-q6k | head-q40 | +7.97 | +13.0% | +8.4% to +17.5% | 0.002 | no overlap | clear |

CPU load of the whole machine just before each measured launch (percent): median 5, max 34. Launches with load above 30: [13].
Flag check: launches whose reported depth or thread count did not match the request: none. flash_attn values seen: ['-1']. build_commit seen: 2ed8d0971. GGML_FA_* switches in effect (per launch, as recorded): ['{}'].

### Every launch (warm-ups marked)

| seq | block | pos | warmup | cell | depth | start | repeats | median | load |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 1 | 0 | yes | orig-q6k | 0 | 2026-12-07T00:26:34 | 58.0 | 57.99 | 22.0 |
| 2 | 1 | 0 | yes | head-q40 | 0 | 2026-12-07T00:26:40 | 65.5 | 65.48 | 2.0 |
| 3 | 1 | 0 | yes | head-q4k | 0 | 2026-12-07T00:26:47 | 68.4 | 68.39 | 2.0 |
| 4 | 1 | 0 | yes | head-q5k | 0 | 2026-12-07T00:26:54 | 66.8 | 66.83 | 9.0 |
| 5 | 1 | 1 |  | head-q40 | 0 | 2026-12-07T00:27:01 | 69.0, 71.2, 69.4 | 69.41 | 7.0 |
| 6 | 1 | 2 |  | head-q5k | 0 | 2026-12-07T00:27:11 | 64.3, 68.0, 67.9 | 67.93 | 5.0 |
| 7 | 1 | 3 |  | orig-q6k | 0 | 2026-12-07T00:27:20 | 60.4, 63.3, 63.6 | 63.27 | 2.0 |
| 8 | 1 | 4 |  | head-q4k | 0 | 2026-12-07T00:27:32 | 67.4, 69.2, 69.6 | 69.24 | 5.0 |
| 9 | 2 | 0 | yes | orig-q6k | 0 | 2026-12-07T00:27:42 | 61.4 | 61.44 | 2.0 |
| 10 | 2 | 0 | yes | head-q40 | 0 | 2026-12-07T00:27:48 | 70.3 | 70.25 | 6.0 |
| 11 | 2 | 0 | yes | head-q4k | 0 | 2026-12-07T00:27:55 | 62.1 | 62.10 | 17.0 |
| 12 | 2 | 0 | yes | head-q5k | 0 | 2026-12-07T00:28:02 | 66.1 | 66.11 | 3.0 |
| 13 | 2 | 1 |  | orig-q6k | 0 | 2026-12-07T00:28:10 | 61.8, 60.2, 63.1 | 61.82 | 34.0 |
| 14 | 2 | 2 |  | head-q4k | 0 | 2026-12-07T00:28:21 | 68.2, 67.2, 69.7 | 68.20 | 0.0 |
| 15 | 2 | 3 |  | head-q40 | 0 | 2026-12-07T00:28:32 | 68.1, 69.4, 70.2 | 69.37 | 8.0 |
| 16 | 2 | 4 |  | head-q5k | 0 | 2026-12-07T00:28:42 | 63.4, 66.8, 66.7 | 66.74 | 3.0 |
| 17 | 3 | 0 | yes | orig-q6k | 0 | 2026-12-07T00:28:53 | 60.7 | 60.74 | 6.0 |
| 18 | 3 | 0 | yes | head-q40 | 0 | 2026-12-07T00:29:00 | 70.2 | 70.16 | 6.0 |
| 19 | 3 | 0 | yes | head-q4k | 0 | 2026-12-07T00:29:09 | 69.8 | 69.84 | 9.0 |
| 20 | 3 | 0 | yes | head-q5k | 0 | 2026-12-07T00:29:16 | 66.6 | 66.64 | 3.0 |
| 21 | 3 | 1 |  | head-q40 | 0 | 2026-12-07T00:29:22 | 67.6, 65.2, 68.4 | 67.60 | 6.0 |
| 22 | 3 | 2 |  | head-q4k | 0 | 2026-12-07T00:29:36 | 59.0, 69.1, 68.2 | 68.19 | 1.0 |
| 23 | 3 | 3 |  | head-q5k | 0 | 2026-12-07T00:29:48 | 65.2, 65.2, 66.2 | 65.17 | 20.0 |
| 24 | 3 | 4 |  | orig-q6k | 0 | 2026-12-07T00:30:01 | 60.8, 61.0, 54.7 | 60.81 | 5.0 |
| 25 | 4 | 0 | yes | orig-q6k | 0 | 2026-12-07T00:30:12 | 63.0 | 63.00 | 7.0 |
| 26 | 4 | 0 | yes | head-q40 | 0 | 2026-12-07T00:30:18 | 69.5 | 69.50 | 18.0 |
| 27 | 4 | 0 | yes | head-q4k | 0 | 2026-12-07T00:30:25 | 65.3 | 65.29 | 8.0 |
| 28 | 4 | 0 | yes | head-q5k | 0 | 2026-12-07T00:30:33 | 65.6 | 65.63 | 6.0 |
| 29 | 4 | 1 |  | head-q4k | 0 | 2026-12-07T00:30:39 | 70.7, 70.7, 70.8 | 70.73 | 5.0 |
| 30 | 4 | 2 |  | orig-q6k | 0 | 2026-12-07T00:30:48 | 63.4, 63.3, 63.3 | 63.26 | 7.0 |
| 31 | 4 | 3 |  | head-q40 | 0 | 2026-12-07T00:30:59 | 70.5, 69.8, 70.2 | 70.23 | 1.0 |
| 32 | 4 | 4 |  | head-q5k | 0 | 2026-12-07T00:31:10 | 66.6, 66.6, 66.8 | 66.65 | 2.0 |
| 33 | 5 | 0 | yes | orig-q6k | 0 | 2026-12-07T00:31:20 | 63.1 | 63.07 | 3.0 |
| 34 | 5 | 0 | yes | head-q40 | 0 | 2026-12-07T00:31:31 | 70.0 | 70.00 | 23.0 |
| 35 | 5 | 0 | yes | head-q4k | 0 | 2026-12-07T00:31:38 | 59.4 | 59.42 | 2.0 |
| 36 | 5 | 0 | yes | head-q5k | 0 | 2026-12-07T00:31:45 | 66.3 | 66.34 | 5.0 |
| 37 | 5 | 1 |  | head-q40 | 0 | 2026-12-07T00:31:52 | 69.3, 68.6, 69.9 | 69.30 | 6.0 |
| 38 | 5 | 2 |  | head-q4k | 0 | 2026-12-07T00:32:05 | 67.2, 68.7, 66.6 | 67.18 | 8.0 |
| 39 | 5 | 3 |  | head-q5k | 0 | 2026-12-07T00:32:18 | 63.5, 67.0, 61.1 | 63.54 | 2.0 |
| 40 | 5 | 4 |  | orig-q6k | 0 | 2026-12-07T00:32:32 | 56.4, 55.3, 62.0 | 56.43 | 6.0 |
| 41 | 6 | 0 | yes | orig-q6k | 0 | 2026-12-07T00:32:44 | 62.8 | 62.81 | 5.0 |
| 42 | 6 | 0 | yes | head-q40 | 0 | 2026-12-07T00:32:49 | 70.5 | 70.48 | 4.0 |
| 43 | 6 | 0 | yes | head-q4k | 0 | 2026-12-07T00:32:56 | 69.5 | 69.51 | 8.0 |
| 44 | 6 | 0 | yes | head-q5k | 0 | 2026-12-07T00:33:03 | 64.3 | 64.26 | 6.0 |
| 45 | 6 | 1 |  | head-q40 | 0 | 2026-12-07T00:33:09 | 70.7, 70.7, 70.9 | 70.69 | 2.0 |
| 46 | 6 | 2 |  | head-q4k | 0 | 2026-12-07T00:33:24 | 67.8, 69.8, 69.1 | 69.14 | 2.0 |
| 47 | 6 | 3 |  | head-q5k | 0 | 2026-12-07T00:33:38 | 65.5, 63.4, 66.2 | 65.54 | 4.0 |
| 48 | 6 | 4 |  | orig-q6k | 0 | 2026-12-07T00:33:52 | 63.5, 61.7, 63.2 | 63.20 | 8.0 |

Raw per launch data: results/raw/phase3_head_fast2_launches.jsonl (filter on the run id above).
