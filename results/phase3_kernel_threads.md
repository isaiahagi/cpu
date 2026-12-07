### Phase 3 speed A/B: kernel_threads (tokens per second, tg128)

Run id: kernel_threads20261206T221553. llama-bench, 3 repeats per launch, 4 blocks. Each block: one throwaway warm-up per distinct (program, model) at the deepest depth, then every (cell, depth) once in random order (seed 61). Per-launch value = median of the repeats.

| cell | depth | launches | mean | median | SD | min to max | ms per token |
|---|---|---|---|---|---|---|---|
| old_t4 | 2048 | 4 | 38.01 | 38.28 | 0.65 | 37.0 to 38.4 | 26.31 |
| new_t4 | 2048 | 4 | 51.51 | 52.49 | 2.50 | 47.8 to 53.2 | 19.42 |
| old_t5 | 2048 | 4 | 39.27 | 39.49 | 0.85 | 38.1 to 40.0 | 25.47 |
| new_t5 | 2048 | 4 | 52.10 | 52.13 | 0.72 | 51.2 to 52.9 | 19.20 |
| old_t6 | 2048 | 4 | 37.61 | 37.70 | 2.47 | 35.0 to 40.1 | 26.59 |
| new_t6 | 2048 | 4 | 50.31 | 50.68 | 0.96 | 48.9 to 51.0 | 19.88 |

### Comparisons (declared in the spec before the run)

| depth | base | test | mean diff | percent of base | 95 percent interval (percent of base) | Mann-Whitney p | ranges | verdict |
|---|---|---|---|---|---|---|---|---|
| 2048 | old_t4 | new_t4 | +13.50 | +35.5% | +25.4% to +45.7% | 0.029 | no overlap | clear |
| 2048 | old_t5 | new_t5 | +12.83 | +32.7% | +29.2% to +36.2% | 0.029 | no overlap | clear |
| 2048 | old_t6 | new_t6 | +12.70 | +33.8% | +23.9% to +43.6% | 0.029 | no overlap | clear |
| 2048 | new_t4 | new_t5 | +0.59 | +1.1% | -6.3% to +8.6% | 0.686 | overlap | not clear |
| 2048 | new_t4 | new_t6 | -1.20 | -2.3% | -9.6% to +5.0% | 0.343 | overlap | not clear |
| 2048 | old_t4 | old_t5 | +1.26 | +3.3% | -0.2% to +6.8% | 0.200 | overlap | not clear |

CPU load of the whole machine just before each measured launch (percent): median 4, max 42. Launches with load above 30: [2].
Flag check: launches whose reported depth or thread count did not match the request: none. flash_attn values seen: ['-1']. build_commit seen: unknown. GGML_FA_* switches in effect (per launch, as recorded): ['{"GGML_FA_GQA": "0"}', '{"GGML_FA_GQA": "1"}'].

### Every launch (warm-ups marked)

| seq | block | pos | warmup | cell | depth | start | repeats | median | load |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 1 | 0 | yes | old_t4 | 2048 | 2026-12-06T22:15:55 | 37.2 | 37.19 | 4.0 |
| 2 | 1 | 1 |  | old_t4 | 2048 | 2026-12-06T22:16:15 | 37.0, 32.4, 37.7 | 37.04 | 42.0 |
| 3 | 1 | 2 |  | old_t5 | 2048 | 2026-12-06T22:16:41 | 38.1, 38.7, 36.1 | 38.10 | 2.0 |
| 4 | 1 | 3 |  | new_t6 | 2048 | 2026-12-06T22:17:04 | 48.7, 48.9, 50.4 | 48.89 | 1.0 |
| 5 | 1 | 4 |  | old_t6 | 2048 | 2026-12-06T22:17:24 | 36.1, 33.7, 38.0 | 36.05 | 2.0 |
| 6 | 1 | 5 |  | new_t4 | 2048 | 2026-12-06T22:17:47 | 51.1, 47.8, 47.7 | 47.82 | 14.0 |
| 7 | 1 | 6 |  | new_t5 | 2048 | 2026-12-06T22:18:09 | 52.4, 52.5, 50.7 | 52.40 | 1.0 |
| 8 | 2 | 0 | yes | old_t4 | 2048 | 2026-12-06T22:18:30 | 35.2 | 35.21 | 6.0 |
| 9 | 2 | 1 |  | old_t6 | 2048 | 2026-12-06T22:18:48 | 39.2, 35.0, 32.1 | 35.00 | 19.0 |
| 10 | 2 | 2 |  | new_t6 | 2048 | 2026-12-06T22:19:11 | 51.5, 50.5, 43.9 | 50.53 | 4.0 |
| 11 | 2 | 3 |  | new_t4 | 2048 | 2026-12-06T22:19:32 | 52.1, 50.7, 52.5 | 52.07 | 11.0 |
| 12 | 2 | 4 |  | new_t5 | 2048 | 2026-12-06T22:19:54 | 52.8, 51.0, 51.9 | 51.87 | 12.0 |
| 13 | 2 | 5 |  | old_t4 | 2048 | 2026-12-06T22:20:14 | 38.4, 37.5, 38.3 | 38.28 | 2.0 |
| 14 | 2 | 6 |  | old_t5 | 2048 | 2026-12-06T22:20:39 | 38.7, 40.0, 40.3 | 39.99 | 4.0 |
| 15 | 3 | 0 | yes | old_t4 | 2048 | 2026-12-06T22:21:01 | 38.4 | 38.43 | 6.0 |
| 16 | 3 | 1 |  | old_t5 | 2048 | 2026-12-06T22:21:19 | 38.9, 39.8, 39.9 | 39.82 | 4.0 |
| 17 | 3 | 2 |  | new_t6 | 2048 | 2026-12-06T22:21:42 | 49.5, 51.0, 51.8 | 50.98 | 1.0 |
| 18 | 3 | 3 |  | new_t4 | 2048 | 2026-12-06T22:22:01 | 51.2, 52.9, 52.9 | 52.91 | 1.0 |
| 19 | 3 | 4 |  | old_t6 | 2048 | 2026-12-06T22:22:22 | 38.9, 40.1, 40.1 | 40.06 | 7.0 |
| 20 | 3 | 5 |  | new_t5 | 2048 | 2026-12-06T22:22:44 | 51.2, 50.9, 52.0 | 51.22 | 1.0 |
| 21 | 3 | 6 |  | old_t4 | 2048 | 2026-12-06T22:23:04 | 38.3, 38.9, 37.7 | 38.27 | 3.0 |
| 22 | 4 | 0 | yes | old_t4 | 2048 | 2026-12-06T22:23:28 | 38.5 | 38.54 | 2.0 |
| 23 | 4 | 1 |  | new_t4 | 2048 | 2026-12-06T22:23:46 | 52.7, 53.2, 53.3 | 53.21 | 7.0 |
| 24 | 4 | 2 |  | new_t5 | 2048 | 2026-12-06T22:24:07 | 52.9, 53.0, 52.9 | 52.89 | 5.0 |
| 25 | 4 | 3 |  | new_t6 | 2048 | 2026-12-06T22:24:27 | 49.5, 50.8, 51.5 | 50.83 | 2.0 |
| 26 | 4 | 4 |  | old_t6 | 2048 | 2026-12-06T22:24:47 | 39.1, 39.3, 40.2 | 39.34 | 6.0 |
| 27 | 4 | 5 |  | old_t4 | 2048 | 2026-12-06T22:25:08 | 38.4, 38.9, 37.7 | 38.43 | 2.0 |
| 28 | 4 | 6 |  | old_t5 | 2048 | 2026-12-06T22:25:32 | 39.2, 40.4, 38.8 | 39.16 | 8.0 |

Raw per launch data: results/raw/phase3_kernel_threads_launches.jsonl (filter on the run id above).
