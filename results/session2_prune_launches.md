### Phase 3 speed A/B: prune (tokens per second, tg128)

Run id: prune20261207T010456. llama-bench, 3 repeats per launch, 5 blocks. Each block: one throwaway warm-up per distinct (program, model) at the deepest depth, then every (cell, depth) once in random order (seed 20261208). Per-launch value = median of the repeats.

| cell | depth | launches | mean | median | SD | min to max | ms per token |
|---|---|---|---|---|---|---|---|
| official-orig | 0 | 5 | 61.84 | 61.79 | 1.87 | 59.5 to 64.4 | 16.17 |
| p65k-off | 0 | 5 | 61.86 | 62.26 | 1.56 | 59.3 to 63.4 | 16.17 |
| p65k-on | 0 | 5 | 73.72 | 72.82 | 2.61 | 70.8 to 76.5 | 13.56 |
| p32k-on | 0 | 5 | 81.64 | 82.15 | 1.20 | 79.7 to 82.6 | 12.25 |

### Comparisons (declared in the spec before the run)

| depth | base | test | mean diff | percent of base | 95 percent interval (percent of base) | Mann-Whitney p | ranges | verdict |
|---|---|---|---|---|---|---|---|---|
| 0 | p65k-off | p65k-on | +11.87 | +19.2% | +13.9% to +24.5% | 0.008 | no overlap | clear |
| 0 | p65k-off | p32k-on | +19.78 | +32.0% | +28.7% to +35.3% | 0.008 | no overlap | clear |
| 0 | official-orig | p65k-off | +0.01 | +0.0% | -4.1% to +4.1% | 1.000 | overlap | not clear |
| 0 | official-orig | p65k-on | +11.88 | +19.2% | +13.8% to +24.7% | 0.008 | no overlap | clear |

CPU load of the whole machine just before each measured launch (percent): median 6, max 20. Launches with load above 30: none.
Flag check: launches whose reported depth or thread count did not match the request: none. flash_attn values seen: ['-1']. build_commit seen: 2ed8d0971, unknown. GGML_FA_* switches in effect (per launch, as recorded): ['{"LLAMA_PRUNED_HEAD": "0"}', '{"LLAMA_PRUNED_HEAD": "1"}', '{}'].

### Every launch (warm-ups marked)

| seq | block | pos | warmup | cell | depth | start | repeats | median | load |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 1 | 0 | yes | p65k-off | 0 | 2026-12-07T01:04:58 | 62.7 | 62.73 | 6.0 |
| 2 | 1 | 0 | yes | p32k-on | 0 | 2026-12-07T01:05:03 | 81.7 | 81.73 | 10.0 |
| 3 | 1 | 0 | yes | official-orig | 0 | 2026-12-07T01:05:10 | 61.4 | 61.44 | 1.0 |
| 4 | 1 | 1 |  | p32k-on | 0 | 2026-12-07T01:05:17 | 82.5, 81.4, 82.8 | 82.50 | 17.0 |
| 5 | 1 | 2 |  | official-orig | 0 | 2026-12-07T01:05:25 | 59.3, 61.8, 64.4 | 61.79 | 7.0 |
| 6 | 1 | 3 |  | p65k-on | 0 | 2026-12-07T01:05:35 | 77.0, 76.4, 76.3 | 76.40 | 2.0 |
| 7 | 1 | 4 |  | p65k-off | 0 | 2026-12-07T01:05:47 | 61.6, 59.5, 63.5 | 61.62 | 4.0 |
| 8 | 2 | 0 | yes | p65k-off | 0 | 2026-12-07T01:05:57 | 57.7 | 57.68 | 14.0 |
| 9 | 2 | 0 | yes | p32k-on | 0 | 2026-12-07T01:06:02 | 82.7 | 82.73 | 7.0 |
| 10 | 2 | 0 | yes | official-orig | 0 | 2026-12-07T01:06:12 | 64.0 | 64.01 | 1.0 |
| 11 | 2 | 1 |  | p32k-on | 0 | 2026-12-07T01:06:23 | 82.6, 84.4, 79.8 | 82.57 | 3.0 |
| 12 | 2 | 2 |  | official-orig | 0 | 2026-12-07T01:06:31 | 63.9, 64.5, 64.4 | 64.42 | 9.0 |
| 13 | 2 | 3 |  | p65k-off | 0 | 2026-12-07T01:06:40 | 57.7, 59.3, 60.8 | 59.31 | 5.0 |
| 14 | 2 | 4 |  | p65k-on | 0 | 2026-12-07T01:06:54 | 65.7, 72.5, 70.8 | 70.81 | 7.0 |
| 15 | 3 | 0 | yes | p65k-off | 0 | 2026-12-07T01:07:03 | 62.7 | 62.73 | 2.0 |
| 16 | 3 | 0 | yes | p32k-on | 0 | 2026-12-07T01:07:08 | 82.2 | 82.21 | 24.0 |
| 17 | 3 | 0 | yes | official-orig | 0 | 2026-12-07T01:07:18 | 62.9 | 62.92 | 8.0 |
| 18 | 3 | 1 |  | p65k-on | 0 | 2026-12-07T01:07:30 | 73.7, 77.2, 76.5 | 76.55 | 4.0 |
| 19 | 3 | 2 |  | p65k-off | 0 | 2026-12-07T01:07:42 | 60.1, 62.8, 62.7 | 62.68 | 8.0 |
| 20 | 3 | 3 |  | official-orig | 0 | 2026-12-07T01:07:52 | 60.9, 58.2, 61.5 | 60.86 | 18.0 |
| 21 | 3 | 4 |  | p32k-on | 0 | 2026-12-07T01:08:02 | 82.8, 67.5, 81.3 | 81.31 | 6.0 |
| 22 | 4 | 0 | yes | p65k-off | 0 | 2026-12-07T01:08:16 | 53.5 | 53.49 | 2.0 |
| 23 | 4 | 0 | yes | p32k-on | 0 | 2026-12-07T01:08:26 | 80.9 | 80.94 | 7.0 |
| 24 | 4 | 0 | yes | official-orig | 0 | 2026-12-07T01:08:31 | 59.9 | 59.89 | 8.0 |
| 25 | 4 | 1 |  | official-orig | 0 | 2026-12-07T01:08:56 | 58.0, 62.1, 59.5 | 59.46 | 6.0 |
| 26 | 4 | 2 |  | p65k-off | 0 | 2026-12-07T01:09:06 | 60.1, 63.4, 63.6 | 63.41 | 17.0 |
| 27 | 4 | 3 |  | p65k-on | 0 | 2026-12-07T01:09:21 | 71.5, 72.8, 74.9 | 72.82 | 4.0 |
| 28 | 4 | 4 |  | p32k-on | 0 | 2026-12-07T01:09:30 | 83.3, 77.5, 79.7 | 79.68 | 6.0 |
| 29 | 5 | 0 | yes | p65k-off | 0 | 2026-12-07T01:09:44 | 61.6 | 61.63 | 2.0 |
| 30 | 5 | 0 | yes | p32k-on | 0 | 2026-12-07T01:09:50 | 85.3 | 85.34 | 1.0 |
| 31 | 5 | 0 | yes | official-orig | 0 | 2026-12-07T01:09:55 | 63.1 | 63.12 | 4.0 |
| 32 | 5 | 1 |  | p65k-off | 0 | 2026-12-07T01:10:06 | 63.2, 62.3, 58.3 | 62.26 | 4.0 |
| 33 | 5 | 2 |  | p32k-on | 0 | 2026-12-07T01:10:19 | 80.9, 82.6, 82.1 | 82.15 | 20.0 |
| 34 | 5 | 3 |  | official-orig | 0 | 2026-12-07T01:10:33 | 63.4, 62.7, 61.0 | 62.71 | 3.0 |
| 35 | 5 | 4 |  | p65k-on | 0 | 2026-12-07T01:10:49 | 72.0, 70.7, 76.6 | 72.05 | 4.0 |

Raw per launch data: results/raw/session2_prune/prune_launches.jsonl [path mapped to this package] (filter on the run id above).
