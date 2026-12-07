### Phase 3 speed A/B: kernel_llama (tokens per second, tg128)

Run id: kernel_llama20261206T195328. llama-bench, 3 repeats per launch, 4 blocks. Each block: one throwaway warm-up per distinct (program, model) at the deepest depth, then every (cell, depth) once in random order (seed 22). Per-launch value = median of the repeats.

| cell | depth | launches | mean | median | SD | min to max | ms per token |
|---|---|---|---|---|---|---|---|
| stock | 0 | 4 | 18.57 | 18.55 | 0.10 | 18.5 to 18.7 | 53.86 |
| stock | 2048 | 4 | 13.14 | 13.16 | 0.06 | 13.1 to 13.2 | 76.10 |
| gqa | 0 | 4 | 18.36 | 18.33 | 0.17 | 18.2 to 18.6 | 54.47 |
| gqa | 2048 | 4 | 15.18 | 15.27 | 0.20 | 14.9 to 15.3 | 65.87 |
| fa0 | 0 | 4 | 17.55 | 17.80 | 0.58 | 16.7 to 17.9 | 56.98 |
| fa0 | 2048 | 4 | 14.86 | 14.87 | 0.05 | 14.8 to 14.9 | 67.28 |

### Comparisons (declared in the spec before the run)

| depth | base | test | mean diff | percent of base | 95 percent interval (percent of base) | Mann-Whitney p | ranges | verdict |
|---|---|---|---|---|---|---|---|---|
| 0 | stock | gqa | -0.21 | -1.1% | -2.5% to +0.3% | 0.114 | overlap | not clear |
| 0 | fa0 | gqa | +0.81 | +4.6% | -0.4% to +9.6% | 0.029 | no overlap | not clear |
| 0 | stock | fa0 | -1.02 | -5.5% | -10.3% to -0.6% | 0.029 | no overlap | clear |
| 2048 | stock | gqa | +2.04 | +15.5% | +13.3% to +17.8% | 0.029 | no overlap | clear |
| 2048 | fa0 | gqa | +0.32 | +2.1% | +0.1% to +4.2% | 0.114 | overlap | not clear |
| 2048 | stock | fa0 | +1.72 | +13.1% | +12.4% to +13.8% | 0.029 | no overlap | clear |

CPU load of the whole machine just before each measured launch (percent): median 4, max 12. Launches with load above 30: none.
Flag check: launches whose reported depth or thread count did not match the request: none. flash_attn values seen: ['-1', '0']. build_commit seen: unknown.

### Every launch (warm-ups marked)

| seq | block | pos | warmup | cell | depth | start | repeats | median | load |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 1 | 0 | yes | stock | 2048 | 2026-12-06T19:53:29 | 11.6 | 11.55 | 8.0 |
| 2 | 1 | 1 |  | gqa | 2048 | 2026-12-06T19:54:06 | 15.1, 14.9, 13.6 | 14.89 | 12.0 |
| 3 | 1 | 2 |  | fa0 | 0 | 2026-12-06T19:54:58 | 16.4, 16.7, 16.7 | 16.69 | 3.0 |
| 4 | 1 | 3 |  | gqa | 0 | 2026-12-06T19:55:24 | 18.3, 18.2, 18.2 | 18.23 | 3.0 |
| 5 | 1 | 4 |  | stock | 0 | 2026-12-06T19:55:49 | 18.5, 18.4, 18.5 | 18.47 | 5.0 |
| 6 | 1 | 5 |  | fa0 | 2048 | 2026-12-06T19:56:13 | 14.8, 14.8, 14.8 | 14.80 | 2.0 |
| 7 | 1 | 6 |  | stock | 2048 | 2026-12-06T19:57:07 | 13.0, 13.1, 13.1 | 13.06 | 3.0 |
| 8 | 2 | 0 | yes | stock | 2048 | 2026-12-06T19:58:01 | 13.0 | 13.03 | 7.0 |
| 9 | 2 | 1 |  | fa0 | 2048 | 2026-12-06T19:58:35 | 14.8, 14.9, 14.8 | 14.85 | 7.0 |
| 10 | 2 | 2 |  | gqa | 2048 | 2026-12-06T19:59:28 | 15.3, 15.2, 15.3 | 15.30 | 1.0 |
| 11 | 2 | 3 |  | fa0 | 0 | 2026-12-06T20:00:18 | 18.0, 17.8, 17.9 | 17.92 | 3.0 |
| 12 | 2 | 4 |  | gqa | 0 | 2026-12-06T20:00:43 | 18.2, 18.2, 18.1 | 18.21 | 4.0 |
| 13 | 2 | 5 |  | stock | 0 | 2026-12-06T20:01:07 | 18.6, 18.6, 18.6 | 18.61 | 4.0 |
| 14 | 2 | 6 |  | stock | 2048 | 2026-12-06T20:01:31 | 13.1, 13.0, 13.2 | 13.13 | 5.0 |
| 15 | 3 | 0 | yes | stock | 2048 | 2026-12-06T20:02:25 | 13.2 | 13.16 | 3.0 |
| 16 | 3 | 1 |  | stock | 2048 | 2026-12-06T20:02:59 | 13.2, 13.2, 13.2 | 13.19 | 3.0 |
| 17 | 3 | 2 |  | fa0 | 0 | 2026-12-06T20:03:52 | 17.8, 17.8, 17.8 | 17.81 | 8.0 |
| 18 | 3 | 3 |  | gqa | 2048 | 2026-12-06T20:04:17 | 15.2, 15.2, 15.2 | 15.25 | 5.0 |
| 19 | 3 | 4 |  | fa0 | 2048 | 2026-12-06T20:05:07 | 15.0, 14.9, 14.9 | 14.89 | 3.0 |
| 20 | 3 | 5 |  | stock | 0 | 2026-12-06T20:06:00 | 18.5, 18.5, 18.5 | 18.49 | 4.0 |
| 21 | 3 | 6 |  | gqa | 0 | 2026-12-06T20:06:25 | 18.5, 18.6, 18.6 | 18.58 | 3.0 |
| 22 | 4 | 0 | yes | stock | 2048 | 2026-12-06T20:06:49 | 13.1 | 13.08 | 4.0 |
| 23 | 4 | 1 |  | stock | 2048 | 2026-12-06T20:07:23 | 13.2, 13.2, 13.2 | 13.19 | 4.0 |
| 24 | 4 | 2 |  | fa0 | 2048 | 2026-12-06T20:08:16 | 14.9, 14.9, 14.9 | 14.90 | 7.0 |
| 25 | 4 | 3 |  | gqa | 0 | 2026-12-06T20:09:10 | 18.4, 18.5, 18.3 | 18.42 | 0.0 |
| 26 | 4 | 4 |  | stock | 0 | 2026-12-06T20:09:34 | 18.7, 18.7, 18.8 | 18.69 | 5.0 |
| 27 | 4 | 5 |  | gqa | 2048 | 2026-12-06T20:09:58 | 15.3, 15.3, 15.3 | 15.29 | 7.0 |
| 28 | 4 | 6 |  | fa0 | 0 | 2026-12-06T20:10:47 | 17.8, 17.7, 17.8 | 17.78 | 4.0 |

Raw per launch data: results/raw/phase3_kernel_llama_launches.jsonl (filter on the run id above).
