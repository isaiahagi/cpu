### Phase 2 context test: base vs fa0 vs kvq8 (tokens per second, tg128)

Run id: ctx20261206T060020. SmallThinker-4B-A0.6B Q4_0, official llama.cpp b13024 llama-bench, 4 threads, tg128, 3 repeats per launch.
Each launch is a separate program run. Blocked design: 4 blocks, each block runs all 9 cells (3 depths x 3 settings) once in a fresh random order (seed 22), after one throwaway warm-up launch (depth 2048, base) that is not in the stats.
Per-launch value = median of the 3 repeats (chosen before seeing data). The table also shows the mean of the 3 repeats for comparison. Summary columns are over the 4 launch values.
Settings: base = default flags (flash attention auto, f16 KV cache); fa0 = -fa 0; kvq8 = -fa 1 -ctk q8_0 -ctv q8_0.
kvq8 caveat: this is a speed test only (made-up tokens, accuracy not tested). In b13024 the CPU flash attention path that splits the KV cache across threads is only used with f16 or f32 K and V, so kvq8 changes both the bytes read and the thread split.

| context | setting | launches | mean | median | SD | min to max | mean of repeat means | ms per token (from mean) | change vs base |
|---|---|---|---|---|---|---|---|---|---|
| 0 | base | 4 | 60.44 | 60.51 | 1.17 | 59.2 to 61.5 | 60.63 | 16.5 | - |
| 0 | fa0 | 4 | 56.03 | 55.94 | 1.26 | 54.8 to 57.4 | 56.32 | 17.8 | -7.3% |
| 0 | kvq8 | 4 | 56.20 | 56.67 | 2.88 | 52.8 to 58.7 | 57.53 | 17.8 | -7.0% |
| 2048 | base | 4 | 40.02 | 39.96 | 0.52 | 39.5 to 40.6 | 40.09 | 25.0 | - |
| 2048 | fa0 | 4 | 48.13 | 48.18 | 0.49 | 47.6 to 48.6 | 48.01 | 20.8 | +20.3% |
| 2048 | kvq8 | 4 | 39.73 | 39.65 | 0.33 | 39.4 to 40.2 | 39.47 | 25.2 | -0.7% |
| 8192 | base | 4 | 18.65 | 18.65 | 2.61 | 16.3 to 21.0 | 18.60 | 53.6 | - |
| 8192 | fa0 | 4 | 29.20 | 29.18 | 0.15 | 29.0 to 29.4 | 29.20 | 34.3 | +56.5% |
| 8192 | kvq8 | 4 | 18.81 | 18.80 | 0.26 | 18.5 to 19.1 | 18.74 | 53.2 | +0.9% |

### Comparisons (variant minus base, tokens per second, launch medians)

Primary comparison, declared in advance: fa0 vs base at depth 2048. All others are secondary.
Interval = Welch 95 percent interval of the difference of means. p = exact two-sided Mann-Whitney test (4 vs 4 launches, the smallest possible p is 0.029). The word clear is used only if the interval excludes zero AND the min to max ranges do not overlap.
With 4 vs 4 launches, effects under about 10 percent cannot be judged.

| role | context | variant | mean diff | percent of base | 95 percent interval (percent of base) | Mann-Whitney p | ranges | verdict |
|---|---|---|---|---|---|---|---|---|
| PRIMARY | 2048 | fa0 | +8.12 | +20.3% | +18.1% to +22.5% | 0.029 | no overlap | clear |
| secondary | 2048 | kvq8 | -0.28 | -0.7% | -2.7% to +1.3% | 0.343 | overlap | not clear |
| secondary | 8192 | fa0 | +10.54 | +56.5% | +34.3% to +78.8% | 0.029 | no overlap | clear |
| secondary | 8192 | kvq8 | +0.16 | +0.9% | -21.3% to +23.1% | 1.000 | overlap | not clear |
| secondary | 0 | fa0 | -4.40 | -7.3% | -10.8% to -3.8% | 0.029 | no overlap | clear |
| secondary | 0 | kvq8 | -4.24 | -7.0% | -14.2% to +0.1% | 0.029 | no overlap | not clear |

### Added time per token compared with depth 0 (same setting, calculated from means)

| setting | context | ms per token | added ms vs depth 0 |
|---|---|---|---|
| base | 2048 | 25.0 | +8.4 |
| base | 8192 | 53.6 | +37.1 |
| fa0 | 2048 | 20.8 | +2.9 |
| fa0 | 8192 | 34.3 | +16.4 |
| kvq8 | 2048 | 25.2 | +7.4 |
| kvq8 | 8192 | 53.2 | +35.4 |

### Flag check (what llama-bench reported for each launch)

Launches checked: 40 (including 4 warm-ups). Launches whose reported flags did not match the request: none. build_commit values seen: 2ed8d0971.

### Every launch (warm-ups marked)

| seq | block | pos | warmup | context | setting | start | end | repeats | median | mean |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 1 | 0 | yes | 2048 | base | 2026-12-06T06:00:20 | 2026-12-06T06:00:43 | 36.3, 38.7, 38.7 | 38.69 | 37.89 |
| 2 | 1 | 1 |  | 2048 | kvq8 | 2026-12-06T06:00:43 | 2026-12-06T06:01:14 | 36.7, 40.2, 40.2 | 40.17 | 39.03 |
| 3 | 1 | 2 |  | 8192 | base | 2026-12-06T06:01:14 | 2026-12-06T06:02:35 | 20.8, 20.9, 20.4 | 20.78 | 20.69 |
| 4 | 1 | 3 |  | 8192 | kvq8 | 2026-12-06T06:02:35 | 2026-12-06T06:05:58 | 19.1, 18.9, 19.2 | 19.14 | 19.10 |
| 5 | 1 | 4 |  | 0 | fa0 | 2026-12-06T06:05:58 | 2026-12-06T06:06:07 | 55.1, 53.4, 55.3 | 55.11 | 54.58 |
| 6 | 1 | 5 |  | 8192 | fa0 | 2026-12-06T06:06:07 | 2026-12-06T06:07:42 | 29.5, 29.2, 29.1 | 29.23 | 29.29 |
| 7 | 1 | 6 |  | 2048 | fa0 | 2026-12-06T06:07:42 | 2026-12-06T06:08:04 | 48.5, 47.6, 45.6 | 47.58 | 47.25 |
| 8 | 1 | 7 |  | 0 | base | 2026-12-06T06:08:04 | 2026-12-06T06:08:12 | 61.4, 59.1, 61.7 | 61.36 | 60.73 |
| 9 | 1 | 8 |  | 2048 | base | 2026-12-06T06:08:12 | 2026-12-06T06:08:34 | 40.3, 40.4, 40.3 | 40.31 | 40.32 |
| 10 | 1 | 9 |  | 0 | kvq8 | 2026-12-06T06:08:34 | 2026-12-06T06:08:42 | 54.3, 54.9, 59.7 | 54.90 | 56.30 |
| 11 | 2 | 0 | yes | 2048 | base | 2026-12-06T06:08:42 | 2026-12-06T06:09:04 | 40.0, 39.8, 39.6 | 39.77 | 39.81 |
| 12 | 2 | 1 |  | 8192 | base | 2026-12-06T06:09:04 | 2026-12-06T06:10:25 | 20.8, 21.0, 21.3 | 21.04 | 21.03 |
| 13 | 2 | 2 |  | 2048 | fa0 | 2026-12-06T06:10:25 | 2026-12-06T06:10:46 | 48.1, 48.8, 48.6 | 48.59 | 48.51 |
| 14 | 2 | 3 |  | 2048 | base | 2026-12-06T06:10:46 | 2026-12-06T06:11:08 | 39.5, 39.6, 40.0 | 39.61 | 39.72 |
| 15 | 2 | 4 |  | 8192 | kvq8 | 2026-12-06T06:11:08 | 2026-12-06T06:14:34 | 17.5, 18.5, 18.9 | 18.51 | 18.31 |
| 16 | 2 | 5 |  | 0 | base | 2026-12-06T06:14:34 | 2026-12-06T06:14:42 | 61.5, 58.9, 61.5 | 61.51 | 60.63 |
| 17 | 2 | 6 |  | 0 | kvq8 | 2026-12-06T06:14:42 | 2026-12-06T06:14:50 | 57.8, 58.4, 61.8 | 58.44 | 59.33 |
| 18 | 2 | 7 |  | 8192 | fa0 | 2026-12-06T06:14:50 | 2026-12-06T06:16:25 | 29.4, 29.3, 29.8 | 29.38 | 29.50 |
| 19 | 2 | 8 |  | 0 | fa0 | 2026-12-06T06:16:25 | 2026-12-06T06:16:34 | 53.1, 54.8, 55.0 | 54.82 | 54.33 |
| 20 | 2 | 9 |  | 2048 | kvq8 | 2026-12-06T06:16:34 | 2026-12-06T06:17:03 | 39.8, 39.8, 39.6 | 39.78 | 39.74 |
| 21 | 3 | 0 | yes | 2048 | base | 2026-12-06T06:17:03 | 2026-12-06T06:17:24 | 38.7, 39.0, 40.4 | 38.98 | 39.36 |
| 22 | 3 | 1 |  | 2048 | base | 2026-12-06T06:17:24 | 2026-12-06T06:17:45 | 40.6, 41.2, 40.5 | 40.61 | 40.79 |
| 23 | 3 | 2 |  | 0 | fa0 | 2026-12-06T06:17:45 | 2026-12-06T06:17:54 | 56.4, 56.8, 61.0 | 56.77 | 58.06 |
| 24 | 3 | 3 |  | 0 | kvq8 | 2026-12-06T06:17:54 | 2026-12-06T06:18:02 | 58.7, 58.6, 62.5 | 58.69 | 59.95 |
| 25 | 3 | 4 |  | 8192 | fa0 | 2026-12-06T06:18:02 | 2026-12-06T06:19:38 | 29.0, 29.5, 27.8 | 29.05 | 28.79 |
| 26 | 3 | 5 |  | 2048 | fa0 | 2026-12-06T06:19:38 | 2026-12-06T06:19:59 | 48.6, 48.5, 48.2 | 48.49 | 48.41 |
| 27 | 3 | 6 |  | 0 | base | 2026-12-06T06:19:59 | 2026-12-06T06:20:07 | 59.7, 59.6, 62.1 | 59.67 | 60.46 |
| 28 | 3 | 7 |  | 2048 | kvq8 | 2026-12-06T06:20:07 | 2026-12-06T06:20:37 | 40.0, 39.1, 39.4 | 39.45 | 39.50 |
| 29 | 3 | 8 |  | 8192 | base | 2026-12-06T06:20:37 | 2026-12-06T06:22:03 | 15.9, 16.3, 16.3 | 16.25 | 16.14 |
| 30 | 3 | 9 |  | 8192 | kvq8 | 2026-12-06T06:22:03 | 2026-12-06T06:25:26 | 18.6, 19.0, 18.9 | 18.85 | 18.81 |
| 31 | 4 | 0 | yes | 2048 | base | 2026-12-06T06:25:26 | 2026-12-06T06:25:47 | 39.4, 39.7, 40.2 | 39.68 | 39.75 |
| 32 | 4 | 1 |  | 2048 | base | 2026-12-06T06:25:47 | 2026-12-06T06:26:09 | 39.5, 40.2, 38.9 | 39.54 | 39.55 |
| 33 | 4 | 2 |  | 2048 | kvq8 | 2026-12-06T06:26:09 | 2026-12-06T06:26:38 | 39.5, 39.5, 39.9 | 39.52 | 39.61 |
| 34 | 4 | 3 |  | 0 | kvq8 | 2026-12-06T06:26:38 | 2026-12-06T06:26:47 | 52.8, 52.0, 58.8 | 52.75 | 54.54 |
| 35 | 4 | 4 |  | 8192 | kvq8 | 2026-12-06T06:26:47 | 2026-12-06T06:30:09 | 18.7, 18.8, 18.8 | 18.76 | 18.74 |
| 36 | 4 | 5 |  | 0 | base | 2026-12-06T06:30:09 | 2026-12-06T06:30:18 | 58.8, 59.2, 64.2 | 59.21 | 60.71 |
| 37 | 4 | 6 |  | 8192 | fa0 | 2026-12-06T06:30:18 | 2026-12-06T06:31:53 | 29.1, 29.6, 29.0 | 29.12 | 29.22 |
| 38 | 4 | 7 |  | 0 | fa0 | 2026-12-06T06:31:53 | 2026-12-06T06:32:02 | 56.6, 57.4, 61.0 | 57.42 | 58.32 |
| 39 | 4 | 8 |  | 8192 | base | 2026-12-06T06:32:02 | 2026-12-06T06:33:28 | 16.4, 16.7, 16.5 | 16.53 | 16.52 |
| 40 | 4 | 9 |  | 2048 | fa0 | 2026-12-06T06:33:28 | 2026-12-06T06:33:50 | 47.8, 48.0, 47.9 | 47.87 | 47.87 |

Raw per launch data: results/raw/phase2_ctx_launches.jsonl (filter on the run_id above).
