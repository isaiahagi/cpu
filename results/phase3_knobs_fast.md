### Phase 3 speed A/B: knobs_fast (tokens per second, tg128)

**A short run with a wide spread, not a test of "no effect".** 4 launches per setting, empty chat only (the long-chat part of the specified `spec_knobs.json` was not run), run while other work was running on the PC (2 launches above 30 percent load, both poll0). No comparison is clear and the intervals are about -10% to +12%, so a change of up to about 10 percent in either direction is not excluded. Answers were not tested; these settings should not change the arithmetic (a reason, not a measurement).

Run id: knobs_fast20261207T001616. llama-bench, 3 repeats per launch, 4 blocks. Each block: one throwaway warm-up per distinct (program, model) at the deepest depth, then every (cell, depth) once in random order (seed 72). Per-launch value = median of the repeats.

| cell | depth | launches | mean | median | SD | min to max | ms per token |
|---|---|---|---|---|---|---|---|
| base | 0 | 4 | 59.73 | 60.20 | 3.32 | 55.3 to 63.3 | 16.74 |
| poll100 | 0 | 4 | 58.66 | 58.57 | 2.13 | 56.3 to 61.2 | 17.05 |
| poll0 | 0 | 4 | 61.62 | 62.77 | 2.92 | 57.3 to 63.6 | 16.23 |
| prio2 | 0 | 4 | 61.31 | 61.20 | 1.11 | 60.1 to 62.8 | 16.31 |
| pin-even | 0 | 4 | 61.41 | 61.31 | 1.27 | 60.3 to 62.8 | 16.28 |
| pin+prio2+poll100 | 0 | 4 | 60.85 | 61.99 | 2.81 | 56.7 to 62.8 | 16.43 |

### Comparisons (declared in the spec before the run)

| depth | base | test | mean diff | percent of base | 95 percent interval (percent of base) | Mann-Whitney p | ranges | verdict |
|---|---|---|---|---|---|---|---|---|
| 0 | base | poll100 | -1.07 | -1.8% | -10.2% to +6.6% | 0.686 | overlap | not clear |
| 0 | base | poll0 | +1.89 | +3.2% | -5.9% to +12.3% | 0.343 | overlap | not clear |
| 0 | base | prio2 | +1.58 | +2.6% | -5.8% to +11.1% | 0.486 | overlap | not clear |
| 0 | base | pin-even | +1.68 | +2.8% | -5.6% to +11.2% | 0.686 | overlap | not clear |
| 0 | base | pin+prio2+poll100 | +1.12 | +1.9% | -7.1% to +10.9% | 0.686 | overlap | not clear |

CPU load of the whole machine just before each measured launch (percent): median 8, max 40. Launches with load above 30: [14, 18].
Flag check: launches whose reported depth or thread count did not match the request: none. flash_attn values seen: ['-1']. build_commit seen: 2ed8d0971. GGML_FA_* switches in effect (per launch, as recorded): ['{}'].

### Every launch (warm-ups marked)

| seq | block | pos | warmup | cell | depth | start | repeats | median | load |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 1 | 0 | yes | base | 0 | 2026-12-07T00:16:17 | 62.3 | 62.26 | 12.0 |
| 2 | 1 | 1 |  | pin+prio2+poll100 | 0 | 2026-12-07T00:16:22 | 58.7, 62.8, 62.8 | 62.75 | 5.0 |
| 3 | 1 | 2 |  | poll0 | 0 | 2026-12-07T00:16:32 | 58.9, 63.3, 63.7 | 63.29 | 7.0 |
| 4 | 1 | 3 |  | prio2 | 0 | 2026-12-07T00:16:41 | 58.6, 61.0, 63.4 | 61.04 | 10.0 |
| 5 | 1 | 4 |  | poll100 | 0 | 2026-12-07T00:16:51 | 59.4, 58.8, 60.2 | 59.41 | 24.0 |
| 6 | 1 | 5 |  | pin-even | 0 | 2026-12-07T00:17:00 | 53.4, 60.4, 63.2 | 60.38 | 18.0 |
| 7 | 1 | 6 |  | base | 0 | 2026-12-07T00:17:10 | 60.0, 62.1, 57.8 | 59.98 | 5.0 |
| 8 | 2 | 0 | yes | base | 0 | 2026-12-07T00:17:20 | 62.6 | 62.57 | 7.0 |
| 9 | 2 | 1 |  | base | 0 | 2026-12-07T00:17:25 | 63.9, 58.0, 63.3 | 63.28 | 4.0 |
| 10 | 2 | 2 |  | prio2 | 0 | 2026-12-07T00:17:35 | 60.1, 56.8, 63.7 | 60.09 | 5.0 |
| 11 | 2 | 3 |  | pin+prio2+poll100 | 0 | 2026-12-07T00:17:44 | 59.9, 62.9, 62.3 | 62.34 | 7.0 |
| 12 | 2 | 4 |  | poll100 | 0 | 2026-12-07T00:17:54 | 56.0, 58.0, 57.7 | 57.74 | 8.0 |
| 13 | 2 | 5 |  | pin-even | 0 | 2026-12-07T00:18:04 | 62.2, 54.2, 63.7 | 62.24 | 5.0 |
| 14 | 2 | 6 |  | poll0 | 0 | 2026-12-07T00:18:13 | 56.9, 59.9, 57.3 | 57.33 | 40.0 |
| 15 | 3 | 0 | yes | base | 0 | 2026-12-07T00:18:23 | 59.6 | 59.58 | 14.0 |
| 16 | 3 | 1 |  | pin-even | 0 | 2026-12-07T00:18:28 | 62.8, 58.9, 63.4 | 62.75 | 5.0 |
| 17 | 3 | 2 |  | base | 0 | 2026-12-07T00:18:38 | 53.9, 55.3, 61.1 | 55.26 | 14.0 |
| 18 | 3 | 3 |  | poll0 | 0 | 2026-12-07T00:18:48 | 62.3, 63.9, 59.6 | 62.26 | 32.0 |
| 19 | 3 | 4 |  | pin+prio2+poll100 | 0 | 2026-12-07T00:18:57 | 53.8, 61.6, 63.9 | 61.63 | 1.0 |
| 20 | 3 | 5 |  | prio2 | 0 | 2026-12-07T00:19:07 | 60.2, 63.2, 62.8 | 62.76 | 13.0 |
| 21 | 3 | 6 |  | poll100 | 0 | 2026-12-07T00:19:16 | 59.0, 61.2, 63.3 | 61.22 | 22.0 |
| 22 | 4 | 0 | yes | base | 0 | 2026-12-07T00:19:26 | 63.1 | 63.10 | 6.0 |
| 23 | 4 | 1 |  | poll0 | 0 | 2026-12-07T00:19:31 | 63.4, 63.7, 63.6 | 63.61 | 13.0 |
| 24 | 4 | 2 |  | pin-even | 0 | 2026-12-07T00:19:40 | 59.6, 60.3, 60.9 | 60.29 | 9.0 |
| 25 | 4 | 3 |  | base | 0 | 2026-12-07T00:19:50 | 61.0, 56.4, 60.4 | 60.42 | 10.0 |
| 26 | 4 | 4 |  | prio2 | 0 | 2026-12-07T00:19:59 | 61.4, 60.4, 64.2 | 61.35 | 13.0 |
| 27 | 4 | 5 |  | poll100 | 0 | 2026-12-07T00:20:09 | 56.3, 53.2, 63.0 | 56.29 | 7.0 |
| 28 | 4 | 6 |  | pin+prio2+poll100 | 0 | 2026-12-07T00:20:19 | 54.1, 56.7, 62.8 | 56.69 | 4.0 |

Raw per launch data: results/raw/phase3_knobs_fast_launches.jsonl (filter on the run id above).
