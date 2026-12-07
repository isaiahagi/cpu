### Phase 3 speed A/B: survey_big (tokens per second, tg64)

Run id: survey_big20261206T220734. llama-bench, 2 repeats per launch, 3 blocks. Each block: one throwaway warm-up per distinct (program, model) at the deepest depth, then every (cell, depth) once in random order (seed 41). Per-launch value = median of the repeats.

| cell | depth | launches | mean | median | SD | min to max | ms per token |
|---|---|---|---|---|---|---|---|
| Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002 | 0 | 3 | 8.10 | 7.32 | 1.72 | 6.9 to 10.1 | 123.40 |
| Inkling-2-Mini-UD-IQ2_XXS | 0 | 3 | 9.01 | 9.07 | 0.19 | 8.8 to 9.2 | 110.96 |
| Ternary-Bonsai-2.5-27B-Q2_0 | 0 | 3 | 3.84 | 3.86 | 0.13 | 3.7 to 4.0 | 260.23 |

### Comparisons (declared in the spec before the run)

| depth | base | test | mean diff | percent of base | 95 percent interval (percent of base) | Mann-Whitney p | ranges | verdict |
|---|---|---|---|---|---|---|---|---|

CPU load of the whole machine just before each measured launch (percent): median 5, max 66. Launches with load above 30: [16, 17].
Flag check: launches whose reported depth or thread count did not match the request: none. flash_attn values seen: ['-1']. build_commit seen: 2ed8d0971. GGML_FA_* switches in effect (per launch, as recorded): ['{}'].

### Every launch (warm-ups marked)

| seq | block | pos | warmup | cell | depth | start | repeats | median | load |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 1 | 0 | yes | Inkling-2-Mini-UD-IQ2_XXS | 0 | 2026-12-06T22:07:36 | 9.0 | 8.99 | 6.0 |
| 2 | 1 | 0 | yes | Ternary-Bonsai-2.5-27B-Q2_0 | 0 | 2026-12-06T22:07:52 | 3.9 | 3.94 | 2.0 |
| 3 | 1 | 0 | yes | Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002 | 0 | 2026-12-06T22:08:19 | 8.7 | 8.74 | 1.0 |
| 4 | 1 | 1 |  | Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002 | 0 | 2026-12-06T22:08:38 | 4.4, 10.2 | 7.32 | 1.0 |
| 5 | 1 | 2 |  | Ternary-Bonsai-2.5-27B-Q2_0 | 0 | 2026-12-06T22:09:09 | 4.0, 4.0 | 3.97 | 4.0 |
| 6 | 1 | 3 |  | Inkling-2-Mini-UD-IQ2_XXS | 0 | 2026-12-06T22:09:52 | 9.0, 9.4 | 9.17 | 4.0 |
| 7 | 2 | 0 | yes | Inkling-2-Mini-UD-IQ2_XXS | 0 | 2026-12-06T22:10:16 | 9.0 | 9.01 | 8.0 |
| 8 | 2 | 0 | yes | Ternary-Bonsai-2.5-27B-Q2_0 | 0 | 2026-12-06T22:10:26 | 4.0 | 3.96 | 1.0 |
| 9 | 2 | 0 | yes | Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002 | 0 | 2026-12-06T22:10:53 | 9.5 | 9.49 | 6.0 |
| 10 | 2 | 1 |  | Inkling-2-Mini-UD-IQ2_XXS | 0 | 2026-12-06T22:11:11 | 8.9, 9.3 | 9.07 | 1.0 |
| 11 | 2 | 2 |  | Ternary-Bonsai-2.5-27B-Q2_0 | 0 | 2026-12-06T22:11:35 | 3.8, 3.9 | 3.86 | 6.0 |
| 12 | 2 | 3 |  | Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002 | 0 | 2026-12-06T22:12:19 | 9.3, 10.9 | 10.07 | 5.0 |
| 13 | 3 | 0 | yes | Inkling-2-Mini-UD-IQ2_XXS | 0 | 2026-12-06T22:12:43 | 9.0 | 9.01 | 2.0 |
| 14 | 3 | 0 | yes | Ternary-Bonsai-2.5-27B-Q2_0 | 0 | 2026-12-06T22:13:00 | 2.8 | 2.85 | 10.0 |
| 15 | 3 | 0 | yes | Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002 | 0 | 2026-12-06T22:13:33 | 8.2 | 8.24 | 5.0 |
| 16 | 3 | 1 |  | Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002 | 0 | 2026-12-06T22:13:53 | 4.1, 9.7 | 6.92 | 59.0 |
| 17 | 3 | 2 |  | Ternary-Bonsai-2.5-27B-Q2_0 | 0 | 2026-12-06T22:14:26 | 3.7, 3.7 | 3.71 | 66.0 |
| 18 | 3 | 3 |  | Inkling-2-Mini-UD-IQ2_XXS | 0 | 2026-12-06T22:15:12 | 8.5, 9.1 | 8.80 | 13.0 |

Raw per launch data: results/raw/phase3_survey_big_launches.jsonl (filter on the run id above).
