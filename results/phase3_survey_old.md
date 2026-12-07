### Phase 3 speed A/B: survey_old (tokens per second, tg128)

Run id: survey_old20261206T222600. llama-bench, 3 repeats per launch, 3 blocks. Each block: one throwaway warm-up per distinct (program, model) at the deepest depth, then every (cell, depth) once in random order (seed 41). Per-launch value = median of the repeats.

| cell | depth | launches | mean | median | SD | min to max | ms per token |
|---|---|---|---|---|---|---|---|
| SmallThinker-4B-A0.6B-Instruct.Q4_0 | 0 | 3 | 62.78 | 63.08 | 1.09 | 61.6 to 63.7 | 15.93 |
| Ternary-Bonsai-2-2B-Q2_0 | 0 | 3 | 48.27 | 48.49 | 1.59 | 46.6 to 49.7 | 20.72 |
| bitnet-b1.58-2B-4T-TQ2_0 | 0 | 3 | 39.18 | 39.00 | 0.45 | 38.9 to 39.7 | 25.52 |
| Qwen3.5-2B-Q4_K_M | 0 | 3 | 24.87 | 25.22 | 0.75 | 24.0 to 25.4 | 40.20 |
| Ternary-Bonsai-2-4B-Q2_0 | 0 | 3 | 21.18 | 21.37 | 0.34 | 20.8 to 21.4 | 47.22 |
| Llama-3.2-3B-Instruct-Q4_K_M | 0 | 3 | 17.72 | 17.68 | 0.19 | 17.5 to 17.9 | 56.44 |
| Qwen3-4B-Instruct-Q4_K_M | 0 | 3 | 13.48 | 13.52 | 0.09 | 13.4 to 13.5 | 74.20 |
| Qwen3.5-4B-Q4_K_M | 0 | 3 | 10.58 | 10.64 | 0.14 | 10.4 to 10.7 | 94.53 |

### Comparisons (declared in the spec before the run)

| depth | base | test | mean diff | percent of base | 95 percent interval (percent of base) | Mann-Whitney p | ranges | verdict |
|---|---|---|---|---|---|---|---|---|

CPU load of the whole machine just before each measured launch (percent): median 4, max 30. Launches with load above 30: none.
Flag check: launches whose reported depth or thread count did not match the request: none. flash_attn values seen: ['-1']. build_commit seen: 2ed8d0971. GGML_FA_* switches in effect (per launch, as recorded): ['{}'].

### Every launch (warm-ups marked)

| seq | block | pos | warmup | cell | depth | start | repeats | median | load |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 1 | 0 | yes | Llama-3.2-3B-Instruct-Q4_K_M | 0 | 2026-12-06T22:26:01 | 17.4 | 17.40 | 8.0 |
| 2 | 1 | 0 | yes | Qwen3-4B-Instruct-Q4_K_M | 0 | 2026-12-06T22:26:13 | 12.9 | 12.91 | 2.0 |
| 3 | 1 | 0 | yes | Qwen3.5-2B-Q4_K_M | 0 | 2026-12-06T22:26:29 | 23.2 | 23.19 | 15.0 |
| 4 | 1 | 0 | yes | Qwen3.5-4B-Q4_K_M | 0 | 2026-12-06T22:26:38 | 10.4 | 10.36 | 62.0 |
| 5 | 1 | 0 | yes | SmallThinker-4B-A0.6B-Instruct.Q4_0 | 0 | 2026-12-06T22:26:58 | 58.1 | 58.07 | 12.0 |
| 6 | 1 | 0 | yes | Ternary-Bonsai-2-2B-Q2_0 | 0 | 2026-12-06T22:27:05 | 45.6 | 45.59 | 1.0 |
| 7 | 1 | 0 | yes | Ternary-Bonsai-2-4B-Q2_0 | 0 | 2026-12-06T22:27:10 | 18.9 | 18.85 | 7.0 |
| 8 | 1 | 0 | yes | bitnet-b1.58-2B-4T-TQ2_0 | 0 | 2026-12-06T22:27:20 | 37.7 | 37.69 | 18.0 |
| 9 | 1 | 1 |  | SmallThinker-4B-A0.6B-Instruct.Q4_0 | 0 | 2026-12-06T22:27:26 | 61.9, 61.6, 60.8 | 61.58 | 4.0 |
| 10 | 1 | 2 |  | Ternary-Bonsai-2-4B-Q2_0 | 0 | 2026-12-06T22:27:36 | 18.8, 20.8, 20.8 | 20.79 | 5.0 |
| 11 | 1 | 3 |  | Qwen3.5-4B-Q4_K_M | 0 | 2026-12-06T22:27:57 | 10.6, 10.6, 10.7 | 10.64 | 3.0 |
| 12 | 1 | 4 |  | Qwen3.5-2B-Q4_K_M | 0 | 2026-12-06T22:28:41 | 25.2, 25.8, 25.4 | 25.39 | 5.0 |
| 13 | 1 | 5 |  | Llama-3.2-3B-Instruct-Q4_K_M | 0 | 2026-12-06T22:28:59 | 17.6, 17.7, 17.7 | 17.68 | 4.0 |
| 14 | 1 | 6 |  | Ternary-Bonsai-2-2B-Q2_0 | 0 | 2026-12-06T22:29:26 | 48.1, 50.1, 49.7 | 49.73 | 3.0 |
| 15 | 1 | 7 |  | bitnet-b1.58-2B-4T-TQ2_0 | 0 | 2026-12-06T22:29:36 | 38.8, 40.0, 39.7 | 39.70 | 3.0 |
| 16 | 1 | 8 |  | Qwen3-4B-Instruct-Q4_K_M | 0 | 2026-12-06T22:29:48 | 13.5, 13.5, 13.6 | 13.54 | 11.0 |
| 17 | 2 | 0 | yes | Llama-3.2-3B-Instruct-Q4_K_M | 0 | 2026-12-06T22:30:22 | 17.8 | 17.84 | 4.0 |
| 18 | 2 | 0 | yes | Qwen3-4B-Instruct-Q4_K_M | 0 | 2026-12-06T22:30:32 | 13.8 | 13.80 | 3.0 |
| 19 | 2 | 0 | yes | Qwen3.5-2B-Q4_K_M | 0 | 2026-12-06T22:30:45 | 25.2 | 25.23 | 5.0 |
| 20 | 2 | 0 | yes | Qwen3.5-4B-Q4_K_M | 0 | 2026-12-06T22:30:53 | 10.3 | 10.30 | 2.0 |
| 21 | 2 | 0 | yes | SmallThinker-4B-A0.6B-Instruct.Q4_0 | 0 | 2026-12-06T22:31:13 | 62.7 | 62.68 | 11.0 |
| 22 | 2 | 0 | yes | Ternary-Bonsai-2-2B-Q2_0 | 0 | 2026-12-06T22:31:20 | 47.1 | 47.12 | 8.0 |
| 23 | 2 | 0 | yes | Ternary-Bonsai-2-4B-Q2_0 | 0 | 2026-12-06T22:31:25 | 21.0 | 21.03 | 4.0 |
| 24 | 2 | 0 | yes | bitnet-b1.58-2B-4T-TQ2_0 | 0 | 2026-12-06T22:31:34 | 39.4 | 39.42 | 4.0 |
| 25 | 2 | 1 |  | Ternary-Bonsai-2-2B-Q2_0 | 0 | 2026-12-06T22:31:40 | 45.0, 48.7, 48.5 | 48.49 | 2.0 |
| 26 | 2 | 2 |  | bitnet-b1.58-2B-4T-TQ2_0 | 0 | 2026-12-06T22:31:50 | 37.6, 39.2, 38.9 | 38.85 | 2.0 |
| 27 | 2 | 3 |  | Qwen3-4B-Instruct-Q4_K_M | 0 | 2026-12-06T22:32:02 | 13.3, 13.5, 13.5 | 13.52 | 4.0 |
| 28 | 2 | 4 |  | SmallThinker-4B-A0.6B-Instruct.Q4_0 | 0 | 2026-12-06T22:32:36 | 63.7, 63.3, 63.7 | 63.69 | 4.0 |
| 29 | 2 | 5 |  | Qwen3.5-4B-Q4_K_M | 0 | 2026-12-06T22:32:54 | 10.7, 10.7, 10.6 | 10.67 | 8.0 |
| 30 | 2 | 6 |  | Llama-3.2-3B-Instruct-Q4_K_M | 0 | 2026-12-06T22:33:37 | 17.9, 18.1, 17.0 | 17.92 | 1.0 |
| 31 | 2 | 7 |  | Qwen3.5-2B-Q4_K_M | 0 | 2026-12-06T22:34:03 | 24.0, 22.6, 24.2 | 24.01 | 2.0 |
| 32 | 2 | 8 |  | Ternary-Bonsai-2-4B-Q2_0 | 0 | 2026-12-06T22:34:23 | 21.1, 21.4, 21.5 | 21.37 | 3.0 |
| 33 | 3 | 0 | yes | Llama-3.2-3B-Instruct-Q4_K_M | 0 | 2026-12-06T22:34:44 | 17.9 | 17.89 | 4.0 |
| 34 | 3 | 0 | yes | Qwen3-4B-Instruct-Q4_K_M | 0 | 2026-12-06T22:34:55 | 13.1 | 13.14 | 2.0 |
| 35 | 3 | 0 | yes | Qwen3.5-2B-Q4_K_M | 0 | 2026-12-06T22:35:10 | 25.6 | 25.57 | 6.0 |
| 36 | 3 | 0 | yes | Qwen3.5-4B-Q4_K_M | 0 | 2026-12-06T22:35:18 | 10.7 | 10.67 | 3.0 |
| 37 | 3 | 0 | yes | SmallThinker-4B-A0.6B-Instruct.Q4_0 | 0 | 2026-12-06T22:35:37 | 62.6 | 62.57 | 1.0 |
| 38 | 3 | 0 | yes | Ternary-Bonsai-2-2B-Q2_0 | 0 | 2026-12-06T22:35:45 | 45.8 | 45.80 | 2.0 |
| 39 | 3 | 0 | yes | Ternary-Bonsai-2-4B-Q2_0 | 0 | 2026-12-06T22:35:50 | 20.5 | 20.53 | 9.0 |
| 40 | 3 | 0 | yes | bitnet-b1.58-2B-4T-TQ2_0 | 0 | 2026-12-06T22:35:59 | 38.8 | 38.83 | 9.0 |
| 41 | 3 | 1 |  | Ternary-Bonsai-2-4B-Q2_0 | 0 | 2026-12-06T22:36:05 | 20.3, 21.4, 21.4 | 21.38 | 30.0 |
| 42 | 3 | 2 |  | SmallThinker-4B-A0.6B-Instruct.Q4_0 | 0 | 2026-12-06T22:36:25 | 63.1, 59.6, 63.1 | 63.08 | 4.0 |
| 43 | 3 | 3 |  | Qwen3.5-2B-Q4_K_M | 0 | 2026-12-06T22:36:35 | 25.1, 25.6, 25.2 | 25.22 | 7.0 |
| 44 | 3 | 4 |  | Llama-3.2-3B-Instruct-Q4_K_M | 0 | 2026-12-06T22:36:53 | 17.5, 17.6, 17.4 | 17.55 | 6.0 |
| 45 | 3 | 5 |  | bitnet-b1.58-2B-4T-TQ2_0 | 0 | 2026-12-06T22:37:20 | 38.1, 39.0, 39.4 | 39.00 | 6.0 |
| 46 | 3 | 6 |  | Qwen3-4B-Instruct-Q4_K_M | 0 | 2026-12-06T22:37:32 | 13.5, 13.4, 12.9 | 13.37 | 8.0 |
| 47 | 3 | 7 |  | Ternary-Bonsai-2-2B-Q2_0 | 0 | 2026-12-06T22:38:07 | 46.6, 48.2, 45.8 | 46.57 | 7.0 |
| 48 | 3 | 8 |  | Qwen3.5-4B-Q4_K_M | 0 | 2026-12-06T22:38:17 | 10.4, 10.6, 10.4 | 10.42 | 1.0 |

Raw per launch data: results/raw/phase3_survey_old_launches.jsonl (filter on the run id above).
