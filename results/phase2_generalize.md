### Phase 2 generalization: flash attention off (-fa 0) vs default at depth 2048 (tokens per second, tg128)

Run id: gen20261206T065318. Official llama.cpp b13024 llama-bench, 3 repeats per launch. 3 blocks; each block has one throwaway warm-up per model, then all 4 cells (2 models x 2 settings) in random order (seed 24). Per-launch value = median of the 3 repeats.
Base = default flags (flash attention auto, f16 KV cache). Only 3 vs 3 launches, so effects under about 10 percent cannot be judged and the smallest possible exact p is 0.1.

| model | threads | setting | launches | mean | median | SD | min to max | mean of repeat means | ms per token | change vs base |
|---|---|---|---|---|---|---|---|---|---|---|
| llama3.2-3b-q4km | 5 | base | 3 | 13.15 | 13.14 | 0.13 | 13.0 to 13.3 | 13.09 | 76.1 | - |
| llama3.2-3b-q4km | 5 | fa0 | 3 | 14.50 | 14.49 | 0.06 | 14.4 to 14.6 | 14.49 | 69.0 | +10.3% |
| qwen3.5-2b-q4km | 4 | base | 3 | 23.34 | 23.28 | 0.17 | 23.2 to 23.5 | 23.03 | 42.9 | - |
| qwen3.5-2b-q4km | 4 | fa0 | 3 | 24.25 | 24.20 | 0.27 | 24.0 to 24.5 | 24.05 | 41.2 | +3.9% |

### fa0 minus base

| model | mean diff | percent of base | 95 percent interval (percent of base) | Mann-Whitney p | ranges | verdict |
|---|---|---|---|---|---|---|
| llama3.2-3b-q4km | +1.35 | +10.3% | +8.2% to +12.3% | 0.100 | no overlap | clear |
| qwen3.5-2b-q4km | +0.91 | +3.9% | +1.6% to +6.2% | 0.100 | no overlap | clear |

Flag check: launches whose reported flash_attn, depth, threads or KV type did not match the request: none. build_commit seen: 2ed8d0971.

### Every launch (warm-ups marked)

| seq | block | pos | warmup | model | setting | start | end | repeats | median | mean |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 1 | 0 | yes | llama3.2-3b-q4km | base | 2026-12-06T06:53:18 | 2026-12-06T06:54:13 | 11.5, 12.8, 13.0 | 12.77 | 12.44 |
| 2 | 1 | 0 | yes | qwen3.5-2b-q4km | base | 2026-12-06T06:54:13 | 2026-12-06T06:54:42 | 23.5, 23.3, 23.7 | 23.49 | 23.48 |
| 3 | 1 | 1 |  | llama3.2-3b-q4km | fa0 | 2026-12-06T06:54:42 | 2026-12-06T06:55:32 | 14.5, 14.5, 14.5 | 14.49 | 14.48 |
| 4 | 1 | 2 |  | llama3.2-3b-q4km | base | 2026-12-06T06:55:32 | 2026-12-06T06:56:23 | 12.9, 13.3, 13.3 | 13.28 | 13.15 |
| 5 | 1 | 3 |  | qwen3.5-2b-q4km | base | 2026-12-06T06:56:23 | 2026-12-06T06:56:51 | 23.6, 23.5, 20.9 | 23.52 | 22.66 |
| 6 | 1 | 4 |  | qwen3.5-2b-q4km | fa0 | 2026-12-06T06:56:51 | 2026-12-06T06:57:20 | 24.4, 23.6, 24.2 | 24.20 | 24.06 |
| 7 | 2 | 0 | yes | llama3.2-3b-q4km | base | 2026-12-06T06:57:20 | 2026-12-06T06:58:10 | 13.1, 13.1, 13.2 | 13.15 | 13.14 |
| 8 | 2 | 0 | yes | qwen3.5-2b-q4km | base | 2026-12-06T06:58:10 | 2026-12-06T06:58:39 | 23.4, 23.1, 23.1 | 23.11 | 23.19 |
| 9 | 2 | 1 |  | qwen3.5-2b-q4km | fa0 | 2026-12-06T06:58:39 | 2026-12-06T06:59:06 | 24.6, 24.5, 24.5 | 24.54 | 24.53 |
| 10 | 2 | 2 |  | qwen3.5-2b-q4km | base | 2026-12-06T06:59:06 | 2026-12-06T06:59:35 | 23.3, 23.3, 23.1 | 23.28 | 23.24 |
| 11 | 2 | 3 |  | llama3.2-3b-q4km | base | 2026-12-06T06:59:35 | 2026-12-06T07:00:25 | 13.0, 13.2, 13.1 | 13.14 | 13.09 |
| 12 | 2 | 4 |  | llama3.2-3b-q4km | fa0 | 2026-12-06T07:00:25 | 2026-12-06T07:01:15 | 14.6, 14.4, 14.6 | 14.56 | 14.53 |
| 13 | 3 | 0 | yes | llama3.2-3b-q4km | base | 2026-12-06T07:01:15 | 2026-12-06T07:02:05 | 13.1, 13.0, 13.1 | 13.12 | 13.10 |
| 14 | 3 | 0 | yes | qwen3.5-2b-q4km | base | 2026-12-06T07:02:05 | 2026-12-06T07:02:34 | 23.1, 23.3, 23.3 | 23.28 | 23.24 |
| 15 | 3 | 1 |  | qwen3.5-2b-q4km | fa0 | 2026-12-06T07:02:34 | 2026-12-06T07:03:02 | 24.0, 24.3, 22.4 | 24.01 | 23.56 |
| 16 | 3 | 2 |  | llama3.2-3b-q4km | base | 2026-12-06T07:03:02 | 2026-12-06T07:03:53 | 13.1, 13.0, 12.9 | 13.02 | 13.02 |
| 17 | 3 | 3 |  | qwen3.5-2b-q4km | base | 2026-12-06T07:03:53 | 2026-12-06T07:04:21 | 23.2, 23.3, 23.2 | 23.20 | 23.21 |
| 18 | 3 | 4 |  | llama3.2-3b-q4km | fa0 | 2026-12-06T07:04:21 | 2026-12-06T07:05:11 | 14.4, 14.5, 14.4 | 14.45 | 14.46 |

Raw per launch data: results/raw/phase2_generalize_launches.jsonl (filter on the run_id above).
