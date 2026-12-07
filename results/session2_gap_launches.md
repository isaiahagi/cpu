### session2: llama-bench speed against real-text speed, SmallThinker-4B-A0.6B Q4_0, official b13024, 4 threads [added for this package: 3 of the 9 cells, pr_bench_d0, pr_cli_greedy and pr_cli_sample, use the patched build (pruned-head patch) and the pruned file st-prune2-65536.gguf; the other 6 use the official build and the original file]

Run id gap20261207T013106. 5 blocks, random order inside each block (seed 2026120701), warm-up launches not counted. Values are generated tokens per second (llama-bench: median of 3 repeats of 128 tokens; llama-completion: eval rate of one 256-token answer; server: median of 3 answers of 256 tokens after a warm-up request).

| cell | launches | mean | median | SD | min to max | ms per token |
|---|---|---|---|---|---|---|
| bench_d0 | 5 | 62.00 | 63.32 | 2.61 | 58.9 to 64.4 | 16.13 |
| bench_d128 | 5 | 61.36 | 61.28 | 0.85 | 60.1 to 62.3 | 16.30 |
| cli_greedy | 5 | 60.33 | 60.10 | 0.56 | 59.8 to 61.0 | 16.58 |
| cli_sample | 5 | 60.41 | 60.62 | 0.68 | 59.7 to 61.2 | 16.55 |
| cli_nommap | 5 | 60.88 | 60.94 | 0.64 | 59.9 to 61.6 | 16.43 |
| server_warm | 5 | 59.43 | 59.94 | 1.47 | 56.9 to 60.6 | 16.83 |
| pr_bench_d0 | 5 | 75.65 | 76.26 | 1.46 | 74.1 to 77.5 | 13.22 |
| pr_cli_greedy | 5 | 70.05 | 70.86 | 2.64 | 65.4 to 71.7 | 14.28 |
| pr_cli_sample | 5 | 71.28 | 70.52 | 1.18 | 70.3 to 72.7 | 14.03 |

Sampling time per token in the llama-completion cells (ms): cli_greedy: 0.270, cli_sample: 0.269, cli_nommap: 0.264, pr_cli_greedy: 0.279, pr_cli_sample: 0.276
End-to-end rate (eval + sampling) per cell: cli_greedy: 59.36, cli_sample: 59.44, cli_nommap: 59.92, pr_cli_greedy: 68.70, pr_cli_sample: 69.90

### Comparisons (declared before the run)

| base | test | mean diff | percent of base | 95% interval (percent) | Mann-Whitney p | ranges overlap | verdict |
|---|---|---|---|---|---|---|---|
| bench_d0 | cli_greedy | -1.68 | -2.7% | -7.9 to +2.5 | 0.6905 | yes | not clear |
| bench_d128 | cli_greedy | -1.04 | -1.7% | -3.4 to +0.1 | 0.0317 | yes | not clear |
| cli_greedy | cli_sample | +0.08 | +0.1% | -1.4 to +1.7 | 1.0000 | yes | not clear |
| cli_greedy | cli_nommap | +0.55 | +0.9% | -0.5 to +2.4 | 0.2222 | yes | not clear |
| cli_greedy | server_warm | -0.89 | -1.5% | -4.5 to +1.5 | 0.4206 | yes | not clear |
| bench_d0 | bench_d128 | -0.64 | -1.0% | -6.2 to +4.1 | 0.6905 | yes | not clear |
| bench_d0 | pr_bench_d0 | +13.65 | +22.0% | +16.8 to +27.2 | 0.0079 | no | clear |
| cli_greedy | pr_cli_greedy | +9.72 | +16.1% | +10.7 to +21.5 | 0.0079 | no | clear |
| cli_sample | pr_cli_sample | +10.87 | +18.0% | +15.6 to +20.4 | 0.0079 | no | clear |
| pr_bench_d0 | pr_cli_greedy | -5.61 | -7.4% | -11.7 to -3.1 | 0.0079 | no | clear |

Machine load before each measured launch: median 6 percent, max 41. Launches above 30: [6].

### Every launch

| seq | block | pos | warm-up | cell | start | value | load |
|---|---|---|---|---|---|---|---|
| 0 | 0 | -1 | yes | bench_d0 | 2026-12-07T01:31:07 | 59.01 | 2.0 |
| 1 | 0 | -1 | yes | cli_greedy | 2026-12-07T01:31:13 | 61.07 | 6.0 |
| 2 | 0 | -1 | yes | server_warm | 2026-12-07T01:31:21 | 58.82 | 8.0 |
| 3 | 0 | -1 | yes | pr_bench_d0 | 2026-12-07T01:31:39 | 71.36 | 24.0 |
| 4 | 0 | -1 | yes | pr_cli_greedy | 2026-12-07T01:31:44 | 67.58 | 7.0 |
| 5 | 0 | 0 |  | bench_d0 | 2026-12-07T01:31:52 | 59.42 | 6.0 |
| 6 | 0 | 1 |  | cli_greedy | 2026-12-07T01:32:02 | 59.89 | 41.0 |
| 7 | 0 | 2 |  | cli_nommap | 2026-12-07T01:32:10 | 61.23 | 30.0 |
| 8 | 0 | 3 |  | pr_bench_d0 | 2026-12-07T01:32:17 | 76.26 | 20.0 |
| 9 | 0 | 4 |  | server_warm | 2026-12-07T01:32:26 | 60.22 | 14.0 |
| 10 | 0 | 5 |  | pr_cli_sample | 2026-12-07T01:32:44 | 70.44 | 6.0 |
| 11 | 0 | 6 |  | pr_cli_greedy | 2026-12-07T01:32:52 | 71.68 | 8.0 |
| 12 | 0 | 7 |  | cli_sample | 2026-12-07T01:32:59 | 60.62 | 7.0 |
| 13 | 0 | 8 |  | bench_d128 | 2026-12-07T01:33:07 | 61.28 | 6.0 |
| 14 | 1 | -1 | yes | bench_d0 | 2026-12-07T01:33:17 | 61.61 | 10.0 |
| 15 | 1 | -1 | yes | cli_greedy | 2026-12-07T01:33:22 | 59.75 | 25.0 |
| 16 | 1 | -1 | yes | server_warm | 2026-12-07T01:33:30 | 58.95 | 8.0 |
| 17 | 1 | -1 | yes | pr_bench_d0 | 2026-12-07T01:33:49 | 74.50 | 3.0 |
| 18 | 1 | -1 | yes | pr_cli_greedy | 2026-12-07T01:33:54 | 70.51 | 2.0 |
| 19 | 1 | 0 |  | cli_sample | 2026-12-07T01:34:01 | 60.85 | 9.0 |
| 20 | 1 | 1 |  | pr_bench_d0 | 2026-12-07T01:34:09 | 74.14 | 27.0 |
| 21 | 1 | 2 |  | bench_d0 | 2026-12-07T01:34:18 | 58.92 | 6.0 |
| 22 | 1 | 3 |  | pr_cli_greedy | 2026-12-07T01:34:28 | 65.37 | 3.0 |
| 23 | 1 | 4 |  | pr_cli_sample | 2026-12-07T01:34:35 | 70.32 | 12.0 |
| 24 | 1 | 5 |  | cli_greedy | 2026-12-07T01:34:43 | 60.80 | 16.0 |
| 25 | 1 | 6 |  | server_warm | 2026-12-07T01:34:51 | 56.89 | 19.0 |
| 26 | 1 | 7 |  | bench_d128 | 2026-12-07T01:35:10 | 62.03 | 5.0 |
| 27 | 1 | 8 |  | cli_nommap | 2026-12-07T01:35:20 | 59.93 | 2.0 |
| 28 | 2 | -1 | yes | bench_d0 | 2026-12-07T01:35:27 | 61.28 | 13.0 |
| 29 | 2 | -1 | yes | cli_greedy | 2026-12-07T01:35:33 | 61.56 | 7.0 |
| 30 | 2 | -1 | yes | server_warm | 2026-12-07T01:35:40 | 60.29 | 5.0 |
| 31 | 2 | -1 | yes | pr_bench_d0 | 2026-12-07T01:35:59 | 73.32 | 8.0 |
| 32 | 2 | -1 | yes | pr_cli_greedy | 2026-12-07T01:36:04 | 72.47 | 4.0 |
| 33 | 2 | 0 |  | bench_d0 | 2026-12-07T01:36:11 | 63.32 | 6.0 |
| 34 | 2 | 1 |  | pr_cli_greedy | 2026-12-07T01:36:20 | 70.83 | 7.0 |
| 35 | 2 | 2 |  | bench_d128 | 2026-12-07T01:36:28 | 60.14 | 8.0 |
| 36 | 2 | 3 |  | pr_cli_sample | 2026-12-07T01:36:38 | 72.73 | 0.0 |
| 37 | 2 | 4 |  | pr_bench_d0 | 2026-12-07T01:36:45 | 76.26 | 21.0 |
| 38 | 2 | 5 |  | server_warm | 2026-12-07T01:36:54 | 59.54 | 5.0 |
| 39 | 2 | 6 |  | cli_sample | 2026-12-07T01:37:12 | 59.68 | 2.0 |
| 40 | 2 | 7 |  | cli_greedy | 2026-12-07T01:37:20 | 60.10 | 5.0 |
| 41 | 2 | 8 |  | cli_nommap | 2026-12-07T01:37:28 | 60.67 | 9.0 |
| 42 | 3 | -1 | yes | bench_d0 | 2026-12-07T01:37:35 | 61.70 | 4.0 |
| 43 | 3 | -1 | yes | cli_greedy | 2026-12-07T01:37:40 | 60.01 | 7.0 |
| 44 | 3 | -1 | yes | server_warm | 2026-12-07T01:37:48 | 59.33 | 7.0 |
| 45 | 3 | -1 | yes | pr_bench_d0 | 2026-12-07T01:38:06 | 74.90 | 17.0 |
| 46 | 3 | -1 | yes | pr_cli_greedy | 2026-12-07T01:38:11 | 70.13 | 7.0 |
| 47 | 3 | 0 |  | cli_greedy | 2026-12-07T01:38:19 | 61.04 | 4.0 |
| 48 | 3 | 1 |  | cli_nommap | 2026-12-07T01:38:27 | 61.63 | 5.0 |
| 49 | 3 | 2 |  | pr_bench_d0 | 2026-12-07T01:38:34 | 74.14 | 9.0 |
| 50 | 3 | 3 |  | pr_cli_sample | 2026-12-07T01:38:43 | 70.52 | 8.0 |
| 51 | 3 | 4 |  | pr_cli_greedy | 2026-12-07T01:38:50 | 71.48 | 7.0 |
| 52 | 3 | 5 |  | bench_d0 | 2026-12-07T01:38:58 | 64.37 | 1.0 |
| 53 | 3 | 6 |  | server_warm | 2026-12-07T01:39:07 | 59.94 | 4.0 |
| 54 | 3 | 7 |  | cli_sample | 2026-12-07T01:39:25 | 59.72 | 4.0 |
| 55 | 3 | 8 |  | bench_d128 | 2026-12-07T01:39:33 | 61.09 | 2.0 |
| 56 | 4 | -1 | yes | bench_d0 | 2026-12-07T01:39:43 | 62.10 | 5.0 |
| 57 | 4 | -1 | yes | cli_greedy | 2026-12-07T01:39:48 | 59.79 | 14.0 |
| 58 | 4 | -1 | yes | server_warm | 2026-12-07T01:39:56 | 59.45 | 11.0 |
| 59 | 4 | -1 | yes | pr_bench_d0 | 2026-12-07T01:40:14 | 74.16 | 3.0 |
| 60 | 4 | -1 | yes | pr_cli_greedy | 2026-12-07T01:40:19 | 71.93 | 10.0 |
| 61 | 4 | 0 |  | cli_greedy | 2026-12-07T01:40:27 | 59.80 | 4.0 |
| 62 | 4 | 1 |  | server_warm | 2026-12-07T01:40:35 | 60.57 | 3.0 |
| 63 | 4 | 2 |  | bench_d0 | 2026-12-07T01:40:52 | 63.97 | 7.0 |
| 64 | 4 | 3 |  | pr_cli_sample | 2026-12-07T01:41:02 | 72.41 | 17.0 |
| 65 | 4 | 4 |  | bench_d128 | 2026-12-07T01:41:09 | 62.28 | 5.0 |
| 66 | 4 | 5 |  | pr_cli_greedy | 2026-12-07T01:41:19 | 70.86 | 2.0 |
| 67 | 4 | 6 |  | cli_sample | 2026-12-07T01:41:27 | 61.18 | 4.0 |
| 68 | 4 | 7 |  | pr_bench_d0 | 2026-12-07T01:41:34 | 77.45 | 6.0 |
| 69 | 4 | 8 |  | cli_nommap | 2026-12-07T01:41:43 | 60.94 | 4.0 |
