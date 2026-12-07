# exp_100: can this PC reach 100 tokens/s on a model that is still smart? (2026-12-07)

Asked by the owner. PC: Ryzen 7 5700G, 16 GB DDR4-3200, CPU only. Official llama.cpp b13024, original model files.

## Step 1: probe (exploratory, one launch per setting, decides nothing)
`probe_batched.ps1` and `probe2_batched.ps1`: `llama-batched-bench`, N sequences generated together. The number is the
combined generation speed of all N. It picks the settings of step 2.

## Step 2: confirm in llama-server (rules written before the data)
`server_confirm.py`: a real server, `-t 8 -np N -c 16384 --spec-type none`, N = 1, 4, 8, 16 clients. 32 different short
prompts per launch, greedy, up to 200 tokens each, `cache_prompt false`. The value of a launch is all completion tokens
divided by the wall time from the first request sent to the last answer received (prompt reading included).
3 blocks, N in random order inside each block (seed 100).

- A setting **reaches 100** only if every one of its 3 launches is at least 100.0 tokens/s.
- Per-request speed (the server's `predicted_per_second`) is always printed next to the combined speed.
- Combined speed is never described as the speed of one chat.
- Answers are stored and some are read by hand. Batching changes no weights, but rounding can change greedy text.
- Models: SmallThinker-4B-A0.6B Q4_0 at N = 1, 4, 8, 16. LFM2.5-8B-A1B Q4_0 at N = 16 only (it reached 100 in the probe
  and is stronger than SmallThinker on the math test, weaker on the instruction test). Qwen3-4B stayed under 100 in the
  probe (94.6 at N = 32) and is not run.

