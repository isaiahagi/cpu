### Phase 3 survey: thread sweep (tokens per second, tg64, depth 0, 2 repeats, one launch per model after one throwaway launch)

This is one short, noisy test (neighbouring thread counts differ by up to about 15 percent between runs). "best" below means the highest value in this one test, not the best thread count; models marked "fixed by us" were not swept.

- SmallThinker-4B-A0.6B-Instruct.Q4_0: thread sweep tok/s {4: 56.0, 6: 59.7, 8: 52.4} -> best 6
- LFM2.5-8B-A1B-Q4_0: thread sweep tok/s {4: 34.1, 6: 29.7, 8: 31.0} -> best 4
- Ling-3.0-tiny-Q4_K_M: thread sweep tok/s {4: 33.1, 6: 36.8, 8: 34.0} -> best 6
- LFM3-1.7B-Q4_K_M: thread sweep tok/s {4: 31.4, 6: 30.4, 8: 28.2} -> best 4
- DeepSeek-R1-Distill-Qwen-1.5B-Q4_K_M: thread sweep tok/s {4: 36.8, 6: 34.9, 8: 31.8} -> best 4
- gemma-4-E2B-it-Q4_K_M: thread sweep tok/s {4: 21.7, 6: 20.4, 8: 19.4} -> best 4
- DeepSeek-R1-0528-Qwen3-8B-Q4_K_M: thread sweep tok/s {4: 7.8, 6: 7.0, 8: 6.4} -> best 4
