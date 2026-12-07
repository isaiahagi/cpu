### Phase 3 survey_old: thread sweep (tokens per second, tg64, depth 0, 2 repeats, one launch per model after one throwaway launch)

This is one short, noisy test (neighbouring thread counts differ by up to about 15 percent between runs). "best" below means the highest value in this one test, not the best thread count; models marked "fixed by us" were not swept.

- SmallThinker-4B-A0.6B-Instruct.Q4_0: thread sweep tok/s fixed by us (the best count found for this model in paper 2), no sweep -> best 4
- Ternary-Bonsai-2-2B-Q2_0: thread sweep tok/s fixed by us (the best count found for this model in paper 2), no sweep -> best 8
- bitnet-b1.58-2B-4T-TQ2_0: thread sweep tok/s fixed by us (the best count found for this model in paper 2), no sweep -> best 6
- Qwen3.5-2B-Q4_K_M: thread sweep tok/s fixed by us (the best count found for this model in paper 2), no sweep -> best 4
- Ternary-Bonsai-2-4B-Q2_0: thread sweep tok/s fixed by us (the best count found for this model in paper 2), no sweep -> best 8
- Llama-3.2-3B-Instruct-Q4_K_M: thread sweep tok/s fixed by us (the best count found for this model in paper 2), no sweep -> best 5
- Qwen3-4B-Instruct-Q4_K_M: thread sweep tok/s fixed by us (the best count found for this model in paper 2), no sweep -> best 6
- Qwen3.5-4B-Q4_K_M: thread sweep tok/s fixed by us (the best count found for this model in paper 2), no sweep -> best 6
