### Phase 3 survey_big: thread sweep (tokens per second, tg64, depth 0, 2 repeats, one launch per model after one throwaway launch)

This is one short, noisy test (neighbouring thread counts differ by up to about 15 percent between runs). "best" below means the highest value in this one test, not the best thread count; models marked "fixed by us" were not swept.

- Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002: thread sweep tok/s {4: 9.2, 6: 10.1, 8: 10.1} -> best 6
- Inkling-2-Mini-UD-IQ2_XXS: thread sweep tok/s {4: 8.3, 6: 9.3, 8: 9.2} -> best 6
- Ternary-Bonsai-2.5-27B-Q2_0: thread sweep tok/s {4: 3.4, 6: 4.0, 8: 3.8} -> best 6
