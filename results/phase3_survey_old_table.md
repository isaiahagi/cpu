### Phase 3 survey table: survey_old (run survey_old20261206T222600; tokens per second; official llama.cpp b13024, CPU only)

3 blocks, 3 repeats per launch, tg128. Value = mean of the launch medians, with the lowest to the highest launch in brackets.

| model | what it is (model card, not checked by us) | file (GiB) | threads | empty chat | 2048 tokens of chat | launches above 30% load |
|---|---|---|---|---|---|---|
| SmallThinker-4B-A0.6B-Instruct.Q4_0 | mixture of experts (4B weights, 0.6B read per token) | 2.30 | 4 | 62.8 (61.6 to 63.7; 3 launches) | not measured | 0 of 3 |
| Ternary-Bonsai-2-2B-Q2_0 | dense ternary, 2B | 0.51 | 8 | 48.3 (46.6 to 49.7; 3 launches) | not measured | 0 of 3 |
| bitnet-b1.58-2B-4T-TQ2_0 | dense ternary, 2B (community file that prints nonsense, see paper 2) | 0.83 | 6 | 39.2 (38.9 to 39.7; 3 launches) | not measured | 0 of 3 |
| Qwen3.5-2B-Q4_K_M | dense, 2B | 1.19 | 4 | 24.9 (24.0 to 25.4; 3 launches) | not measured | 0 of 3 |
| Ternary-Bonsai-2-4B-Q2_0 | dense ternary, 4B | 1.13 | 8 | 21.2 (20.8 to 21.4; 3 launches) | not measured | 0 of 3 |
| Llama-3.2-3B-Instruct-Q4_K_M | dense, 3B | 1.88 | 5 | 17.7 (17.5 to 17.9; 3 launches) | not measured | 0 of 3 |
| Qwen3-4B-Instruct-Q4_K_M | dense, 4B | 2.33 | 6 | 13.5 (13.4 to 13.5; 3 launches) | not measured | 0 of 3 |
| Qwen3.5-4B-Q4_K_M | dense, 4B | 2.55 | 6 | 10.6 (10.4 to 10.7; 3 launches) | not measured | 0 of 3 |
