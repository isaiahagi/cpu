### Phase 3 survey table: survey (run survey20261206T211622; tokens per second; official llama.cpp b13024, CPU only)

3 blocks, 3 repeats per launch, tg128. Value = mean of the launch medians, with the lowest to the highest launch in brackets.

| model | what it is (model card, not checked by us) | file (GiB) | threads | empty chat | 2048 tokens of chat | launches above 30% load |
|---|---|---|---|---|---|---|
| SmallThinker-4B-A0.6B-Instruct.Q4_0 | mixture of experts (4B weights, 0.6B read per token) | 2.30 | 6 | 61.3 (61.0 to 61.4; 3 launches) | 40.9 (40.5 to 41.1; 3 launches) | 0 of 6 |
| LFM2.5-8B-A1B-Q4_0 | mixture of experts (8.5B weights, about 1.7B read per token) | 4.51 | 4 | 35.9 (35.6 to 36.2; 3 launches) | 30.7 (30.5 to 31.2; 3 launches) | 0 of 6 |
| Ling-3.0-tiny-Q4_K_M | mixture of experts (7.9B weights, about 1.1B read per token) | 4.49 | 6 | 36.3 (35.7 to 37.3; 3 launches) | 31.2 (29.6 to 32.5; 3 launches) | 0 of 6 |
| LFM3-1.7B-Q4_K_M | dense, 1.7B | 1.02 | 4 | 32.2 (30.2 to 33.4; 3 launches) | 29.3 (29.2 to 29.5; 3 launches) | 0 of 6 |
| DeepSeek-R1-Distill-Qwen-1.5B-Q4_K_M | dense, 1.5B (distilled reasoning model) | 1.04 | 4 | 36.8 (36.1 to 37.2; 3 launches) | 28.3 (27.8 to 29.1; 3 launches) | 0 of 6 |
| gemma-4-E2B-it-Q4_K_M | dense with lookup tables (5.1B stored, about 2.3B used) | 2.89 | 4 | 22.9 (22.5 to 23.2; 3 launches) | 20.1 (20.0 to 20.1; 3 launches) | 0 of 6 |
| DeepSeek-R1-0528-Qwen3-8B-Q4_K_M | dense, 8B (distilled reasoning model) | 4.68 | 4 | 7.6 (7.3 to 7.7; 3 launches) | 6.1 (6.1 to 6.1; 3 launches) | 0 of 6 |
