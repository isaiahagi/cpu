### Phase 3 survey table: survey_big (run survey_big20261206T220734; tokens per second; official llama.cpp b13024, CPU only)

3 blocks, 2 repeats per launch, tg64. Value = mean of the launch medians, with the lowest to the highest launch in brackets.

| model | what it is (model card, not checked by us) | file (GiB) | threads | empty chat | 2048 tokens of chat | launches above 30% load |
|---|---|---|---|---|---|---|
| Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002 | mixture of experts (35B weights, about 3B active, plus a 20B lookup table), 2 file parts | 19.81 | 6 | 8.1 (6.9 to 10.1; 3 launches) | not measured | 1 of 3 |
| Inkling-2-Mini-UD-IQ2_XXS | mixture of experts (26.4B weights, 3.4B active, some layers run 3 times) | 7.90 | 6 | 9.0 (8.8 to 9.2; 3 launches) | not measured | 0 of 3 |
| Ternary-Bonsai-2.5-27B-Q2_0 | dense ternary, 27B | 7.15 | 6 | 3.8 (3.7 to 4.0; 3 launches) | not measured | 1 of 3 |
