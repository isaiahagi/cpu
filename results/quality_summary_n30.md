| model | GSM8K (reasoning) | HumanEval pass@1 (coding) | IFEval prompt-level strict |
|---|---|---|---|
| bonsai2-2b-q2_0 | 70.0% (21/30) [52-83] trunc 5, 76% of the 25 completed | 60.0% (18/30) [42-75] trunc 2, 64% of the 28 completed | 66.7% (20/30) [49-81] trunc 0, 67% of the 30 completed |
| bitnet-2b4t-tq2_0 | 3.3% (1/30) [1-17] trunc 30 | 0.0% (0/30) [-0-11] trunc 30 | 3.3% (1/30) [1-17] trunc 30 |
| qwen3.5-2b-q4km | 66.7% (20/30) [49-81] trunc 4, 77% of the 26 completed | 63.3% (19/30) [46-78] trunc 0, 63% of the 30 completed | 76.7% (23/30) [59-88] trunc 6, 83% of the 24 completed |
| bonsai2-4b-q2_0 | 86.7% (26/30) [70-95] trunc 0, 87% of the 30 completed | 93.3% (28/30) [79-98] trunc 0, 93% of the 30 completed | 86.7% (26/30) [70-95] trunc 0, 87% of the 30 completed |
| smallthinker-4b-a0.6b-q4_0 | 76.7% (23/30) [59-88] trunc 0, 77% of the 30 completed | 100.0% (30/30) [89-100] trunc 0, 100% of the 30 completed | 83.3% (25/30) [66-93] trunc 3, 85% of the 27 completed |
| llama3.2-3b-q4km | 86.7% (26/30) [70-95] trunc 0, 87% of the 30 completed | 83.3% (25/30) [66-93] trunc 0, 83% of the 30 completed | 63.3% (19/30) [46-78] trunc 0, 63% of the 30 completed |
| qwen3-4b-inst-q4km | 93.3% (28/30) [79-98] trunc 0, 93% of the 30 completed | 96.7% (29/30) [83-99] trunc 0, 97% of the 30 completed | 80.0% (24/30) [63-90] trunc 1, 79% of the 29 completed |
| qwen3.5-4b-q4km | 93.3% (28/30) [79-98] trunc 0, 93% of the 30 completed | 100.0% (30/30) [89-100] trunc 0, 100% of the 30 completed | 86.7% (26/30) [70-95] trunc 0, 87% of the 30 completed |

(accuracy, correct/n, [Wilson 95% interval, %], trunc = outputs cut by the token limit and scored as-is)

IFEval detail:

| model | n | prompt strict | prompt loose | instruction strict | instruction loose |
|---|---|---|---|---|---|
| bonsai2-2b-q2_0 | 30 | 66.7% | 73.3% | 69.8% | 76.7% |
| bitnet-2b4t-tq2_0 | 30 | 3.3% | 3.3% | 7.0% | 7.0% |
| qwen3.5-2b-q4km | 30 | 76.7% | 80.0% | 83.7% | 86.0% |
| bonsai2-4b-q2_0 | 30 | 86.7% | 90.0% | 90.7% | 93.0% |
| smallthinker-4b-a0.6b-q4_0 | 30 | 83.3% | 86.7% | 86.0% | 88.4% |
| llama3.2-3b-q4km | 30 | 63.3% | 70.0% | 72.1% | 79.1% |
| qwen3-4b-inst-q4km | 30 | 80.0% | 83.3% | 86.0% | 88.4% |
| qwen3.5-4b-q4km | 30 | 86.7% | 93.3% | 88.4% | 95.3% |

Generation length and wall time:

| model | task | n | mean completion tokens | median | mean secs/item (6 parallel slots) |
|---|---|---|---|---|---|
| bonsai2-2b-q2_0 | gsm8k | 30 | 478 | 382 | 67 |
| bonsai2-2b-q2_0 | humaneval | 30 | 196 | 156 | 35 |
| bonsai2-2b-q2_0 | ifeval | 30 | 160 | 152 | 19 |
| bitnet-2b4t-tq2_0 | gsm8k | 30 | 1024 | 1024 | 87 |
| bitnet-2b4t-tq2_0 | humaneval | 30 | 768 | 768 | 61 |
| bitnet-2b4t-tq2_0 | ifeval | 30 | 1280 | 1280 | 104 |
| qwen3.5-2b-q4km | gsm8k | 30 | 477 | 370 | 50 |
| qwen3.5-2b-q4km | humaneval | 30 | 160 | 150 | 17 |
| qwen3.5-2b-q4km | ifeval | 30 | 466 | 296 | 39 |
| bonsai2-4b-q2_0 | gsm8k | 30 | 309 | 262 | 96 |
| bonsai2-4b-q2_0 | humaneval | 30 | 152 | 154 | 56 |
| bonsai2-4b-q2_0 | ifeval | 30 | 251 | 188 | 70 |
| smallthinker-4b-a0.6b-q4_0 | gsm8k | 30 | 197 | 202 | 13 |
| smallthinker-4b-a0.6b-q4_0 | humaneval | 30 | 101 | 92 | 8 |
| smallthinker-4b-a0.6b-q4_0 | ifeval | 30 | 325 | 196 | 21 |
| llama3.2-3b-q4km | gsm8k | 30 | 208 | 186 | 25 |
| llama3.2-3b-q4km | humaneval | 30 | 145 | 136 | 21 |
| llama3.2-3b-q4km | ifeval | 30 | 323 | 306 | 51 |
| qwen3-4b-inst-q4km | gsm8k | 30 | 271 | 214 | 50 |
| qwen3-4b-inst-q4km | humaneval | 30 | 141 | 139 | 24 |
| qwen3-4b-inst-q4km | ifeval | 30 | 362 | 302 | 57 |
| qwen3.5-4b-q4km | gsm8k | 30 | 356 | 334 | 93 |
| qwen3.5-4b-q4km | humaneval | 30 | 157 | 154 | 39 |
| qwen3.5-4b-q4km | ifeval | 30 | 242 | 154 | 64 |
