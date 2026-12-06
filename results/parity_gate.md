### P0 parity gate: tg128 tok/s, median of launch means (n launches x 3 reps)

| model | threads | depth | official | self-build | self/official | opprof off | off/official | opprof ON | ON/off (overhead) | CV% between launches (official) | gate (self within ±5%) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| llama3.2-3b-q4km | 5 | 0 | 17.65 | 17.89 | 1.013 | 17.86 | 1.012 | 18.16 | 1.017 | 0.5 | PASS |
| smallthinker-4b-a0.6b-q4_0 | 4 | 0 | 63.30 | 61.56 | 0.972 | 61.07 | 0.965 | 60.50 | 0.991 | 1.4 | PASS |
| smallthinker-4b-a0.6b-q4_0 | 4 | 2048 | 38.82 | 37.28 | 0.961 | 38.34 | 0.988 | 36.88 | 0.962 | 5.2 | PASS |

### Between-launch statistics per build (mean of launch means; each launch = 3 reps)

| model | depth | build | launches | mean | median | SD | CV% | min–max |
|---|---|---|---|---|---|---|---|---|
| llama3.2-3b-q4km | 0 | official | 5 | 17.65 | 17.65 | 0.09 | 0.5 | 17.6–17.8 |
| llama3.2-3b-q4km | 0 | selfbuild | 5 | 17.88 | 17.89 | 0.35 | 2.0 | 17.4–18.2 |
| llama3.2-3b-q4km | 0 | opprof_off | 5 | 17.40 | 17.86 | 1.14 | 6.6 | 15.4–18.3 |
| llama3.2-3b-q4km | 0 | opprof_on | 5 | 17.71 | 18.16 | 0.91 | 5.1 | 16.1–18.2 |
| smallthinker-4b-a0.6b-q4_0 | 0 | official | 5 | 63.02 | 63.30 | 0.86 | 1.4 | 62.0–64.1 |
| smallthinker-4b-a0.6b-q4_0 | 0 | selfbuild | 5 | 61.27 | 61.56 | 1.03 | 1.7 | 60.0–62.4 |
| smallthinker-4b-a0.6b-q4_0 | 0 | opprof_off | 5 | 60.32 | 61.07 | 2.47 | 4.1 | 56.1–62.5 |
| smallthinker-4b-a0.6b-q4_0 | 0 | opprof_on | 5 | 60.57 | 60.50 | 0.26 | 0.4 | 60.3–60.9 |
| smallthinker-4b-a0.6b-q4_0 | 2048 | official | 5 | 38.60 | 38.82 | 2.01 | 5.2 | 35.5–41.0 |
| smallthinker-4b-a0.6b-q4_0 | 2048 | selfbuild | 5 | 37.71 | 37.28 | 1.01 | 2.7 | 36.5–38.8 |
| smallthinker-4b-a0.6b-q4_0 | 2048 | opprof_off | 5 | 38.23 | 38.34 | 0.69 | 1.8 | 37.2–38.9 |
| smallthinker-4b-a0.6b-q4_0 | 2048 | opprof_on | 5 | 36.78 | 36.88 | 0.85 | 2.3 | 35.5–37.7 |

**Overall gate: PASS**
