### time/token = a + b*depth  (ms and microseconds per context position; 3 reps per point)

| model | variant | threads | tok/s at depths 0, 512, 2048, 4096, 8192 | a (ms) | b (µs/position) | R² |
|---|---|---|---|---|---|---|
| smallthinker-4b-a0.6b-q4_0 | base | 4 | 48.9 / 47.4 / 29.8 / 24.5 / 16.9 | 20.85 | 4.76 | 0.985 |
| smallthinker-4b-a0.6b-q4_0 | fa0 | 4 | 53.2 / 46.8 / 43.5 / 32.8 / 24.3 | 18.91 | 2.71 | 0.989 |

### Thread sensitivity of the context cost (base variant)

| model | threads | tok/s d0 | tok/s d2048 | extra ms/token | µs/position |
|---|---|---|---|---|---|
| smallthinker-4b-a0.6b-q4_0 | 2 | 43.5 | 27.4 | 13.6 | 6.63 |
| smallthinker-4b-a0.6b-q4_0 | 4 | 48.9 | 29.8 | 13.2 | 6.43 |
| smallthinker-4b-a0.6b-q4_0 | 8 | 50.8 | 35.9 | 8.2 | 3.99 |
