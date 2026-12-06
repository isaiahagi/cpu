### Flash attention on (default) vs off (-fa 0): tokens per second, official build, random interleaved order

Each launch is a separate program run with 3 repeats. Numbers are the mean, median and SD of the launch averages.

| model | threads | context | setting | launches | mean | median | SD | min to max |
|---|---|---|---|---|---|---|---|---|
| smallthinker-4b-a0.6b-q4_0 | 4 | 0 | flash attention on | 4 | 59.72 | 62.17 | 5.43 | 51.6 to 62.9 |
| smallthinker-4b-a0.6b-q4_0 | 4 | 0 | flash attention off | 4 | 51.28 | 51.48 | 4.00 | 46.7 to 55.5 |
| smallthinker-4b-a0.6b-q4_0 | 4 | 2048 | flash attention on | 4 | 36.96 | 37.00 | 2.47 | 34.0 to 39.9 |
| smallthinker-4b-a0.6b-q4_0 | 4 | 2048 | flash attention off | 4 | 39.47 | 44.21 | 12.17 | 21.6 to 47.8 |
| smallthinker-4b-a0.6b-q4_0 | 4 | 8192 | flash attention on | 4 | 17.94 | 18.13 | 2.26 | 15.0 to 20.5 |
| smallthinker-4b-a0.6b-q4_0 | 4 | 8192 | flash attention off | 4 | 25.57 | 25.70 | 2.63 | 22.9 to 28.0 |
| llama3.2-3b-q4km | 5 | 2048 | flash attention on | 4 | 9.65 | 10.86 | 3.35 | 4.8 to 12.1 |
| llama3.2-3b-q4km | 5 | 2048 | flash attention off | 4 | 12.24 | 12.43 | 1.50 | 10.4 to 13.8 |

- smallthinker-4b-a0.6b-q4_0, context 0: flash attention off is -14.1% (mean of launch means). The ranges overlap.
- smallthinker-4b-a0.6b-q4_0, context 2048: flash attention off is +6.8% (mean of launch means). The ranges overlap.
- smallthinker-4b-a0.6b-q4_0, context 8192: flash attention off is +42.5% (mean of launch means). The ranges do not overlap.
- llama3.2-3b-q4km, context 2048: flash attention off is +26.9% (mean of launch means). The ranges overlap.
