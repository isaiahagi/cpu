| threads | read | write_nt | write_rfo | copy |
|---|---|---|---|---|
| 1 | 31.1 (30.8-31.5) | 40.9 (37.2-43.1) | 12.2 (11.7-12.4) | 15.3 (14.3-15.9) |
| 2 | 38.2 (36.8-40.2) | 36.8 (34.9-38.1) | 10.8 (10.7-10.8) | 16.6 (15.9-17.6) |
| 3 | 37.6 (37.2-37.9) | 33.4 (30.9-34.8) | 10.0 (9.6-10.2) | 16.3 (15.4-17.5) |
| 4 | 33.8 (31.5-35.0) | 31.2 (28.9-32.6) | 9.7 (9.7-9.8) | 15.5 (14.6-16.5) |
| 5 | 29.1 (27.7-30.4) | 28.5 (25.9-30.0) | 9.5 (9.4-9.6) | 15.3 (14.8-15.8) |
| 6 | 28.0 (26.8-29.1) | 26.7 (25.6-27.5) | 9.2 (9.0-9.3) | 14.8 (14.3-15.6) |
| 7 | 26.3 (25.7-26.7) | 25.3 (25.0-25.8) | 8.7 (8.6-9.0) | 14.6 (14.1-15.2) |
| 8 | 25.2 (24.8-25.7) | 24.6 (24.5-24.8) | 8.4 (8.3-8.4) | 14.7 (14.4-14.8) |
| 12 | 24.7 (24.3-25.0) | 23.1 (22.4-23.4) | 8.5 (8.5-8.5) | 14.3 (14.1-14.7) |
| 16 | 23.3 (23.1-23.5) | 22.0 (21.8-22.1) | 8.4 (8.2-8.5) | 13.8 (13.8-13.8) |

(GB/s, decimal; mean of 3 process launches x 20 passes of 1 GiB; range of launch means in parentheses)

Pattern/stream probe (read, 1 GiB, 20 passes, single launch):

membw_pattern_probe.jsonl
  pattern=partition  stagger=0      streams/thread=1 threads=1  31.4 +/- 0.6
  pattern=partition  stagger=0      streams/thread=1 threads=2  40.2 +/- 0.9
  pattern=partition  stagger=0      streams/thread=1 threads=3  40.2 +/- 0.7
  pattern=partition  stagger=0      streams/thread=1 threads=4  33.7 +/- 2.8
  pattern=partition  stagger=0      streams/thread=1 threads=6  28.8 +/- 0.3
  pattern=partition  stagger=0      streams/thread=1 threads=8  25.1 +/- 0.5
  pattern=partition  stagger=0      streams/thread=1 threads=16 23.1 +/- 0.3
  pattern=partition  stagger=13120  streams/thread=1 threads=1  30.8 +/- 1.5
  pattern=partition  stagger=13120  streams/thread=1 threads=2  39.9 +/- 0.9
  pattern=partition  stagger=13120  streams/thread=1 threads=3  40.2 +/- 0.8
  pattern=partition  stagger=13120  streams/thread=1 threads=4  35.3 +/- 2.3
  pattern=partition  stagger=13120  streams/thread=1 threads=6  28.5 +/- 0.5
  pattern=partition  stagger=13120  streams/thread=1 threads=8  25.7 +/- 0.3
  pattern=partition  stagger=13120  streams/thread=1 threads=16 23.1 +/- 0.2
  pattern=interleave stagger=0      streams/thread=1 threads=1  30.6 +/- 2.6
  pattern=interleave stagger=0      streams/thread=1 threads=2  39.9 +/- 0.8
  pattern=interleave stagger=0      streams/thread=1 threads=3  40.2 +/- 0.8
  pattern=interleave stagger=0      streams/thread=1 threads=4  36.5 +/- 2.9
  pattern=interleave stagger=0      streams/thread=1 threads=6  28.2 +/- 0.5
  pattern=interleave stagger=0      streams/thread=1 threads=8  25.0 +/- 0.6
  pattern=interleave stagger=0      streams/thread=1 threads=16 23.0 +/- 0.2
  pattern=interleave stagger=0      streams/thread=1 threads=1  31.0 +/- 1.1
  pattern=interleave stagger=0      streams/thread=1 threads=2  39.6 +/- 0.9
  pattern=interleave stagger=0      streams/thread=1 threads=3  40.0 +/- 0.7
  pattern=interleave stagger=0      streams/thread=1 threads=4  36.5 +/- 1.0
  pattern=interleave stagger=0      streams/thread=1 threads=6  27.5 +/- 0.4
  pattern=interleave stagger=0      streams/thread=1 threads=8  24.3 +/- 0.9
  pattern=interleave stagger=0      streams/thread=1 threads=16 22.9 +/- 0.2

membw_streams_probe.jsonl
  pattern=partition  stagger=0      streams/thread=1 threads=1  31.1 +/- 1.3
  pattern=partition  stagger=0      streams/thread=1 threads=2  40.2 +/- 0.7
  pattern=partition  stagger=0      streams/thread=1 threads=3  39.7 +/- 1.2
  pattern=partition  stagger=0      streams/thread=1 threads=4  35.4 +/- 0.6
  pattern=partition  stagger=0      streams/thread=2 threads=1  28.4 +/- 0.5
  pattern=partition  stagger=0      streams/thread=2 threads=2  38.6 +/- 0.6
  pattern=partition  stagger=0      streams/thread=2 threads=3  38.9 +/- 1.1
  pattern=partition  stagger=0      streams/thread=2 threads=4  34.4 +/- 1.0
  pattern=partition  stagger=0      streams/thread=4 threads=1  27.0 +/- 0.4
  pattern=partition  stagger=0      streams/thread=4 threads=2  37.7 +/- 0.9
  pattern=partition  stagger=0      streams/thread=4 threads=3  36.5 +/- 1.1
  pattern=partition  stagger=0      streams/thread=4 threads=4  28.5 +/- 0.5
  pattern=partition  stagger=0      streams/thread=8 threads=1  25.9 +/- 0.8
  pattern=partition  stagger=0      streams/thread=8 threads=2  32.7 +/- 0.6
  pattern=partition  stagger=0      streams/thread=8 threads=3  32.6 +/- 0.4
  pattern=partition  stagger=0      streams/thread=8 threads=4  28.1 +/- 0.4

Sustained read, ~60 s:
  threads=3: 58 s, mean 41.74, min 38.37, max 42.31, first10 41.09, last10 42.00
  threads=8: 59 s, mean 25.34, min 24.06, max 25.72, first10 25.32, last10 25.48
