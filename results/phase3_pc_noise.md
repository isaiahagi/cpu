### Phase 3: what else running on the PC does to the measured memory speed (measured)

Decode speed on this PC is limited by how fast the processor can read memory. While preparing the Phase 3 timing runs we noticed that speeds seemed about half of what we had measured in Phases 1 and 2 (that impression was not logged, so only the memory numbers below are data). We checked the memory read speed with our own `membw` test (3 threads reading a 1 GiB buffer, 10 passes after 2 warm-up passes, except one reading with 15 passes; 3 threads is the count that gave the best read speed in Paper 1) under different conditions. The conditions were noted by hand during the session. The raw file `results/raw/phase3_membw_now.jsonl` has only the times (UTC; local time is 5 hours earlier) and the numbers.

| time (UTC) | read speed, 3 threads (GB/s) | change from 41.3 | what was running |
|---|---|---|---|
| 23:35:54 | 21.6 | -48% | Roblox Studio open and drawing a 3D scene (about 59 percent of the integrated graphics chip's 3D engine); nothing else heavy |
| 23:38:57 | 24.0 | -42% | same |
| 23:47:26 | 25.0 | -39% | Studio closed; three model files downloading (whole-machine CPU load about 67 percent; we did not identify which program used it) |
| 23:48:34 | 41.3 | 0 | downloads stopped, Studio closed (15 passes) |
| 00:08:53 | 41.3 | 0 | quiet machine, before the timing run |

The "quiet" readings (41.3) were taken 10 to 33 minutes after the busy ones, not alternated with them.

What it means (our reading; the two causes were seen alone, not separated further):
- Roblox Studio running cut the measured read speed by 42 to 48 percent. The download case cut it by 39 percent. The memory itself was not slower (both modules reported 3200 MT/s). The integrated graphics chip shares the same memory channels as the processor, which is the likely reason for the Studio case. For the download case we only know the machine was busy; the drop may come from the three test threads competing with other work for processor cores and not from memory traffic.
- Because decode is limited by memory speed, token speed should fall by a similar share. We did not log a token-speed reading under load, so that is a calculation, not a measurement.
- From Phase 3 on, every timing run closes other programs on purpose and records the whole-machine processor load before each launch (`cpu_load_before` in the `results/raw/phase3_*_launches.jsonl` files, which are added to the repository as each test finishes). Earlier phases did not record the load.
- Paper 4 saw two different speeds at 8192 tokens (about 21 and about 16.4 tokens per second) that it could not explain. Background load of this kind is a possible cause. We did not test that.
- The 40.0 to 41.7 GB/s we call the memory speed of this PC (Paper 1) is the quiet-machine value.
