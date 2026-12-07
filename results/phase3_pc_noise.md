### Phase 3: what else running on the PC does to memory speed (measured)

Decode speed on this PC is limited by how fast the processor can read memory. While preparing the Phase 3 timing runs we noticed that every speed was about half of what we measured in Phases 1 and 2. We checked memory speed with our own `membw` test (3 threads reading a 1 GiB buffer, 10 passes after 2 warm-up passes, the thread count that gave the best read speed in Paper 1) under different conditions. The conditions were noted by hand during the session; the raw file `results/raw/phase3_membw_now.jsonl` has only the times (UTC, local time is 5 hours earlier).

| time (UTC) | read speed, 3 threads (GB/s) | what was running |
|---|---|---|
| 23:35:54 | 21.6 | Roblox Studio open and drawing a 3D scene (about 59 percent of the integrated graphics chip's 3D engine); nothing else heavy |
| 23:38:57 | 24.0 | same |
| 23:47:26 | 25.0 | Studio closed; three model files downloading (whole-machine CPU load about 67 percent; we did not identify which program used it, Windows file scanning is a guess) |
| 23:48:34 | 41.3 | downloads stopped, Studio closed |
| 00:08:53 | 41.3 | quiet machine, before the timing run |

What it means (our reading; the two causes were seen alone, not separated further):
- Either one of the two background jobs alone cut the measured read speed by about 40 percent, from 41.3 GB/s to 21.6 or 25.0 GB/s. The memory itself was not slower (both modules reported 3200 MT/s). The integrated graphics chip shares the same memory channels as the processor, which is the likely reason for the Studio case; for the download case we only know the machine was busy.
- Because decode is limited by memory speed, token speed should fall by a similar share. Every timing run in this project is therefore done with Studio, browsers with video, and downloads closed, and the whole-machine CPU load is recorded before each launch (`cpu_load_before` in `results/raw/phase3_*_launches.jsonl`).
- Paper 4 saw two different speeds at 8192 tokens (about 21 and about 16.4 tokens per second) that it could not explain. Background load of this kind is a possible cause. We did not test that.
- The 40.0 to 41.7 GB/s we call the memory speed of this PC (Paper 1) is the quiet-machine value.
