# session2: first-principles framing arithmetic

**Everything in this file is CALCULATED (arithmetic only, no measurement).** Script `benchmarks/session2/calc/framing.py`, output `results/raw/session2_calc/framing_output.txt`. Written on 2026-12-06, before any session2 experiment ran (file times of the script and its output: 2026-12-06 23:58:48).

## Inputs (MEASURED by the main project)

- SmallThinker-4B-A0.6B Q4_0 reads about 551 MB per generated token at an empty chat: experts 255 MB, output head 191 MB, attention weights 99 MB, router and other about 6 MB (`results/opprof_summary.md`).
- The weight steps run at 36.3 to 38.0 GB/s with 4 threads (37.0 used). The other operations take about 1.04 ms per token (graph 15.77 ms minus weight steps 14.73 ms) (`results/opprof_summary.md`).
- Best sustained memory read: 41.7 GB/s at 3 threads. The paper limit of dual-channel DDR4-3200 is 51.2 GB/s (`results/membw_summary.md`).
- Distinct experts used by k consecutive tokens of real text: 4, 6.62, 10.65 and 15.88 of 32 for k = 1, 2, 4 and 8 (`results/phase3_sparsity_routing.md`).

## The speed model

`ms per token = MB read per token / 37.0 + 1.04`. It gives 62.8 tokens/s for 551 MB; the measured speed is 63 to 64 (framing_output.txt, section A). In the later experiments it predicted every timed cell within about 2 to 3 percent after scaling to each run's baseline (`results/session2_topk.md`, `results/session2_prune.md`).

| MB per token | tokens/s at 37.0 GB/s + 1.04 ms | at 41.7 GB/s + 1.04 ms | pure bandwidth 41.7 GB/s |
|---|---|---|---|
| 545 | 63.4 | 70.9 | 76.5 |
| 450 | 75.7 | 84.5 | 92.7 |
| 400 | 84.4 | 94.1 | 104.2 |
| 350 | 95.2 | 106.0 | 119.1 |
| 300 | 109.3 | 121.4 | 139.0 |
| 250 | 128.3 | 142.1 | 166.8 |

**100 tokens/s from one stream needs 332 MB per token or less at 37.0 GB/s** (374 MB at 41.7 GB/s; 417 MB with no other cost). That is about 39 percent fewer bytes than SmallThinker reads now.

## Several tokens per weight read (speculative decoding, SmallThinker)

The head and attention are read once per step; only the experts grow with the number of checked tokens k (real-text expert overlap above). The extra non-weight time is assumed to grow as 1 + 0.5 (k - 1); the real value was not measured.

| k | step MB | MB per token if all accepted | ceiling tokens/s if all accepted | acceptance per drafted token needed for 100 tokens/s |
|---|---|---|---|---|
| 1 | 551 | 551 | 62.8 | - |
| 2 | 718 | 359 | 95.4 | impossible |
| 4 | 975 | 244 | 138.2 | 0.79 |
| 8 | 1308 | 164 | 199.8 | 0.79 |

Break-even against plain decode, if drafting were free: acceptance 0.32, 0.48 and 0.61 for k = 2, 4 and 8.

## What the levers are worth (upper bounds, empty chat, batch 1)

| lever | MB per token | tokens/s |
|---|---|---|
| today | 551 | 62.8 |
| head Q6_K to Q4_K | 491 | 69.9 |
| head: low-rank preview plus exact rescore of 2k rows | 378 | 88.9 |
| experts top-4 to top-3 / top-2 | 487 / 424 | 70.4 / 80.1 |
| skip, exact in the same layout: stock repacked layout (up groups of 8 at 33%, down blocks at 11%; not built) | 514 | 67.0 |
| skip of up rows only, row-granular (0.76 x 85 MB); exact in the same (plain) layout, but the plain layout shifts the output against the stock program (mean KL 0.0052, `results/session2_sparse.md`) | 486 | 70.5 |
| skip gate, up and down with a perfect predictor (0.76 x 255 MB) | 357 | 93.5 |
| memory tuned to 46.9 GB/s (DDR4-3600, FCLK 1800) | 551 | 70.0 |
| head preview plus row-granular up skip | 306 | 107.4 |
| pin 16 MB of hot weights in the L3 cache | at most 16 of 551 MB served from cache | about +3% at most |

L3 cache: the 5700G has 16 MB of L3. Even if all 16 MB held weights that every token reads, that is 16 of 551 MB, 2.9 percent of the bytes per token, an upper bound (`framing_output.txt`, last line, "L3 trick bound"). The full list is in `framing_output.txt` (section E). No single lever reaches 100 tokens/s by this arithmetic. Two together can: a cheap head plus a real cut in the expert bytes, or either one plus speculation or faster memory.

What later experiments measured for some of these levers: expert top-3 and top-2 (`results/session2_topk.md`), a pruned head instead of a preview (`results/session2_prune.md`), the up-row skip as a replay benchmark (`results/session2_sparse.md`, where the built op turned out exact only within the plain layout: mean KL 0.005231 against the stock program; this also applies to the "row-granular up skip" in the last rows of the table). [Added 2026-12-07 after the B0 timing run:] Timed later in the model (`results/session2_b0.md`), the built row-granular up skip was 0.153 ms per token slower than the stock path at 4 threads: the plain layout it needs costs about what the skip saves (0.294 against 0.141 ms). So the two rows with the row-granular up skip (486 MB and 306 MB) are not speeds this op reaches (`benchmarks/session2/DISCLOSURES.md` item 29).

## How to reproduce

```powershell
python benchmarks\session2\calc\framing.py > framing_output.txt
```

The script has no inputs; the numbers above are constants in it. A table in session2's plan file rounds one value differently (`benchmarks/session2/DISCLOSURES.md` item 11).
