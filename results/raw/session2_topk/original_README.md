# Experiment: fewer experts per token (top-3, top-2), alone and stacked with the 4-bit head

Status: rules written 2026-12-07 00:38 local, BEFORE any timing or KL data for these files existed.

## Question
SmallThinker picks 4 of 32 experts per token per layer. The routed experts are about 255 MB of the 551 MB read per token (MEASURED, `results/opprof_summary.md`). Using 3 or 2 experts reads proportionally fewer expert bytes. How much faster is it, and how much does it change the answers? Does it stack with the 4-bit (Q4_0) output head that the main session measured at 69.4 tokens/s?

This is a LOSSY change by construction (the model computes something different). Nothing here is called free.

## Files (made by `session2/tools/gguf_set_u32.py`)
Exact copies of the project files with one metadata value changed (`smallthinker.expert_used_count`, 4 -> 3 or 2). The tool checks that exactly the bytes of that value differ (1 byte, at offset 752). `llama-bench` has no `--override-kv`, so a patched file is the only way to time it with the standard runner. The routing weights of the remaining experts are renormalised by the model's own code (`norm_w`), as for top-4.
- `st-k3.gguf`, `st-k2.gguf`: from `models/SmallThinker-4B-A0.6B-Instruct.Q4_0.gguf` (Q6_K head).
- `st-q40head-k3.gguf`, `st-q40head-k2.gguf`: from `models/variants/SmallThinker-4B-A0.6B-head-q4_0.gguf`.

## Calculated speeds (model ms = MB / 37 + 1.04, written before the run)
| cell | MB per token | tokens/s (CALCULATED) |
|---|---|---|
| orig-k4 | 551 | 62.8 |
| orig-k3 | 487 | 70.4 |
| orig-k2 | 423 | 80.2 |
| q40-k4 | 491 | 69.9 (main session measured 69.4) |
| q40-k3 | 427 | 79.5 |
| q40-k2 | 363 | 92.2 |

## Timing run (spec `spec_topk.json`, runner `speed_ab_s2.py` = a copy of `benchmarks/phase3/speed_ab.py` that writes into this folder)
llama-bench b13024 (official build), empty chat (depth 0), 4 threads, tg128, 3 repeats per launch, 5 blocks, random order per block, one warm-up per file per block. Declared comparisons: orig-k4 against each other cell, and q40-k4 against q40-k3 (does the gain stack?). "Clear" = 95 percent Welch interval excludes zero AND launch ranges do not overlap (project rule).

## Quality rule (written before the KL data)
KL check: official `llama-perplexity` b13024, the project's 12,288-token text (24 x 512, second half scored), batch 512, 8 threads, against the stored baseline logits of the original file (`models/variants/kld_base_st_orig.bin`, tag st_orig, read only). Script `kld_s2.py` = a copy of `benchmarks/phase3/kld_compare.py` that writes into this folder.
- **Candidate for the 30-question task tests:** mean KL <= 0.0365 AND same top token >= 88.0 percent. This is the answer shift of the Q4_0 head, the largest shift the project has already decided to put through task tests. The same yardstick applies to every file, stacked or not.
- **Not a candidate:** anything above that. It is still reported as a speed/quality point, with its cost.
- A speed number for a lossy file is always reported next to its KL and same-top numbers.

## Results (run 2026-12-07 00:38-00:52)
Timing: `report_topk.md` (run id topk20261207T003733), raw `topk_launches.jsonl`. KL: `kld_s2.jsonl`, `kld_*.txt`, `run_kld_stdout.txt`.

| cell | tokens/s, mean of 5 launches (MEASURED) | vs orig-k4 | mean KL (+/- SE) | same top (%) | perplexity (base 11.04) | verdict by the rule |
|---|---|---|---|---|---|---|
| orig-k4 | 60.5 (57.5 to 62.6) | - | 0 (self check: KL 0.0, same top 100%) | 100 | 11.04 | reference |
| orig-k3 | 68.4 (65.1 to 70.5) | +13.0%, clear | 0.140 +/- 0.003 | 83.0 | 11.84 (+7.2%) | not a candidate (4x the Q4_0 head's shift) |
| orig-k2 | 76.5 (72.7 to 80.6) | +26.4%, clear | 0.617 +/- 0.010 | 65.6 | 16.32 (+48%) | not a candidate |
| q40-k4 | 67.6 (63.7 to 70.0) | +11.7%, clear | 0.0365 (main session) | 88.0 | 11.48 | the reference point of the rule |
| q40-k3 | 75.5 (71.7 to 79.8) | +24.8%, clear | 0.179 +/- 0.004 | 78.3 | 12.35 (+11.8%) | not a candidate |
| q40-k2 | 86.4 (80.8 to 92.0) | +42.7%, clear | 0.660 +/- 0.010 | 62.3 | 17.12 (+55%) | not a candidate |

- The speed model holds: scaled to this run's baseline (60.5 instead of 62.8), the calculated values are 67.8, 77.3, 67.3, 76.6 and 88.8 against 68.4, 76.5, 67.6, 75.5 and 86.4 measured. Head bytes and expert bytes add up as expected (q40-k4 vs q40-k3: +11.7%, clear).
- The original ran low (60.5; quiet-PC runs gave 62.8 to 64.5). Machine load before launches: median 4%, but launches 21-23 and 46 were above 30 percent (max 83); some of that was probably my own progress checks. The relative gains are what the run supports.
- Quality: dropping even one of the four experts moves the answers about 4 times more than the Q4_0 head, and the top token changes at 1 step in 6. Dropping two is a large change (perplexity +48%). **Fewer experts per token is a real speed lever but a costly one; by the rule written before the data, none of these files goes to the task tests.**
- Not tested: a dynamic rule (drop the 4th expert only when its routing weight is small), which should cost much less than always dropping it. That needs a graph change (direction 6) and its own KL test.

## Note added 2026-12-07 02:49
[Sentence replaced for this package: the corrections from the read-only review that concern this experiment are applied in the package's results files and listed in benchmarks/session2/DISCLOSURES.md; nothing above was rewritten.] Statements here that a rule was written before its data are the author's word unless a spec file confirms them.
