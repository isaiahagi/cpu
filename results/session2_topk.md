# session2: fewer experts per token (top-3, top-2), alone and with the 4-bit output head

**Result: a real speed lever, but a costly one. It failed its quality rule (for when the rule was written, see "Decision rule"). No file went on to the task tests.**

Machine: Ryzen 7 5700G, 16 GB DDR4-3200, Windows 11, CPU only. Program: official llama.cpp b13024 (all cells and all KL runs). Model files: SmallThinker-4B-A0.6B Q4_0 (Q6_K output head) and copies of it, or of the main project's Q4_0-head file, with one byte changed (below). Run on 2026-12-07, 00:37 (first launch, a warm-up) to 00:52.

Labels: MEASURED (run here, raw file named), CALCULATED (arithmetic from measured inputs), CLAIMED (someone else says so).

## Question

SmallThinker uses 4 of its 32 experts per token in each layer. The experts are about 255 MB of the 551 MB read per token (MEASURED by the main project, `results/opprof_summary.md`). Using 3 or 2 experts reads fewer bytes. How much faster is it, and how much does it change the answers? Does it add up with the 4-bit (Q4_0) output head?

This change is lossy by construction: the model computes something different.

## How the files were made

Each file is an exact copy of a project model file with one metadata value changed: `smallthinker.expert_used_count`, 4 to 3 or 2. `llama-bench` has no `--override-kv`, so a changed file was the only way to time it with the standard runner. One byte differs from the source, at offset 752 (MEASURED, `tools/hash_models.py`, listed under "derived model files" below). The model's own code renormalises the routing weights of the remaining experts, as it does for top-4.

## Decision rule (quoted from the original README)

When it was written: the author states about 00:38, before any timing or KL data. The first launch of the timing run (a warm-up) was at 00:37:36 (`topk_launches.jsonl`), the first measured launch at 00:38:23. The file system cannot confirm the time of the rule: the README file was created at 00:55:59, after the KL data (00:46 to 00:52). What the files confirm: the spec file `spec_topk.json` (cells and comparisons) is from 00:37:26, before the first launch, and the launches ran in the seeded order it gives.

> KL check: official `llama-perplexity` b13024, the project's 12,288-token text (24 x 512, second half scored), batch 512, 8 threads, against the stored baseline logits of the original file (`models/variants/kld_base_st_orig.bin`, tag st_orig, read only). Script `kld_s2.py` = a copy of `benchmarks/phase3/kld_compare.py` that writes into this folder.
> - **Candidate for the 30-question task tests:** mean KL <= 0.0365 AND same top token >= 88.0 percent. This is the answer shift of the Q4_0 head, the largest shift the project has already decided to put through task tests. The same yardstick applies to every file, stacked or not.
> - **Not a candidate:** anything above that. It is still reported as a speed/quality point, with its cost.
> - A speed number for a lossy file is always reported next to its KL and same-top numbers.

Correction to the quoted rule: the Q4_0 head was **not** run through the 30-question task tests. The main project tested the Q4_K head (KL 0.0186) (`results/phase3_quality_heads.md`). The yardstick 0.0365 / 88.0% is the Q4_0 head's measured shift, not a shift known to pass the task tests. No verdict changes: every file here is far above it.

Speed: blocked `llama-bench` run, empty chat, 4 threads, 128 tokens, 3 repeats per launch, 5 blocks, random order in each block, one warm-up per file per block. "Clear" means the 95 percent Welch interval excludes zero and the launch ranges do not overlap (project rule).

## Results

Speed: MEASURED, `results/session2_topk_launches.md`, raw `results/raw/session2_topk/topk_launches.jsonl` (run id topk20261207T003733). KL: MEASURED, raw `results/raw/session2_topk/kld_s2.jsonl` and `kld_st-*.txt`.

| cell | program and file | tokens/s, mean of 5 launches (range) | vs orig-k4 | mean KL (+/- SE) | same top token | perplexity (vs 11.0329 base; vs 11.04 self check) | verdict by the rule |
|---|---|---|---|---|---|---|---|
| orig-k4 (original) | official; original file | 60.5 (57.5 to 62.6) | - | 0 (self check: KL 0.0, same top 100%) | 100% | 11.04 | reference |
| orig-k3 | official; original with 3 experts (1 byte changed) | 68.4 (65.1 to 70.5) | +13.0%, clear | 0.140 +/- 0.003 | 83.0% | 11.84 (+7.4%; +7.2%) | not a candidate |
| orig-k2 | official; original with 2 experts (1 byte changed) | 76.5 (72.7 to 80.6) | +26.4%, clear | 0.617 +/- 0.010 | 65.6% | 16.32 (+47.9%; +48%) | not a candidate |
| q40-k4 (Q4_0 head) | official; main project's Q4_0-head file | 67.6 (63.7 to 70.0) | +11.7%, clear | 0.0365 (main project) | 88.0% | 11.48 (first measurement) | the reference point of the rule |
| q40-k3 | official; Q4_0-head file with 3 experts (1 byte changed) | 75.5 (71.7 to 79.8) | +24.8%, clear | 0.179 +/- 0.004 | 78.3% | 12.35 (+11.9%; +11.8%) | not a candidate |
| q40-k2 | official; Q4_0-head file with 2 experts (1 byte changed) | 86.4 (80.8 to 92.0) | +42.7%, clear | 0.660 +/- 0.010 | 62.3% | 17.12 (+55.2%; +55%) | not a candidate |

- The q40-k4 KL row is MEASURED by the main project (`results/phase3_head_kld.md`, raw `results/raw/phase3_kld.jsonl`), not in this run.
- Perplexity percentages (CALCULATED from `kld_s2.jsonl`): first against llama.cpp's own base perplexity of the original file (`ppl_base` 11.03287, the same in every row); then, as in the original README, against the self check's live 11.0445 (`ppl_q` of st-orig-self).
- q40-k4 against q40-k3: +11.7%, clear (MEASURED). So the head bytes and the expert bytes add up.
- Speed model (CALCULATED before the run, `ms = MB / 37 + 1.04`): 62.8, 70.4, 80.2, 69.9, 79.5 and 92.2 tokens/s for the six cells. Scaled to this run's baseline (60.5 instead of 62.8) that is 67.8, 77.3, 67.3, 76.6 and 88.8 against 68.4, 76.5, 67.6, 75.5 and 86.4 measured.

### Failure: fewer experts per token

Dropping one of the four experts moves the answers about 4 times more than the Q4_0 head does (KL 0.140 against 0.0365, MEASURED). The top token changes at 1 step in 6 (83.0% same top, MEASURED). Dropping two is a large change (perplexity +47.9% against llama.cpp's base, +48% against the self check; MEASURED values, CALCULATED percentages). By its rule, none of these files is a candidate for the task tests.

## Disclosures (quoted from the original README)

> - The original ran low (60.5; quiet-PC runs gave 62.8 to 64.5). Machine load before launches: median 4%, but launches 21-23 and 46 were above 30 percent (max 83); some of that was probably my own progress checks. The relative gains are what the run supports.

Without the 4 loaded launches (21 to 23 and 46), the 3-expert gain is +10.7% (95% interval +5.0 to +16.4%) instead of +13.0% (CALCULATED by an independent review from `topk_launches.jsonl`). All six comparisons stay clear. The load figure is one reading taken just before each launch, not during it.

The original README got a note at 02:49 about corrections from an independent review. In the package copy its pointer sentence is replaced by a marked line. Those corrections are applied in this document.

## What was not tested

> - Not tested: a dynamic rule (drop the 4th expert only when its routing weight is small), which should cost much less than always dropping it. That needs a graph change (direction 6) and its own KL test.

The routing weights were later measured offline (`results/session2_head.md`, section "dynamic expert drop"): they are nearly flat, so this idea was judged to have little room by arithmetic. No graph change was built and no KL test of it was run.

The short text checks `sanity_st-k3.*` and `sanity_st-k2.*` (one `llama-completion` answer per file) are in the raw folder; the exact commands that made them were not recorded.

## Files

| package path | original path (session2/) | what it is |
|---|---|---|
| `benchmarks/session2/exp_topk/speed_ab_s2.py` | `exp_topk/speed_ab_s2.py` | blocked speed runner (copy of the main repository's `benchmarks/phase3/speed_ab.py` that writes into its own folder) |
| `benchmarks/session2/exp_topk/spec_topk.json` | `exp_topk/spec_topk.json` | the cells and comparisons, declared before the run |
| `benchmarks/session2/exp_topk/kld_s2.py` | `exp_topk/kld_s2.py` | KL runner (copy of `benchmarks/phase3/kld_compare.py`) |
| `benchmarks/session2/exp_topk/run_kld.ps1` | `exp_topk/run_kld.ps1` | runs the five KL comparisons one after another |
| `benchmarks/session2/tools/gguf_set_u32.py` | `tools/gguf_set_u32.py` | makes the changed files |
| `results/session2_topk_launches.md` | `exp_topk/report_topk.md` | the speed report written by the runner (every launch) |
| `results/raw/session2_topk/` | `exp_topk/` | `topk_launches.jsonl`, `kld_s2.jsonl`, `kld_st-*.txt`, `run_topk_stdout.txt`, `run_kld_stdout.txt`, `sanity_*`, `original_README.md` |

## How to reproduce

Set up the folder layout first (`benchmarks/session2/README.md`). From the project root:

```powershell
# 1. the four changed files (commands reconstructed, see below)
# 2. speed (about 10 minutes, keep the PC idle)
python session2\exp_topk\speed_ab_s2.py session2\exp_topk\spec_topk.json
# 3. KL (needs models\variants\kld_text.txt and models\variants\kld_base_st_orig.bin)
powershell session2\exp_topk\run_kld.ps1
```

The runner writes `session2/exp_topk/topk_launches.jsonl` and `report_topk.md`; `run_kld.ps1` writes `kld_s2.jsonl` and `kld_<label>.txt`.

## Derived model files (not in the package)

SHA256 from session2's `MODEL_HASHES.md`. The commands are **reconstructed** from the tool's usage line, the log and `MODEL_HASHES.md`; the exact command lines were not recorded.

| file | bytes | SHA256 | command (from the project root) |
|---|---|---|---|
| `session2/models_topk/st-k3.gguf` | 2,472,877,152 | `8149c4ef4fd8c51e27aa9122922d412d66bc04221e1651f205ef491a566de4c0` | `python session2\tools\gguf_set_u32.py models\SmallThinker-4B-A0.6B-Instruct.Q4_0.gguf session2\models_topk\st-k3.gguf smallthinker.expert_used_count 3` |
| `session2/models_topk/st-k2.gguf` | 2,472,877,152 | `4d4adf73827c16cee397c6379f43365aea074f89bbfbbd75c8159c25486eb942` | `python session2\tools\gguf_set_u32.py models\SmallThinker-4B-A0.6B-Instruct.Q4_0.gguf session2\models_topk\st-k2.gguf smallthinker.expert_used_count 2` |
| `session2/models_topk/st-q40head-k3.gguf` | 2,412,710,496 | `cb0c7de465576bd2c38138635820c606d92e397630f3d70baf71e912f4174596` | `python session2\tools\gguf_set_u32.py models\variants\SmallThinker-4B-A0.6B-head-q4_0.gguf session2\models_topk\st-q40head-k3.gguf smallthinker.expert_used_count 3` |
| `session2/models_topk/st-q40head-k2.gguf` | 2,412,710,496 | `7c40795f5025d8b18423291e31a24b3917f155f2004fbea1a606cba8e0062220` | `python session2\tools\gguf_set_u32.py models\variants\SmallThinker-4B-A0.6B-head-q4_0.gguf session2\models_topk\st-q40head-k2.gguf smallthinker.expert_used_count 2` |

Sources: `models/SmallThinker-4B-A0.6B-Instruct.Q4_0.gguf` (SHA256 `47dfade10633c1a10cd51aa8b3bd495cefaeea6396168ddaf35fb4d8e90d7e82`) and `models/variants/SmallThinker-4B-A0.6B-head-q4_0.gguf` (SHA256 `eca48e5bbea9d9ea3e81abcab1b18fa95ef1f591396b235d5f9496dfcbb72d6c`). In each changed file exactly one byte differs from its source, at byte 752 (MEASURED, `MODEL_HASHES.md`).
