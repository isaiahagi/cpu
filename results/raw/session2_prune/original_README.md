# Experiment: pruned-vocabulary output head (keep N of 151,936 head rows, byte for byte)

Status: rules written 2026-12-07 about 00:45 local, BEFORE any coverage, speed or KL data for this idea existed.

## Idea
The output head is 151,936 rows x 1536 in Q6_K: 191 MB, about 35 percent of the bytes read per generated token (MEASURED, `results/opprof_summary.md`; 5.13 ms of a 15.77 ms graph). Much of SmallThinker's vocabulary is tokens an English or code answer almost never uses (CJK and other scripts, rare words). Keep only N rows. The kept rows are copied byte for byte, so each kept token's logit is computed from the same bytes by the same kernel and is bit-identical to the full head. Dropped tokens get logit -inf (they can never be produced).

What stays exactly the same (reasoning, checked by the online test below):
- Greedy output, at every step where the full model's top token is kept.
- Default sampled output, at every step where the full model's top-40 tokens are all kept (the default chain runs top-k 40 first; every later step sees only those 40 logits).
What changes: whenever the full model's top choice is a dropped token. That is the quality cost, and it is countable.

## Calculated speed (model ms = MB / 37 + 1.04; written before any data)
Row = 1260 B. Head MB = N x 1260 / 1e6.
| N kept | head MB | MB per token | tokens/s (CALCULATED) |
|---|---|---|---|
| 151,936 (full) | 191.4 | 551 | 62.8 |
| 49,152 | 61.9 | 421.5 | 80.5 |
| 32,768 | 41.3 | 401 | 84.2 |
| 24,576 | 31.0 | 390.6 | 85.5 |
| 16,384 | 20.6 | 380 | 88.3 |
| 8,192 | 10.3 | 370 | 90.6 |
Stacked with expert top-3 (-64 MB): N = 32,768 about 98 tokens/s, N = 16,384 about 104 (CALCULATED, two lossy changes).

## How the kept set is chosen (`build_keep.py`)
Token counts on text that is not in any test set: instruction/response English (Alpaca, Dolly), GSM8K train split, Python standard library sources, llama.cpp sources (without the two docs that are in the KL text). Score = max over the four domains of the token's share in that domain. Always kept: all special/control tokens and the 256 single-byte tokens.

## Measurements and decision rule (written before data)
1. Offline coverage (`cover.py`, no model run) on the head-study dumps: `data_text` (the project's 12,288-token KL text, every position) and `data_gen` (32 chat prompts, 256 greedy tokens each). All positions count as held out, because the kept set comes from other text.
2. Online check with the patched program: `llama-perplexity` against the stored reference logits must show "same top" equal to the offline top1_in on the same text (within rounding of ties). If not, the patch is wrong and no speed result is reported.
3. Speed: blocked llama-bench run (same rules as every speed test), the pruned file against the same file with the pruned head switched off (`LLAMA_PRUNED_HEAD=0`, same program), plus the official program on the original file as a reference cell.
4. KL divergence is NOT meaningful here (any dropped token with nonzero reference probability gives infinite KL), so the quality numbers are top1_in, top40_in, the dropped probability mass and next_in, and then the 30-question task tests.

- **Candidate (worth the task tests and a report as "pruned head, N tokens"):** the smallest tested N with top1_in >= 99.9 percent AND top40_in >= 99.0 percent on BOTH sets.
- **Usable only with a stated cost:** top1_in >= 99.5 percent on both sets (greedy differs at up to 1 step in 200).
- **Fail:** anything worse.
- Whatever passes, it is reported as an English and code head: the dropped tokens are mostly other scripts, so the model can no longer answer in, for example, Chinese. That is a cost of this variant, stated with every speed number.

## Results so far (2026-12-07 00:47-01:05)

### Patch and build
`apply_patch.py` on a copy of b13024 (`session2/src/llama.cpp-b13024-pruned`), built with `build_pruned.ps1` (same configuration as the project's own builds). Files: `tools/gguf_add_pruned_head.py` adds tensor `output.pruned` (kept rows, byte copies, hash-checked) and metadata `pruned_head.ids`; everything else in the file is unchanged.

### Offline coverage (MEASURED with `cover.py` on the head-study dumps; text = 12,288 positions, gen = 6,652 greedy steps from 32 chat prompts)
List v1 = corpus frequency only. List v2 = v1 plus every ASCII token without a letter or digit (5,856 tokens) forced in. **v2 was made after I looked at what v1 missed on the gen set** (runs of spaces/newlines and punctuation, for example two spaces + two newlines, `]` + two newlines, `.")` + newline). It is a generic token class, not a list of the missed tokens, but the gen-set numbers for v2 are not fully independent of that look.

| list | rows kept | head MB | text top1_in | text top40_in | text dropped mass (mean) | gen top1_in | gen top40_in | gen dropped mass (mean) |
|---|---|---|---|---|---|---|---|---|
| v1 | 8,192 | 10.3 | 91.74% | 3.5% | 9.5% | - | - | - |
| v1 | 16,384 | 20.6 | 95.59% | 11.6% | 5.3% | - | - | - |
| v1 | 32,768 | 41.3 | 98.19% | 28.4% | 2.4% | 94.9% (partial) | 11.1% | 5.1% |
| v1 | 65,536 | 82.6 | 99.74% | 70.9% | 0.48% | 98.45% (partial) | 54.8% | 1.5% |
| v2 | 32,768 | 41.3 | 98.40% | 42.0% | 1.7% | 95.51% | 15.5% | 4.6% |
| v2 | 49,152 | 61.9 | 99.45% | 63.8% | 0.60% | 98.17% | 33.4% | 1.8% |
| **v2** | **65,536** | **82.6** | **99.81%** | **84.3%** | **0.21%** | **99.52%** | **59.5%** | **0.49%** |
| v2 all ASCII | 94,779 | 119.4 | 99.98% | 74.5% | 0.08% | 99.47% | 58.3% | 0.61% |

- The model's own chat output uses non-ASCII tokens (emoji, Unicode punctuation) often enough that even every pure-ASCII token (94,779 rows) keeps the top token at only 99.47% of gen steps.
- By the rule written before the data: no list is a **candidate** (top40_in is far below 99.0%; the strict top-40 test counts junk tail tokens, but the rule is the rule). **v2 65,536 is "usable only with a stated cost"** (top1_in >= 99.5% on both sets: 99.81% and 99.52%). Cost: about 1 greedy step in 200 of chat output picks a different token than the full model (the best kept token instead), mean dropped probability 0.5% per step, and no Chinese or other non-Latin output. For comparison (main session, `results/phase3_head_kld.md`): the Q4_0 head changes the top token at 12% of steps, the Q5_K head at 4.7%.

### Online check (MEASURED; same patched program, head off vs on, same file)
`llama-perplexity` on the KL text, batch 512, 8 threads. Reference = the same program and file with `LLAMA_PRUNED_HEAD=0` (`kld/base_p2off.bin`). Pruned head on: **same top 99.690 +/- 0.071 percent**. The offline prediction for exactly these positions (pos 256 to 510 of each piece, 6,120 positions) was **99.690 percent (19 misses)**: the kept logits are bit-identical, and the only changes come from dropped tokens. KL and perplexity are infinite by construction (dropped tokens have probability 0), so they are not reported.
### Speed (MEASURED, `report_prune.md`, run id prune20261207T010456, lock held, machine load median 6%, max 20%)
llama-bench, empty chat, 4 threads, tg128, 3 repeats per launch, 5 blocks, comparisons declared in `spec_prune.json` before the run.
| cell | tokens/s mean (range) | vs reference |
|---|---|---|
| official program, original file | 61.8 (59.5 to 64.4) | - |
| patched program, pruned file, head OFF | 61.9 (59.3 to 63.4) | +0.0%, not clear (the build and the extra tensor cost nothing) |
| patched program, pruned 65,536 rows, head ON | **73.7 (70.8 to 76.5)** | **+19.2% (interval +13.9 to +24.5%), clear** |
| patched program, pruned 32,768 rows (list v1), head ON | 81.6 (79.7 to 82.6) | +32.0%, clear (quality fails the rule) |
CALCULATED, scaled to this run's baseline (61.8 measured vs 62.8 modelled): 75.8 for 65k (measured 73.7, 3% lower) and 82.9 for 32k (measured 81.6). The extra 0.5 ms or so per token may be the host-side spreading of the logits plus the synchronisation; not measured separately.

### Certified exact fallback: dead (MEASURED offline, `exp_head/results_static_65536.txt`)
Idea: keep the 65k rows exact, give every dropped row a rank-r preview with a provable upper bound, read the dropped rows only when the bound cannot prove the kept winner. Result on 3,000 held-out positions per set: **0% certified at r = 16, 32, 64 and 128**. The bound's residual term (|row residual| x |h residual|) is 65 to 110, the best logit about 30, |h| about 110 (debug lines in `results_static_65536.err`). Norm-based bounds are far too loose for this head. Not a bug: the parts were printed and checked.

- A first check against the official program's reference (`online_p2_65536.txt`) gave same top 96.29%: that mixes the head change with the difference between the official build and my build (perplexity 11.044 vs 11.025 for the unpruned model), the same size as the project's noise controls (96.6 to 97.0%). Not used.


## Note added 2026-12-07 02:02 (correction, nothing above rewritten)
`data_gen` holds 33 answers, not 32: headlab turned the header line of `exp_head/prompts_gen.txt` into one extra prompt (src 0; its answer is a Python script about printing lines). Every data_gen number in this file includes that one extra answer (256 of 6,652 positions at most). [Sentence about an unpublished, in-progress experiment removed for this package.] The effect on the gen percentages has not been recomputed here. [Clause about an unpublished, in-progress experiment removed for this package.]

## Note added 2026-12-07 02:49
[Sentence replaced for this package: the corrections from the read-only review that concern this experiment are applied in the package's results files and listed in benchmarks/session2/DISCLOSURES.md; nothing above was rewritten.] Statements here that a rule was written before its data are the author's word unless a spec file confirms them.
