# Experiment: two-stage output head (offline recall study)

Status: code written, not built or run yet (see LOG.md for dates).

## Question
SmallThinker-4B-A0.6B reads its 191 MB output head (151,936 rows x 1536, Q6_K) for every token, 35 percent of all bytes (MEASURED, `results/opprof_summary.md`). If a cheap proxy scores all rows and only the best m rows are scored exactly, how often is the answer unchanged, and how many bytes does that read?

## Why "unchanged" can be exact
- Greedy decoding picks the top token. If the shortlist holds the true top token, and it is scored with the real Q6_K kernel, the pick is identical.
- llama.cpp's default sampler chain is penalties (off by default), top-k 40, top-p 0.95, min-p 0.05, temperature, then a random draw. Top-k 40 runs first, and every later step only sees those 40 logits (it re-normalises them) (SOURCE-READ: `common/common.h` defaults, `src/llama-sampler.cpp`). So if the shortlist holds all of the true top 40 and they are scored exactly, the sampled distribution is identical, bit for bit.
- Certification: with a low-rank preview on an orthonormal basis, each row's true logit has a provable upper bound (preview + int8 rounding bound + |row residual| x |hidden residual|). If the best exact logit in the shortlist beats every bound outside it, the shortlist provably holds the top token; otherwise fall back to the full head. Then greedy output is always identical, and only the fallback rate costs speed.

## Data (written by `headlab.exe`, unmodified b13024 libraries, 8 threads, not a timing run)
- text: the project's fixed KL text (`models/variants/kld_text.txt`), 24 pieces of 512 tokens, every position.
- gen: 32 prompts written for this test (`prompts_gen.txt`), chat template, 256 greedy tokens each.
- Fit half = even piece or prompt numbers (used to build the preview basis and the frequency list); test half = odd numbers. All results are on the test half only.

## Proxies
freq (static list of the most frequent top tokens), clu16 / clu64 (FlashHead-like clusters of about 16 or 64 rows found by spherical k-means in the pca-128 space, scored by an int8 mean row; added at about 00:30, after reading the literature summary in `research/head_shortlist_lit.md` and before any data existed; the boundary cluster is counted whole, so a shortlist of m can hold up to m + 64 rows), pca r (low-rank preview, int8 and int4), lop r (logit-optimal low-rank preview, int8), Q2_K / Q3_K / Q4_0 re-quantised heads (scored with ggml's own kernels), union of freq and pca, f32 (sanity: must be about 100 percent).

## Decision rule (written BEFORE any data exists, 2026-12-07 about 00:20 local time)
For each proxy and shortlist size m, on the test half of BOTH sets (text and gen), separately:
- **PASS (worth building a kernel):** top-1 in shortlist >= 99.9 percent AND top-40 in shortlist >= 99.0 percent AND head bytes (preview + m rescored rows at 1260 B each + certification data) <= 40 MB, on both sets. For a pca proxy with certification, the certified top-1 rate replaces the top-1 rate (the fallback makes misses exact, so the certified rate sets the fallback cost): it must be >= 95 percent for the passing m.
- **PROMISING:** top-1 >= 99.5 percent and top-40 >= 97 percent at <= 40 MB on both sets.
- **FAIL:** anything else.
- The f32 sanity proxy must show top-1 >= 99.9 percent; if not, the whole run is invalid (bug), and nothing is reported as a result.
- Speed effect of a PASS is only a CALCULATED bound until a kernel exists and is timed: bytes saved / 37 GB/s.
- A PASS still needs the project's KL screen and the 30-question tests before any claim about answers, because a fallback-free variant (no certification) changes the answer whenever the shortlist misses.

## Files
`headlab.cpp` (data writer), `headana.cpp` (analysis), `build.ps1`, `prompts_gen.txt`; results will go to `results_*.txt` with the raw stdout.

## Prior expectation from the literature (CLAIMED, see research/head_shortlist_lit.md)
Plain SVD previews were weak on an LLM in the published test that the review found (top-1 0.94 to 0.96 at rank d/8 with 12,000 rows rescored). FlashHead-style clusters on Llama-3.2-1B gave top-1 0.98 to 0.99 at 2,048 rows and 1.00 at 8,192 (English and math). So my pass rule (top-1 >= 99.9 percent at <= 40 MB) may well fail without certification; the certified fallback rate is then the number that matters.


## Note added 2026-12-07 02:02 (correction, nothing above rewritten)
`data_gen` holds 33 answers, not 32: headlab turned the header line of `exp_head/prompts_gen.txt` into one extra prompt (src 0; its answer is a Python script about printing lines). Every data_gen number in this file includes that one extra answer (256 of 6,652 positions at most). [Sentence about an unpublished, in-progress experiment removed for this package.] The effect on the gen percentages has not been recomputed here. [Clause about an unpublished, in-progress experiment removed for this package.]
