# session2: offline analyses of the output head and of expert sparsity

**Results (all offline, no timing): the certified exact fallback for the pruned head is dead (0 percent of positions certified). The SmallThinker authors' head predictor keeps the top token at only 93.6 to 94.1 percent, and adding it to the static kept list gains 0.02 to 0.17 points for 12 to 15 MB: not worth building. Dropping the 4th expert dynamically has little room, because the routing weights are nearly flat. 75.4 percent of expert neurons are off per token, which is what the replay benchmark in `results/session2_sparse.md` builds on.**

Machine: Ryzen 7 5700G, Windows 11, CPU only. Model: SmallThinker-4B-A0.6B Q4_0 (Q6_K output head, 151,936 rows x 1536). Tools built against the unmodified llama.cpp b13024 libraries. Work done on 2026-12-07, 00:20 to 01:17.

Labels: MEASURED (run here, raw file named), CALCULATED (arithmetic from measured inputs), CLAIMED (someone else says so), SOURCE-READ (read in source code, nothing run).

## The data (written by `headlab.cpp`; not a timing run)

`headlab` runs the model once and writes, per position, the reference model's top 64 token ids and logits, the log-sum-exp over the full vocabulary, the final hidden state, the expert choices and the active-neuron masks.
- **text**: the project's fixed KL text (`models/variants/kld_text.txt`), 24 pieces of 512 tokens, every position: 12,288 positions (MEASURED, `results/raw/session2_head/data_text/stdout.txt`).
- **gen**: the prompts in `prompts_gen.txt`, chat template, up to 256 greedy tokens each: 6,652 positions (MEASURED, `data_gen/stdout.txt`). The file holds 32 prompts, but the raw log shows 33 generated answers (`data_gen/stderr.txt`): the header line became one extra prompt. A correction note was added to the original README at 02:02 (quoted under "Disclosures"); `benchmarks/session2/DISCLOSURES.md` item 1 gives the likely mechanism.
- Fit half = even piece or prompt numbers, test half = odd. Results marked "test half" use the test half only.
- Check: logits recomputed from the dumped hidden state and the dequantised head match llama.cpp's logits to 7.63e-06 at most, over 3,200 logits at 400 positions (MEASURED, `results_static_65536.txt`, line SANITY).

The dumps themselves (`data_text/`, `data_gen/`: `gate.bin`, `hidden.f32`, `ref.bin`, `route.bin`, about 370 MB) are not in this package. Their sizes are listed in `run_dump_stdout.txt`.

## Question and decision rule of the two-stage head study (quoted from the original README)

When it was written: the author states about 00:20, before any data. The README file was created at 00:13:03, before the dumps (from 00:53). Its last change is the note appended at 02:01, so the file system cannot date the rule text itself; an independent review of the file times reported an earlier save at 00:19:54, before any data (not re-checked here). This rule was not applied to any result below (see the next paragraph).

> SmallThinker-4B-A0.6B reads its 191 MB output head (151,936 rows x 1536, Q6_K) for every token, 35 percent of all bytes (MEASURED, `results/opprof_summary.md`). If a cheap proxy scores all rows and only the best m rows are scored exactly, how often is the answer unchanged, and how many bytes does that read?

> For each proxy and shortlist size m, on the test half of BOTH sets (text and gen), separately:
> - **PASS (worth building a kernel):** top-1 in shortlist >= 99.9 percent AND top-40 in shortlist >= 99.0 percent AND head bytes (preview + m rescored rows at 1260 B each + certification data) <= 40 MB, on both sets. For a pca proxy with certification, the certified top-1 rate replaces the top-1 rate (the fallback makes misses exact, so the certified rate sets the fallback cost): it must be >= 95 percent for the passing m.
> - **PROMISING:** top-1 >= 99.5 percent and top-40 >= 97 percent at <= 40 MB on both sets.
> - **FAIL:** anything else.
> - The f32 sanity proxy must show top-1 >= 99.9 percent; if not, the whole run is invalid (bug), and nothing is reported as a result.
> - Speed effect of a PASS is only a CALCULATED bound until a kernel exists and is timed: bytes saved / 37 GB/s.
> - A PASS still needs the project's KL screen and the 30-question tests before any claim about answers, because a fallback-free variant (no certification) changes the answer whenever the shortlist misses.

**The proxy comparison itself (freq, clusters, pca, lop, re-quantised heads, f32 sanity) has no output file in the experiment folder. It is not reported here, and its rule was not applied.** The results below are the analyses that do have output files.

## Results

### 1. Certified exact fallback for the pruned head: dead

Static kept list v2 (65,536 rows, `results/session2_prune.md`). Every dropped row gets a rank-r int8 preview on the pca basis and a provable upper bound: preview + rounding bound + |row residual| x |hidden residual|. If the best exact kept logit beats every dropped bound, the kept winner is provably the global winner; otherwise the dropped rows are read too.

MEASURED, `results/raw/session2_head/results_static_65536.txt`, 3,000 test positions per set:

| rank r | set | top1_in (static list) | certified | fallback | mean head MB (full head 191.44) |
|---|---|---|---|---|---|
| 16 | text / gen | 99.900% / 99.633% | 0% / 0% | 100% / 100% | 193.34 |
| 32 | text / gen | 99.900% / 99.633% | 0% / 0% | 100% / 100% | 194.72 |
| 64 | text / gen | 99.900% / 99.633% | 0% / 0% | 100% / 100% | 197.49 |
| 128 | text / gen | 99.900% / 99.633% | 0% / 0% | 100% / 100% | 203.02 |

Why (quoted from the pruned-head README): "The bound's residual term (|row residual| x |h residual|) is 65 to 110, the best logit about 30, |h| about 110 (debug lines in `results_static_65536.err`). Norm-based bounds are far too loose for this head. Not a bug: the parts were printed and checked." The debug lines cover 3 positions per set and rank. See `benchmarks/session2/DISCLOSURES.md` item 4: in those lines the residual term ranges from 48.1 to 110.9 across r = 16 to 128 (65.9 to 110.9 for r = 16 and 32).

Rule: no separate rule was written before this variant's data. The code comment of this block says it was "added 2026-12-07 01:10, after the pruned-head coverage results, before running this block". The closest rule written earlier is the certification threshold above (certified top-1 >= 95 percent). At 0 percent it fails any threshold.

### 2. The SmallThinker authors' head predictor: not worth building

The SmallThinker authors publish a trained head predictor (`model_lm_head.pt`, 78,579,669 bytes, Hugging Face repository PowerInfer/SmallThinker-4BA0.6B-Instruct). As described in their source (SOURCE-READ): z = fc2 . (fc1 . h) with a rank of 128, and a vocabulary row is computed only if z > 0; every other logit is set to 0. `powerinfer_pred.py` reads the two weight matrices as raw bytes from the PyTorch zip (the pickle is never loaded) and applies them in fp32, which is the predictor's best case. All positions of both sets.

MEASURED, `results/raw/session2_head/results_powerinfer_pred.txt`:

| set | rule z > 0: top1_in | top40_in | probability kept | rows computed per token, mean (median, p95) | head MB per token, mean (incl. 11.0 MB predictor at Q4_0) |
|---|---|---|---|---|---|
| text | 93.60% | 8.94% | 86.94% | 4,990 (2,438; 15,789) | 17.3 |
| gen | 94.08% | 5.65% | 93.31% | 11,180 (5,566; 42,658) | 25.1 |

Used as a ranking proxy (rescore the m rows with the highest z), top1_in reaches 98.0% (text) and 96.4% (gen) only at m = 32,768 (52.3 MB) (MEASURED, same file).

Verdict in the session log (01:17): not worth building. **No rule was written before these data.** For reference, the numbers are far below the proxy rule above (top-1 >= 99.9 percent).

### 3. Union of the static list and the predictor: not worth building

MEASURED, `results/raw/session2_head/results_union_static_pred.txt` (offline; text = all 12,288 positions of the KL text, gen = the model's own chat answers). The online check of the same pruned head (`results/session2_prune.md`) scores only 6,120 positions and gives 99.690 percent:

| set | static list top1_in | static list + predictor top1_in | extra rows per token, mean (median, p95) | extra MB |
|---|---|---|---|---|
| text | 99.813% | 99.829% | 1,068 (105; 3,431) | 1.3 + 11.0 predictor |
| gen | 99.519% | 99.684% | 3,438 (440; 19,367) | 4.3 + 11.0 predictor |

The union gains 0.02 points (text) and 0.17 points (gen) of top1_in for 12 to 15 MB per token (CALCULATED from the rows above). The gen values include the one junk answer of `data_gen` (Disclosures); without it the static list's gen top1_in is 99.4997 percent (recomputed by an independent review, `results/session2_prune.md`). Verdict in the session log (01:17): not worth building. No rule was written before these data.

### 4. Expert sparsity statistics (`sparse_ana.cpp`)

MEASURED, `results/raw/session2_head/results_sparse.txt`, 18,940 positions read (18,907 with expert routes):
- Expert neurons off (ReLU gate <= 0), test half: **75.43%**.
- Share of all-off groups of neurons, stock order: groups of 8: 32.1%, 16: 21.9%, 32: 11.2%, 64: 6.2%. Sorted by firing rate (order fitted on the fit half): 36.7%, 26.3%, 18.4%, 12.8%. Greedy co-activation groups of 32 (fit half): 39.1%, 28.8%, 20.5%, 13.8%.
- Bytes a skip of up and down could save (170 MB per token; exact in the same weight layout; for the up skip the plain layout it needs shifts the output against the stock program, see `results/session2_sparse.md`): stock order, groups of 8: 54.6 MB; greedy groups, groups of 8: 66.5 MB; one neuron at a time: 128.2 MB (MEASURED shares x bytes, as printed).
- CALCULATED from these shares for a skip the memory layout allows (up rows in groups of 8, down in blocks of 32 neurons): about 37 MB per token in stock order and about 50 MB with permuted neurons, assuming perfect streaming. Not measured.
- Per-layer shares are in the raw file (layer 0: 97.9% off, layers 12 to 17: 58.0 to 62.5% off).

### 5. Dead end: dynamic expert drop

The idea: drop the 4th expert only when its routing weight is small (an untested follow-up of `results/session2_topk.md`). MEASURED, `results_sparse.txt`: the sorted mean routing weights of the 4 chosen experts are 0.311, 0.258, 0.225 and 0.206, nearly flat.

| threshold on the normalised weight | share of expert reads below it | routing weight they carry |
|---|---|---|
| 0.10 | 0.31% | 0.10% |
| 0.15 | 2.48% | 1.25% |
| 0.20 | 13.49% | 9.20% |
| 0.25 | 57.05% | 49.65% |

A threshold that removes many reads also removes a lot of routing weight: removing 13 percent of the expert reads drops 9 percent of the weight. Verdict in the session report: failed by arithmetic. No graph change was built, no KL test was run, and no rule was written before these data.

## Disclosures

Correction note added to the original README at 02:02 (quoted; one sentence and one clause about an unpublished, in-progress experiment are left out here and marked):

> ## Note added 2026-12-07 02:02 (correction, nothing above rewritten)
> `data_gen` holds 33 answers, not 32: headlab turned the header line of `exp_head/prompts_gen.txt` into one extra prompt (src 0; its answer is a Python script about printing lines). Every data_gen number in this file includes that one extra answer (256 of 6,652 positions at most). [sentence about an unpublished experiment left out] The effect on the gen percentages has not been recomputed here[; clause about the unpublished experiment left out].

The same applies to every gen number in this file and to the `data_gen` replay in `results/session2_sparse.md`.

From the original README (proxy list, written before data): "clu16 / clu64 (FlashHead-like clusters ...) added at about 00:30, after reading the literature summary in `research/head_shortlist_lit.md` and before any data existed". The literature summary is not in this package.

From the original README (prior expectation, CLAIMED): "Plain SVD previews were weak on an LLM in the published test that the review found (top-1 0.94 to 0.96 at rank d/8 with 12,000 rows rescored). FlashHead-style clusters on Llama-3.2-1B gave top-1 0.98 to 0.99 at 2,048 rows and 1.00 at 8,192 (English and math)."

The original README's status line still says "code written, not built or run yet" and it has no results section; the results above come from the raw files and the session log (`benchmarks/session2/DISCLOSURES.md` item 6).

## What was not tested

- The proxy comparison (no output file, see above).
- Certification with bounds that are not norm-based.
- The authors' predictor at their own precision (Q4_0 weights, Q8_0 hidden state); only fp32 was tested.
- Their runtime, and their speed claim, were not run or checked.
- A dynamic expert drop in the model.

## Files

| package path | original path (session2/) | what it is |
|---|---|---|
| `benchmarks/session2/exp_head/headlab.cpp` | `exp_head/headlab.cpp` | writes the dumps |
| `benchmarks/session2/exp_head/sparse_ana.cpp` | `exp_head/sparse_ana.cpp` | expert sparsity statistics |
| `benchmarks/session2/exp_head/powerinfer_pred.py`, `union_static_pred.py` | same names | the predictor and union analyses (numpy) |
| `benchmarks/session2/exp_head/build.ps1` | `exp_head/build.ps1` | builds headlab, headana and sparse_ana |
| `benchmarks/session2/exp_head/run_dump.ps1` | `exp_head/run_dump.ps1` | writes `data_text` and `data_gen` |
| `benchmarks/session2/exp_head/prompts_gen.txt` | `exp_head/prompts_gen.txt` | the gen prompts |
| (not included) | `exp_head/headana.cpp` | the head analysis that wrote `results_static_65536.*`; withheld, see `benchmarks/session2/DISCLOSURES.md` section 4 |
| `results/raw/session2_head/` | `exp_head/` | `results_static_65536.txt` and `.err`, `results_powerinfer_pred.txt`, `results_union_static_pred.txt`, `results_sparse.txt`, `run_dump_stdout.txt`, `data_text/stdout.txt` and `stderr.txt`, `data_gen/stdout.txt` and `stderr.txt`, `original_README.md` |

## How to reproduce

Set up the folder layout first (`benchmarks/session2/README.md`). `build.ps1` also compiles `headana.cpp`, which is not in this package, so that step fails until the file is added; `headlab` and `sparse_ana` build on their own.

Recorded (`run_dump.ps1`, writes about 370 MB):

```powershell
powershell session2\exp_head\build.ps1
powershell session2\exp_head\run_dump.ps1
#   text: HL_MODE=text HL_MAX_TOKENS=12288 HL_CHUNK=512, headlab -m <model> -f models\variants\kld_text.txt -t 8 -c 1024 -b 1024 -ub 1024
#   gen:  HL_MODE=gen HL_GEN_TOKENS=256,             headlab -m <model> -f prompts_gen.txt -t 6 -c 2048 -b 1024 -ub 1024
```

**Reconstructed** (the exact command lines were not recorded; arguments follow the tools' usage lines and the printed output; run from `session2\exp_head`; the predictor file comes from `benchmarks\session2\exp_prune\download.ps1` and numpy from `requirements.txt`):

```powershell
.\bin\sparse_ana.exe 32 4 768 data_text data_gen > results_sparse.txt
..\.venv\Scripts\python.exe -I powerinfer_pred.py ..\downloads\powerinfer_head\model_lm_head.pt data_text,data_gen > results_powerinfer_pred.txt
..\.venv\Scripts\python.exe -I union_static_pred.py ..\downloads\powerinfer_head\model_lm_head.pt ..\exp_prune\keep2_65536.txt data_text,data_gen > results_union_static_pred.txt
# headana (withheld): environment HA_KEEP=../exp_prune/keep2_65536.txt (printed in the output), HA_MAXPOS=3000 (3,000 test positions per set),
# HA_ONLY=<a value that skips the proxy comparison; not recorded>
.\bin\headana.exe ..\..\models\SmallThinker-4B-A0.6B-Instruct.Q4_0.gguf data_text data_gen > results_static_65536.txt 2> results_static_65536.err
```

`sparse_ana`'s arguments are the layer count, experts per token and neurons per expert (32, 4 and 768, as printed by headlab). Its directory order is not recorded.
