# session2: the built up-skip op timed in the model (B0), `--no-repack`, and requantized experts

**Result: the built up-row skip is not faster than the stock program (B0: FAIL).**
- **In `llama-bench` (4 threads, original file) the skip ran at 62.53 tokens/s against 63.14 for the stock path of the same program. That is 0.153 ms per token slower (not clear), where the rule asked for at least 0.40 ms faster.**
- **Inside the op, skipping the inactive rows saves 0.141 ms per token at 4 threads (not clear) and 0.475 ms at 3 threads. The plain weight layout the op needs costs about as much: 0.294 and 0.534 ms.**
- **The replay benchmark of `results/session2_sparse.md` had predicted 0.76 to 0.85 ms saved. Its speeds do not carry over to the model, so they are retracted as model speeds (notes added there and in `results/session2_calc.md`).**

Also measured:
- Turning all weight repacking off (`--repack 0`, the `--no-repack` switch) costs 7.6 percent in speed (clear). It shifts the output about as much as the op's plain layout does: mean KL 0.005989 against 0.005231 (E2).
- Expert weights requantized from the Q4_0 file to Q3_K or Q2_K all fail the quality bar set before the data (best: Q3_K gate and up, mean KL 0.0636 and same top 87.71 percent, against a bar of 0.0365 and 88 percent). Because they start from Q4_0, the failure says nothing about quantizing from the original weights.
- The same timing window held S0, the first test of the server's n-gram self-speculation. It is reported with its follow-up in `results/session2_speculation.md`.

Machine: Ryzen 7 5700G, 16 GB DDR4-3200, Windows 11, CPU only. Model: SmallThinker-4B-A0.6B Q4_0 (Q6_K output head), the original file. Run on 2026-12-07: part one (KL only) at 05:20 to 05:26, the timing window at 05:28 to 05:39.

Labels: MEASURED (run here, raw file named), CALCULATED (arithmetic from measured inputs), CLAIMED (someone else says so), SOURCE-READ (read in source code, nothing run).

In the quoted rules, "the main session" is the project's other session, which coordinates the project and set some of the rules and bars.

## Background

The up-row skip: in each SmallThinker expert, `down( ReLU(gate x) * (up x) )` multiplies every up row whose gate value is not above 0 by zero. Those rows need not be read.
- A replay benchmark of the memory access pattern (`results/session2_sparse.md`) predicted a saving of 0.76 ms (chat set) and 0.85 ms (text set) per token with today's plain dot product.
- The op was then built into llama.cpp b13024 (`benchmarks/session2/kernel_sparse/sparse_up.diff`).
- The built op is exact against the dense op in the same plain layout. The plain layout shifts the output against the stock program, which computes the up weights with a repacked kernel: mean KL 0.005231, same top 96.683 percent (E2, "Exactness of the built op" there).
- Two questions were left: does the skip save time in the model, and is the plain layout's shift special to the op or what any user gets with repacking off?
- A third question came from session2's plan: can lower-precision experts cut the bytes read per token at an acceptable quality cost?

## Part one: KL only (MEASURED, raw `results/raw/session2_b0/part_one/`)

Setup (from the original README, `results/raw/session2_b0/part_one/original_README.md`):
- Every KL run uses the unmodified MSVC build of b13024, `llama-perplexity`, on the project's 12,288-token KL text: 24 pieces of 512 tokens, batch 512, 8 threads, 6,120 scored positions.
- The quantizer is the official b13024 `llama-quantize`, with `--allow-requantize` and no importance matrix.
- Environment: `LLAMA_ARG_SPEC_TYPE=ngram-simple` (the PC's user setting, not read by `llama-perplexity`; `benchmarks/session2/README.md`, "Build notes"), nothing else LLAMA_ or GGML_.
- The runner held the project's lock ("NOT a timing run").

Steps:
1. N0, the base logits file with default settings. Rule: its SHA256 must be `3a89c817...1d09`, the reference of E2, or nothing after it runs.
2. N1: `--no-repack` against N0.
3. Three variants built from the original file (base type Q4_0, output head Q6_K and token embedding Q4_0 as in the original):

   | variant | expert tensors |
   |---|---|
   | V1 | gate, up, down Q3_K |
   | V2 | gate, up Q3_K, down unchanged |
   | V3 | gate, up, down Q2_K |

4. Each variant is checked before its KL run: every non-expert tensor must have the same type, dims and data SHA256 as in the original, and every expert tensor the stated type.
5. KL of V1 to V3 against N0.

Rules (quoted from the original README, written before the data):

> **N1 (the E2 shift against switching repacking off).** Mean KL and same top are reported as printed. Interpretation, fixed now:
> - If N1's mean KL is at least 0.0026 (half of E2's 0.005231): the difference between ggml's plain and repacked paths is at least of E2's size for what any user gets with `--no-repack`. E2 then reads as a choice between two stock paths, not as an error of the op.
> - If N1's mean KL is below 0.0026: switching all repacking off moves the output less than the op's plain up path does, so E2 is not explained by this. The op's arithmetic would then be the first suspect.
>
> Either way, N1 is not the op's configuration. It does not replace E2 in any statement about the op.
>
> **V1 to V3 (bar set by the main session before the data).** A variant counts as a candidate only if both hold:
> - mean KL <= 0.0365;
> - same top >= 88 percent.
> That is the Q4_0 head's level. A pass is a strong signal. A failure is inconclusive about quantizing from the original (unquantized) weights, because requantizing Q4_0 adds error on top of error.

When the rules were written: the session log (not published) records the full SHA256 of the README and of `run_part1.py` at 05:20:17. The first step ended at 05:21 (`steps.jsonl`). The published copies have the same SHA256 values (`benchmarks/session2/DISCLOSURES.md` item 30).

Results:
- N0: the base logits file has SHA256 `3a89c8174ec66166...1d09`, as required. The program's own perplexity estimate is 11.0251 (`N0.out`). The KL runs print PPL(base) 11.0126, read from the 16-bit base file, which reads low (`benchmarks/session2/DISCLOSURES.md` item 17). The 1.86 GB file was deleted after hashing (`large_files_sha256.txt`).
- N1, all repacking off, against the stock program:

| | mean KL | median | 99.9th percentile | maximum | same top | RMS Δp | PPL ratio |
|---|---|---|---|---|---|---|---|
| N1, `--no-repack` | 0.005989 ± 0.000215 | 0.002003 | 0.197 | 0.605 | 96.503 ± 0.235 % | 1.771 % | 1.000376 ± 0.001818 |
| E2 for comparison (the op's plain up path) | 0.005231 ± 0.000179 | 0.001685 | 0.168 | 0.436 | 96.683 ± 0.229 % | 1.685 % | 1.004211 ± 0.001686 |

By the rule, N1's mean KL is at least 0.0026. So the difference between ggml's plain and repacked paths is of E2's size for any user who turns repacking off. E2 reads as a choice between two stock computation paths, not as an error of the op. N1 changes more weights than the op (attention, gate, up and down all plain), and its shift is slightly larger.

- V1 to V3: each passed the tensor check (0 problems each, `steps.jsonl`, `verify_*` lines). Expert bytes per token are CALCULATED: the original reads 254.8 MB of expert weights per token, 4 of 32 experts, one eighth of the 2,038.4 MB in the file.

| variant | expert MB per token | mean KL | median | maximum | same top | PPL ratio | bar |
|---|---|---|---|---|---|---|---|
| V1: gate, up, down Q3_K | 194.6 (60.2 less) | 0.100597 ± 0.001942 | 0.055810 | 3.242 | 85.098 ± 0.455 % | 1.010011 ± 0.007001 | fails both |
| V2: gate, up Q3_K, down Q4_0 | 214.7 (40.1 less) | 0.063612 ± 0.001343 | 0.032541 | 2.109 | 87.712 ± 0.420 % | 1.013384 ± 0.005455 | fails both (same top 0.29 points short) |
| V3: gate, up, down Q2_K | 148.6 (106.2 less) | 0.323743 ± 0.005600 | 0.197693 | 7.019 | 73.905 ± 0.561 % | 1.168568 ± 0.014000 | fails both |

- No variant is a candidate. V2 comes closest, but its mean KL is 1.7 times the bar.
- For scale, top-3 experts (`results/session2_topk.md`) cut 63.8 MB per token at mean KL 0.140. V1 cuts 60.2 MB at 0.101, only slightly better per byte saved.
- As the rule says, the failure is inconclusive about experts quantized from the original weights. That needs a download, which only the owner can approve, and was not done. No importance matrix was used.
- Speeds a passing variant would have had (CALCULATED by the speed model `ms = MB/37 + 1.04`, not timed): on the original file V1 69.8, V2 67.3, V3 76.5 tokens/s; on the pruned file V1 85.7, V2 81.9, V3 95.9.

## B0: the built op in llama-bench (MEASURED, raw `results/raw/session2_b0/`)

Setup (from the original README, `results/raw/session2_b0/original_README.md`):
- Every launch is `llama-bench -p 0 -n 128 -r 3 -o json` with the cell's thread count, on the original file. The value is the median of the 3 repeats in generated tokens per second.
- Programs:
  - SP, the sparse build (b13024 plus `sparse_up.diff`, MSVC), where `LLAMA_SPARSE_UP` picks the path: 0 stock, 1 the op with the skip, 2 the op without the skip;
  - ST, the unmodified MSVC build.

| cell | program | `LLAMA_SPARSE_UP` | threads | extra |
|---|---|---|---|---|
| b_m0_t4 | SP | 0 (stock path) | 4 | |
| b_m1_t4 | SP | 1 (sparse op) | 4 | |
| b_m2_t4 | SP | 2 (dense op) | 4 | |
| b_m0_t3, b_m1_t3, b_m2_t3 | SP | 0, 1, 2 | 3 | |
| b_m0nr_t4 | SP | 0 | 4 | `--repack 0` |
| b_st_t4 | ST | unset | 4 | |

- `LLAMA_SPARSE_UP`, `LLAMA_PRUNED_HEAD` and `LLAMA_ARG_REPACK` were removed from every launch's environment, then `LLAMA_SPARSE_UP` was set as in the table. The recorded environments show only that and the PC's `LLAMA_ARG_SPEC_TYPE`, which `llama-bench` does not read.
- 5 blocks. Each block starts with one warm-up launch per program (not counted), then all 8 cells and the 3 S0 server launches in random order (seed 2026120705).

Rules (quoted from the original README, written before the data):

> **B0 decision** (gates the main session's 30-question tests in mode 1). B0 passes if all hold:
> - b_m1_t4 is at least 0.40 ms per token faster than b_m0_t4 (CALCULATED from the means);
> - the 95% Welch interval of the difference in tokens/s excludes 0;
> - the ranges of the 5 launches do not overlap.
>
> 0.40 ms is about half of the replay's 0.762 ms, the least I consider worth a quality cost of KL 0.005231. If b_m1_t3 against b_m0_t3 passes while 4 threads do not, that is reported, but the decision stays with 4 threads.

When the rules were written: the session log records the SHA256 of the README, `prompts.json` and `b0_window.py` at 05:27:29. The window started at 05:28:20. The published copies have the same SHA256 values (`benchmarks/session2/DISCLOSURES.md` item 30).

Validity:
- The window ran under the project's lock ("TIMING"); the project's other session (which coordinates the project) and the author ran nothing in between. This rests on the two sessions' records; the load readings agree with it.
- Machine load before the 55 measured launches: median 6 percent, maximum 23 percent. Only the first warm-up began higher (77 percent, right after the author's last commands), and it is not counted.

| cell | mean tokens/s | SD | min to max | ms per token |
|---|---|---|---|---|
| mode 0, stock path, 4 threads | 63.14 | 0.38 | 62.5 to 63.4 | 15.839 |
| mode 1, sparse op, 4 threads | 62.53 | 0.94 | 61.9 to 64.2 | 15.992 |
| mode 2, dense op, 4 threads | 61.99 | 1.25 | 60.6 to 63.1 | 16.132 |
| mode 0, 3 threads | 59.80 | 0.69 | 58.9 to 60.5 | 16.721 |
| mode 1, 3 threads | 59.60 | 1.08 | 58.2 to 60.6 | 16.779 |
| mode 2, 3 threads | 57.95 | 0.77 | 56.9 to 58.9 | 17.255 |
| mode 0, `--repack 0`, 4 threads | 58.36 | 1.60 | 56.4 to 59.9 | 17.136 |
| unmodified MSVC build, 4 threads | 62.56 | 1.28 | 61.0 to 63.7 | 15.986 |

**Decision by the rule: FAIL.**
- Mode 1 against mode 0 at 4 threads: −0.60 tokens/s, −1.0 percent (95 percent interval −2.8 to +0.9, ranges overlap). That is 0.153 ms per token slower, not 0.40 ms faster.
- At 3 threads: −0.3 percent (−2.6 to +1.9).
- So the main project's 30-question tests in mode 1 were not run.

Reported, no rule (ms differences CALCULATED from the means):
- **The skip inside the op** (mode 1 against mode 2): 0.141 ms saved at 4 threads (+0.9 percent, interval −1.8 to +3.5, not clear) and 0.475 ms at 3 threads (+2.8 percent, +0.4 to +5.2, ranges overlap).
- **The plain layout's cost** (mode 2 against mode 0): 0.294 ms at 4 threads (−1.8 percent, not clear) and 0.534 ms at 3 threads (−3.1 percent, interval −4.9 to −1.3, ranges not overlapping: clear).
- Net against the stock path: −0.153 ms at 4 threads and −0.058 ms at 3 threads.
- **`--repack 0` costs 7.6 percent**: 1.298 ms per token at 4 threads (interval −10.7 to −4.5 percent, clear).
- **Binary parity:** mode 0 of the sparse build against the unmodified build, +0.9 percent (−1.6 to +3.4, not clear). The switch itself costs nothing measurable.
- **Threads:** 4 threads beat 3 in every mode, by 4.9 to 7.0 percent in tokens/s (clear in all three).
- The greedy-text logs of the kernel tests (single launches, 8 threads, not a timing run) showed mode 1 at 19.22 ms per token against 19.97 for mode 0 (`results/raw/session2_kernel/e_runs/G2.log`, `G3.log`). That 0.75 ms is not reproduced at 3 or 4 threads.

## Retraction of the replay-based skip speeds

Two earlier pages turned the replay benchmark's saving into model speeds. They are retracted as model speeds:
- `results/session2_sparse.md`: a CALCULATED saving of about 0.8 ms per token, the pruned file from 73.7 to about 78 tokens/s and the original from 61.8 to about 65 ("+5 to +6 percent").
- `results/session2_calc.md`: the two rows of its first-principles table that use the row-granular up skip (486 MB, 70.5 tokens/s; 306 MB, 107.4 tokens/s with a head preview).

Why: B0 timed the built op in the model (MEASURED above). It was 0.153 ms per token slower than the stock path, not 0.76 to 0.85 ms faster. The skip saves 0.141 ms inside the op at 4 threads, and the plain layout it needs costs 0.294 ms.

What stands: the replay benchmark as a measurement of memory access, and the exactness results of the built op. Both pages carry a marked note at the place of each claim (`benchmarks/session2/DISCLOSURES.md` item 29). The error was found by session2's own timing run.

## What this means

1. The up-row skip as built is not a speed lever: the skip's real saving (0.14 to 0.48 ms) is smaller than the replay's and about equal to the cost of the layout it needs.
2. The replay-based speeds in this package are retracted as model speeds (section above). The replay itself and the exactness results stand.
3. A skip worth building would have to work on the repacked layout (no layout cost, and no KL shift against the stock program). Its saving would likely be near the in-op saving measured here, but it would use a different kernel, so that is not measured. Not attempted.
4. `--no-repack` is not a free switch: 7.6 percent slower, and the output shifts by about E2's size.
5. Lower-precision experts made from the Q4_0 file are not usable. Experts quantized from the original weights remain untested and need the owner's approval for the download.

## Not tested

- The op at other thread counts (8 threads only in the earlier logs, single launches), in `llama-server`, or with the pruned file.
- Experts quantized from the original weights, with or without an importance matrix.
- The speed of the requantized variants (only CALCULATED).

## Files

| package path | original | what |
|---|---|---|
| `benchmarks/session2/exp_nr_quant/run_part1.py` | `exp_nr_quant/run_part1.py` | part one: N0, N1, build and check V1 to V3, KL (takes and deletes the project's lock) |
| `benchmarks/session2/exp_b0/b0_window.py` | `exp_b0/b0_window.py` | the timing window: plan, smoke, run, report |
| `benchmarks/session2/exp_b0/prompts.json` | `exp_b0/prompts.json` | the warm-up and the three S0 prompts |
| `results/raw/session2_b0/part_one/` | `exp_nr_quant/` | `original_README.md`, `steps.jsonl`, `results.json`, the KL outputs and logs (`N0`, `N1`, `V1` to `V3`), the quantizer outputs and logs (`build_V1` to `build_V3`), `large_files_sha256.txt` |
| `results/raw/session2_b0/` | `exp_b0/` | `original_README.md`, `launches.jsonl` (65 launches: 10 warm-ups, 40 B0, 15 S0), `report_b020261207T052820.md`. The 15 server logs of the S0 launches are with the speculation sweep in `results/raw/session2_speculation/server_logs/`; the B0 launches ran `llama-bench`, whose output is in `launches.jsonl` |

## How to reproduce

Set up the folder layout first (`benchmarks/session2/README.md`). Inputs:
- the unmodified MSVC build `session2/build/stock` (`benchmarks/session2/exp_tier/build_stock.ps1`, plus `llama-bench` in its target list: item 18 in `benchmarks/session2/DISCLOSURES.md`);
- the sparse build `session2/kernel_sparse/build` (`benchmarks/session2/kernel_sparse/prepare_source.ps1`, then `build_sparse.ps1`);
- the KL text `models/variants/kld_text.txt`;
- the official b13024 release in `tools/llama.cpp-b13024/`.

Part one writes a 1.86 GB logits file and three model files of 1.6 to 2.2 GB. Keep the PC idle during the window (about 11 minutes).

```powershell
# from the project root; any Python 3 (the runs used Python 3.13; standard library only)
python -I session2\exp_nr_quant\run_part1.py session2
python -I session2\exp_b0\b0_window.py plan
python -I session2\exp_b0\b0_window.py smoke
python -I session2\exp_b0\b0_window.py run
```
