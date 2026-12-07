# session2: skipping inactive up rows in the experts (replay benchmark; exact only within the plain layout)

**[Added 2026-12-07 after the B0 timing run:] The speed effect below is retracted as a model speed. The built op was timed later in `llama-bench` (`results/session2_b0.md`, MEASURED, 4 threads, original file): it ran 0.153 ms per token slower than the stock path of the same program (not clear; the rule there asked for 0.40 ms faster). Inside the op the skip saves 0.141 ms against the dense op in the same layout, and the plain layout it needs costs 0.294 ms. The replay benchmark and the exactness results below stand; the CALCULATED +5 to +6 percent, 78 and 65 tokens/s do not hold in the model (`benchmarks/session2/DISCLOSURES.md` item 29).**

**Result: row-granular up skip PASSES its rule (saving 0.76 and 0.85 ms per token with today's plain dot product, on both data sets; the threshold is 0.68 ms, see the correction under "Decision rule"). Group-of-8 skip FAILS (0.60 ms on the chat set and 0.654 ms on the text set, both below 0.68). This is a replay benchmark of the memory access pattern, not a llama.cpp kernel; no model speed was measured.** For when the rule was written, see "Decision rule". **Quality: the skip itself is exact, but the op that does it needs the plain (un-repacked) up layout, and that layout shifts the output against the stock program: mean KL 0.005231, same top 96.683 percent (MEASURED, see "Exactness of the built op").**

Machine: Ryzen 7 5700G, 16 GB DDR4-3200, Windows 11, CPU only. Benchmark built against the unmodified llama.cpp b13024 ggml libraries. Run on 2026-12-07, 01:26 to 01:30, with no other heavy work running.

Labels: MEASURED (run here, raw file named), CALCULATED (arithmetic from measured inputs), CLAIMED (someone else says so).

## Idea

Each SmallThinker expert computes `down( ReLU(gate x) * (up x) )`. Where `gate x <= 0`, ReLU gives exactly 0. That neuron's up row (1536 weights, 864 bytes in Q4_0) is multiplied by zero, so it never needs to be read. Skipping it is exact against the same computation in the same weight layout: the built op gives logits files (16-bit log-probabilities of every token at every position) and texts that are byte-identical to those of the dense op on the plain (un-repacked) up weights (MEASURED, E1 under "Exactness of the built op"; E0 there shows that the dense op gives the same KL result lines and the same text as ggml's own plain path). It is not exact against the stock program, which computes the up weights with ggml's repacked Q4_0 kernel: against it the output shifts by mean KL 0.005231 and same top 96.683 percent (MEASURED, E2). The shift comes from the plain layout the op needs, not from the skipped rows.
- MEASURED (`results/raw/session2_head/results_sparse.txt`, test half of 18,940 positions): 75.4% of expert neurons are off per token.
- CALCULATED upper bound (as in the original README): the up matrices are about 85 MB of the 255 MB of experts read per token. Skipping 72.5% of them saves about 61.6 MB, or 1.66 ms per token at the measured 37 GB/s. The 72.5% matches no raw value: the raw files give 75.4% off (test half, `results_sparse.txt`), 74.7% (chat replay) and 76.5% (text replay) (`benchmarks/session2/DISCLOSURES.md` item 13).
- The open question: the skipped rows are scattered (about 3 of 4 rows per token), so the memory system may fetch much of them anyway. Only a measurement of the real access pattern answers that.

## Benchmark (`upskip_bench.cpp`)

It replays the real access pattern: the expert choices and active neurons recorded by the head study (`route.bin`, `gate.bin`, see `results/session2_head.md`), over a 680 MB buffer laid out like the model's up matrices (32 layers x 32 experts x 768 rows x 864 bytes). It uses ggml's own Q4_0 x Q8_0 dot product, 4 threads, one barrier per layer. Random bytes stand in for the weights.

Modes: `dense` (all rows of the 4 chosen experts), `sparse` (active rows only), `sparse-g8` (groups of 8 neurons, read if any is active; keeps the stock 8-row repack layout). Warm-up, then 5 rounds per mode in rotating order; median per mode. In v2 the row lists are built before the timed loop; the cost of building the list once per token is timed separately (one thread).

## Decision rule (quoted from the original README)

When it was written: the author states 01:27, before the real run. The file times show it was written while the first replay was running, before its output was read: `results_gen.txt` was created at 01:26:05 (the queued timing window started the replay right after the first real-text run stopped) and finished at 01:27:57; the text replay ran 01:27:57 to 01:29:47. The README file itself was created at 01:31:39, so the file system cannot confirm the time of the rule. No one reports having seen replay output before the rule, and the threshold comes from the 5 percent goal.

> Runs: `bin\upskip_bench.exe ..\exp_head\data_gen 3000 4` and `bin\upskip_bench.exe ..\exp_head\data_text 3000 4`, lock held, other session idle.
> Definitions:
> - `ratio` = sparse median / dense median in the same run (likewise `ratio_g8`).
> - `R` = the real model's up time per token, 2.24 ms (CALCULATED: opprof MUL_MAT_ID 6.71 ms for 255 MB of experts, up = 85 MB, same speed per byte assumed).
> - Benefit threshold, from the goal and not from the smoke numbers: a kernel is worth building if it saves at least 5% of the time per token at today's best measured speed (73.7 tok/s = 13.57 ms): **0.65 ms**.
> - Optimistic saving `S_opt = R x (1 - ratio)`: assumes a sparse kernel as efficient per row as the repacked dense kernel.
> - Stock-kernel saving `S_stock = R - (sparse median + list build / 4)`: the plain-layout dot product as it is today, which the benchmark shows directly.
>
> Verdicts (each must hold on BOTH data sets):
> - **PASS (build it in llama.cpp):** `S_stock >= 0.65 ms`.
> - **PROMISING (worth a short kernel study first, not a build):** `S_opt >= 0.65 ms`, which means ratio <= 0.71.
> - **FAIL:** otherwise.
> - The same two thresholds apply to `sparse-g8` with `ratio_g8`, with no list cost (that layout keeps the stock repack).

Correction to the quoted rule (CALCULATED): 5 percent of 13.57 ms is 0.68 ms, not 0.65 ms (0.65 ms is 4.8 percent). This document applies 0.68 ms. No verdict changes: row-granular skip still passes, by 0.08 ms (chat) and 0.17 ms (text); group-of-8 skip still fails, and its text value (0.654 ms) is now also below the threshold. With 0.68 ms the PROMISING ratio becomes about 0.70 instead of 0.71.

## Results (MEASURED, raw `results/raw/session2_sparse/results_gen.txt` and `results_text.txt`)

3,000 replayed tokens per set, 4 threads, 5 rounds per mode, median (min to max).

| set | active neurons | dense ms/token | sparse ms/token | sparse-g8 ms/token | ratio (bytes) | ratio_g8 (bytes) | list build, 1 thread |
|---|---|---|---|---|---|---|---|
| data_gen (chat answers) | 25.3% | 3.071 (3.062-3.120) | 1.462 (1.442-1.566) | 2.250 (2.230-2.283) | 0.476 (0.253) | 0.733 (0.691) | 0.063 ms |
| data_text (KL text) | 23.5% | 3.105 (3.072-3.136) | 1.373 (1.333-1.396) | 2.199 (2.124-2.221) | 0.442 (0.235) | 0.708 (0.660) | 0.059 ms |

Rule applied (CALCULATED from the MEASURED medians, R = 2.24 ms):

| set | S_stock = R - sparse - build/4 | S_opt = R x (1 - ratio) | g8: S_opt |
|---|---|---|---|
| data_gen | 0.762 ms | 1.174 ms | 0.598 ms |
| data_text | 0.852 ms | 1.250 ms | 0.654 ms |

- **Row-granular up skip: PASS** (S_stock >= 0.68 ms on both sets, by 0.08 and 0.17 ms; it also passes the 0.65 ms of the original wording). CALCULATED effect: about -0.8 ms per token, so the pruned-head file would go from 73.7 to about 78 tokens/s (+6%), the original from 61.8 to about 65 (+5%) [retracted as model speeds after the B0 timing run; see the note at the top]. Exact by construction (a row times 0 adds 0; SOURCE-READ reasoning); the speed effect was not measured in a model. The op built later gives logits files (16-bit log-probabilities at every position) and texts that are byte-identical to those of the dense op in the same plain layout (MEASURED, E1), but the plain layout it needs shifts the output against the stock program: mean KL 0.005231, same top 96.683 percent (MEASURED, E2; see "Exactness of the built op"). So the +5 to +6 percent is a replay of the memory side, not a model speed, and a speed claim for the op must carry that shift, unless the op is changed to reproduce the repacked kernel's numbers.
- Skipped rows are not free: sparse reads ran at about 15 GB/s against about 27 GB/s for dense rows in this layout (MEASURED, raw files), about 1.9 times the time per byte read. Skipping 75% of the rows still halves the up time.

### Failure: group-of-8 skip (keeps the stock repack layout)

FAIL: S_opt is 0.598 ms on data_gen and 0.654 ms on data_text, both below 0.68 ms (CALCULATED from MEASURED medians). With the original wording's 0.65 ms, data_text would pass, but the rule needs both sets, so the verdict is the same. Skipping a group of 8 rows only when all 8 neurons are off leaves too many groups to read (69.1% and 66.0% of groups active, MEASURED).

## Disclosures (quoted from the original README)

> Status: rule written 2026-12-07 01:27 local, BEFORE the real run. A 30-token smoke run of the first version WAS seen before this rule (numbers below, disclosed).

> ## Disclosed before the rule: v1 smoke run (30 tokens of data_gen, machine state not controlled, NOT a measurement)
> dense 3.287 ms/token (25.8 GB/s), sparse 1.877 (time ratio 0.571 for bytes ratio 0.275), sparse-g8 2.477 (0.754 for 0.722).

> Read honestly: with v1's smoke numbers, sparse would be PROMISING (S_opt 0.96 ms) and not PASS (S_stock about 0.36 ms), and g8 would FAIL (S_opt 0.55 ms). The 0.65 ms threshold comes from the 5% goal; the 0.71 ratio follows from it and was not tuned to the smoke value.

> - The smoke run (v1, 30 tokens) was seen before the rule; the v2 change (row lists built outside the timing) made all modes faster, sparse most (1.88 to 1.46 ms).

The smoke run's output was not kept. About "BEFORE the real run" in the status line: see "Decision rule" (written while the first replay was running, before its output was read).

The original README got a note at 02:49 about corrections from an independent review. In the package copy its pointer sentence is replaced by a marked line. Those corrections are applied in this document.

## What was not tested (quoted from the original README)

> - R is CALCULATED (MUL_MAT_ID total 6.71 ms for 255 MB, split by bytes). If the real up op is faster than that, the saving shrinks.
> - In this plain row layout the dense pass is 37% slower per byte than the real repacked kernel (3.07 vs 2.24 ms). The real build must leave the up experts un-repacked (plain Q4_0) and add a sparse op: gate first, then only active up rows. The benchmark measures that kernel's memory side directly, with ggml's own dot product, but not the op's bookkeeping inside ggml (threads splitting a list built from the gate output).
> - Random weight bytes stand in for the real ones; the kernel has no data-dependent branches, so the timing should not depend on the values.

No llama.cpp kernel was built or timed in this experiment. The op of the second bullet was built later and checked for exactness, not timed; leaving the up weights un-repacked turned out to change the numbers against the stock program (next section). The data sets inherit the issue in `benchmarks/session2/DISCLOSURES.md` item 1 (one extra generated answer in `data_gen`).

## Exactness of the built op (kernel_sparse, milestone 1; MEASURED; no speed measured)

The op of the second bullet above was built later and checked for exactness on 2026-12-07 (steps 03:55 to 04:05, one at a time, under a lock that said "NOT a timing run"; check V at 04:16).

Rules (author's times; file times where noted): the exactness rule in `results/raw/session2_kernel/original_README.md` ("Exactness rule"; the author states it was written at 02:10, before any build or test, with an amendment at 02:20) and the rule of check V (the author states 04:15:49, before it ran). That README was re-created at 04:21:15 (last written 04:24:45), so none of its times can be read from a file now. The session log (not published) holds these SHA256 values: the README at 03:55:01 `a3cf2e28796717e6f7c951e840c6a2fd2dec1a7c9ecd9a6eb581aa0674747494`, `run_tests.py` at 03:55:01 `87135eb32587e34f3aa20871dc71f19607b5853b1cd8e0efa815f4e7f0aa55a4`, the README at 04:15:49 `0f87e7114b65c707a138cb27006525a549b4c8699c97a30cc452727e74329208`. Only `run_tests.py` still matches a published file (`benchmarks/session2/kernel_sparse/run_tests.py`); the README has been extended since. File times that can be read (creation times of the originals in `session2/kernel_sparse/`): `apply_sparse.py` 02:11:15, `sparse_up.diff` 02:11:49, the build log 02:12:34, `run_tests.py` 02:21:54 and unchanged since. The first step of the test run (S0, 32 tokens) finished at 03:55:07 (`results/raw/session2_kernel/steps.jsonl`, line 5). The three check V scripts carry the time they were copied into that folder (04:18:15, after check V ran: its output files were written from 04:15:57 to 04:16:18), and the README its re-creation time (04:21:15).

What was built: a change to llama.cpp b13024 (5 files under `src/`, `benchmarks/session2/kernel_sparse/sparse_up.diff`). It keeps the SmallThinker up expert weights in ggml's plain Q4_0 layout (gate and down stay repacked) and computes up with a new op: gate first, then only the up rows whose gate value is above 0. Built with MSVC in the configuration of the other session2 builds. Like the pruned and tiered v1 builds, this build (02:12 to 02:16) downloaded the prebuilt web UI, b13024's default (its log shows "UI: embedded 295 assets"); the tests ran only `llama-perplexity` and `llama-completion` (`results/session2_sources.md`, "Build-time download"; `benchmarks/session2/README.md`, "Build notes"). The variable `LLAMA_SPARSE_UP`, read once per process, picks the computation:
- 0: stock (up repacked, ggml's MUL_MAT_ID). Its logits file is byte-identical to the one the unmodified MSVC build of b13024 writes (SHA256 `3a89c817...1d09` in `results/raw/session2_kernel/kld_base_sha256.txt` and `results/raw/session2_tier/kld_bin_sha256.txt`), so mode 0 is the stock program.
- 1: the new op, skipping inactive rows (the skip of this page).
- 2: the new op, all rows.
- 3: ggml's MUL_MAT_ID on the plain up weights.

Setup: the original Q4_0 file. llama-perplexity on the 12,288-token KL text (24 pieces of 512 tokens, batch 512, 8 threads, 6,120 scored tokens); llama-completion, 512 greedy tokens (temperature 0, seed 42, 8 threads unless noted) on `benchmarks/session2/kernel_sparse/prompt.txt`.

**1. Exact within the plain layout.**
- E1, mode 1 against mode 2: all 63 result lines of the KL comparison are identical, character for character, to the control (mode 2 against its own base file). The base logits files of modes 1 and 2 are byte-identical (SHA256 `ca667f4d...fdd9`). Same perplexity estimate (11.0590 +/- 0.43655) and the same 24 piece values. Same 512-token text, byte for byte (2,580 bytes).
- E1 with 3 threads: modes 1 and 2 give the same text, byte for byte (2,597 bytes). Both differ from the 8-thread text from byte 1,278: ggml's plain path changes with the thread count, with or without the skip.
- E0, mode 2 against mode 3: the KL result lines are identical to the control's, and the texts are the same. So the op reproduces ggml's plain-path results as far as these checks resolve. No logits file of mode 3 was written, so E0 is not a byte comparison of logits files (its KL lines go through the 16-bit base file of mode 2).
- Which op ran: the E logs cannot show it. llama.cpp's memory-fit step loads the model first and turns the op's one-time log lines into debug lines, which the `-lv 4` of the E runs does not print. Check V reran the same `llama-completion` binary (that of the G runs) for 8 tokens at `-lv 5`: mode 1 logs "computed by the sparse up op", mode 2 "computed by the dense up op", modes 0 and 3 no op line, and no log has a fallback warning (`results/raw/session2_kernel/check_v/V_lines.txt`). The perplexity runs used `llama-perplexity` from the same build, which check V did not run; for them the evidence is the timing lines that follow. In the E logs, prompt processing of the 12,288 tokens took 41.5 s in mode 1 against 51.4 s in mode 2 and 51.5 s in mode 3 (the logs' own timing lines; not a timing run).

**2. Not exact against the stock program.**
- E2, mode 1 against mode 0 (same binary): mean KL 0.005231 +/- 0.000179, median 0.001685, 99.9th percentile 0.168, maximum 0.436; same top 96.683 +/- 0.229 percent; RMS Δp 1.685 percent. Each program's own perplexity estimate: 11.0590 against 11.0251, +0.31 percent (CALCULATED; the KL-mode ratio 1.0042 also contains the effect of the base file's 16-bit storage, about 1.0011). The 512-token greedy texts differ from byte 93.
- X1 (exploratory; no rule; the author states its purpose was written before it ran, but the purpose's time, 04:03:57, is the same second in which `X1.out` and `X1.log` were created, so the files cannot order them): mode 0 with 3 threads against its own 8-thread base file: mean KL -0.000000, maximum 0.000061, same top 100.000 percent, perplexity 11.0251, the size of the control's self-comparison (maximum 0.000060). Every result line of `X1.out` (the piece table and the statistics) is identical to the unmodified build's self-comparison, `results/raw/session2_tier/kld/cmp_stock_vs_stock.txt` (which also holds one progress line). With this text and batch size the stock path does not change with the thread count, so E2 is not a work-split effect. With E0, the cause is that ggml's plain and repacked Q4_0 paths compute different numbers for the up weights. Why was not investigated (candidates, not checked: how each path quantizes the activations to 8 bits; the order of the sums inside the repacked kernel).

**3. How big, for context (not an excuse).**
- The main study's noise controls (`results/phase3_kl_controls.md`: its build with the stock attention code at 4 and at 3 threads, against 8 threads) gave mean KL 0.0045 to 0.0046 and same top 96.6 to 96.9 percent. E2 is about that size, with a different cause. By that file's rule (mean limit 0.00508, median limit 0.00187), E2 would be at the edge of the noise level: its mean (0.005231) is above the limit and inside the three-standard-error limit (0.00530); its median (0.001685) is inside. It is neither "no cost" nor "noise": for a given thread count each path gives the same answer every time, and the two paths give different answers.
- Not like for like: those controls ran one token per batch, as in generation, with another build; E2 ran 512 tokens per batch (at batch 512 the stock path did not change with the thread count, X1). The op's shift in one-token decoding was not measured by KL. The greedy texts, decoded one token at a time, differ from byte 93.
- Measured like E2 (llama-perplexity, batch 512, the same text): the tiered head against the full head gave mean KL 0.004191 and same top 99.493 percent (`results/session2_tier.md`).

**4. What it means for the speed numbers.** The CALCULATED +5 to +6 percent under "Results" is a replay of the memory side, not a model speed. A published speed claim for this op must either carry the E2 shift or come from an op that reproduces the repacked kernel's numbers (for example one that works on the repacked layout). Neither has been done. [Added 2026-12-07 after the B0 timing run:] The op's speed was measured later (`results/session2_b0.md`): 0.153 ms per token slower than the stock path at 4 threads.

Not tested: any speed (no llama-bench, no timing run) [timed later: `results/session2_b0.md`, `benchmarks/session2/DISCLOSURES.md` item 29]; the shift in one-token decoding, by KL; a task test; LoRA and the MoE cache (the op then falls back to MUL_MAT_ID with a warning, by the code; not exercised); other model architectures (they keep the stock path). The raw files are in `results/raw/session2_kernel/`; the three 1.86 GB logits files were deleted after hashing.

## Files

| package path | original path (session2/) | what it is |
|---|---|---|
| `benchmarks/session2/exp_sparse/upskip_bench.cpp` | `exp_sparse/upskip_bench.cpp` | the replay benchmark |
| `benchmarks/session2/exp_sparse/build.ps1` | `exp_sparse/build.ps1` | builds it against `tools/build/uninstrumented` (unmodified b13024) |
| `benchmarks/session2/window_0124.ps1` | `window_0124.ps1` | the timing window that ran both replays |
| `results/raw/session2_sparse/` | `exp_sparse/` | `results_gen.txt`, `results_text.txt`, `original_README.md` |
| `benchmarks/session2/kernel_sparse/` | `kernel_sparse/` | the built op as a diff against b13024, the scripts that applied it, built it, ran the exactness tests and check V, and the prompt |
| `results/raw/session2_kernel/` | `kernel_sparse/` (`out/`, `out_check/`) | logs and outputs of the exactness tests (`e_runs/`), `results.json`, `steps.jsonl`, console outputs, SHA256 of the deleted logits files, check V (`check_v/`), `original_README.md` |

## How to reproduce

Set up the folder layout first (`benchmarks/session2/README.md`). The replay needs the head-study dumps `session2/exp_head/data_gen` and `data_text` (about 370 MB, not in the package; made by `run_dump.ps1`, see `results/session2_head.md`). Recorded commands (from `window_0124.ps1`):

```powershell
powershell session2\exp_sparse\build.ps1
cd session2\exp_sparse
.\bin\upskip_bench.exe ..\exp_head\data_gen 3000 4 *> results_gen.txt
.\bin\upskip_bench.exe ..\exp_head\data_text 3000 4 *> results_text.txt
```

Keep the PC idle while it runs (about 2 minutes per set in this run).

Exactness tests of the built op (the scripts belong in `session2/kernel_sparse/`; from the project root):

```powershell
powershell session2\kernel_sparse\prepare_source.ps1
powershell session2\kernel_sparse\build_sparse.ps1
.venv\Scripts\python.exe session2\kernel_sparse\run_tests.py S0 S1 S2 S3 G1 G2 G3 G4 G5 P1 P2 P3 P4 P5 P6 P7
.venv\Scripts\python.exe session2\kernel_sparse\run_tests.py G6
.venv\Scripts\python.exe -I session2\kernel_sparse\check_v_run.py .
.venv\Scripts\python.exe -I session2\kernel_sparse\check_v_result.py session2
```

G6 runs only because G5 differed from G2 (rule in `original_README.md`). X1 has no script; its command is in `results/raw/session2_kernel/original_README.md` ("Note added"). `check_v_result.py` also appends its result to the README. Each perplexity step writes or reads a logits file of about 1.86 GB.
