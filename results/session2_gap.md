# session2: llama-bench speed against real-text speed

**Result: for the original file, no declared comparison was clear. Real-text decode (60.3 tokens/s greedy, 60.4 sampled) was 2.7 percent below `llama-bench` (62.0) as a point estimate, and that is not clear (95% interval -7.9 to +2.5 percent). For the pruned head the gap is clear and larger: real-text greedy decode was 7.4 percent slower than its `llama-bench` speed (70.05 against 75.65). The pruned head was clearly faster than the original in all three matched pairs (+16 to +22 percent).** All MEASURED, run gap20261207T013106.

Machine: Ryzen 7 5700G, 16 GB DDR4-3200, Windows 11, CPU only. 4 threads. Run on 2026-12-07, 01:31 to 01:41. Programs and files: 6 of the 9 cells use the official llama.cpp b13024 build and the original file `models/SmallThinker-4B-A0.6B-Instruct.Q4_0.gguf` (2,472,877,152 bytes). The 3 `pr_*` cells use the patched MSVC build of `results/session2_prune.md` and the pruned file `st-prune2-65536.gguf` (2,555,714,752 bytes, 82.8 MB bigger). The generated report's title says "official b13024"; the package copy adds a marked note that 3 of its 9 cells use the patched build.

Labels: MEASURED (run here, raw file named), CALCULATED (arithmetic from measured inputs), CLAIMED (someone else says so), SOURCE-READ (read in source code, nothing run).

## When the plan was written

The author states that the reasons, cells, comparisons and outcome list below were written before the run (the pruned cells "01:15, before the first run"). The file system cannot confirm the README's text: the file was created at 00:14:55 and last saved at 01:31:53, during the counted run. What the files confirm: the declared comparisons are in `gap_ab.py` (`COMPARE`), saved at 01:30:49, before the counted run started at 01:31:06, and the launches ran in the seeded order that `gap_ab.py` gives.

## Why (from the original README)

The README's 64 tokens/s is `llama-bench` speed: random tokens, no sampling, empty chat. A user gets a chat template, a real prompt, a sampler, and an answer that grows the chat as it is written. One cold run of `llama-completion` gave 55.3 tokens/s against about 63 in `llama-bench` (MEASURED by the main project, `results/proof/smallthinker-4b-a0.6b-q4_0.log.txt`, a single run). In that log the sampling time was 21.68 ms for 96 tokens: about 0.23 ms per token, 1.4 percent of a 16 ms token (CALCULATED). So the sampler does not explain an eval rate 12 percent lower. Candidate causes named before measuring: (a) chat depth (about -5 percent at a mean depth of 190, CALCULATED from `results/opprof_summary.md`); (b) first-touch page faults of the memory-mapped output head; (c) a cold first run; (d) launch noise.

## Cells

| cell | what it measures |
|---|---|
| bench_d0 | `llama-bench -p 0 -n 128 -r 3`: the README number (random tokens, no sampling, empty chat) |
| bench_d128 | the same, started at depth 128, so the mean depth matches the real answers |
| cli_greedy | `llama-completion`, a real chat prompt (template applied, about 60 tokens), 256 tokens, `--temp 0` |
| cli_sample | the same with llama.cpp's default sampler chain, seed 42 |
| cli_nommap | cli_greedy with the model not memory-mapped (`--load-mode none`, see disclosures) |
| server_warm | `llama-server`, one warm-up request, then 3 requests of 256 tokens (greedy); value = median of the 3. **Not a clean speed:** the server inherited `LLAMA_ARG_SPEC_TYPE=ngram-simple` (see below), so n-gram self-speculation was on |
| pr_bench_d0, pr_cli_greedy, pr_cli_sample | bench_d0, cli_greedy and cli_sample with the pruned head (65,536 rows), patched program |

The value of a `llama-completion` cell is its "eval time" rate (decode only). The prompt is in `benchmarks/session2/exp_gap/prompt.txt`.

## Declared comparisons and rule (quoted from the original README)

> 1. bench_d0 against cli_greedy: the headline gap.
> 2. bench_d128 against cli_greedy: the gap left when the depth is matched (llama-bench at depth 128 with 128 tokens has a mean depth of 192; the real answer has a mean depth of about 60 + 128 = 188).
> 3. cli_greedy against cli_sample: what the default sampler chain costs (eval rate and sampling ms per token both reported).
> 4. cli_greedy against cli_nommap: does `--no-mmap` change the eval rate (page-fault hypothesis).
> 5. cli_greedy against server_warm: first answer in a fresh program against warm answers in a running server.
> 6. bench_d0 against bench_d128: the depth effect alone, inside llama-bench.
> Verdict rule from `docs/HOW_WE_MEASURE.md`: "clear" only if the 95 percent Welch interval excludes zero and the launch ranges do not overlap.

> ## What each outcome means for the project
> - If (2) is not clear and (6) is clear: the gap is the chat depth, and the honest real-text number is llama-bench at matched depth. Our attention kernel (paper 5) then also matters at short chats.
> - If (4) or (5) is clear: the gap is a cold-start effect; real users after the first answer get the warm number.
> - Two numbers are reported side by side from now on: llama-bench at an empty chat, and real-text speed (server_warm, greedy and sampled).

> ## Added 2026-12-07 01:15, before the first run
> Three cells with the pruned output head (65,536 rows, `session2/exp_prune`; patched program `session2/build/pruned/bin`, model `session2/models_prune/st-prune2-65536.gguf`): `pr_bench_d0`, `pr_cli_greedy`, `pr_cli_sample`, with warm-ups for the two new programs in every block. New declared comparisons: bench_d0 vs pr_bench_d0, cli_greedy vs pr_cli_greedy, cli_sample vs pr_cli_sample, pr_bench_d0 vs pr_cli_greedy. Purpose: report the pruned head's real-text speed (real prompt, real sampler) next to its llama-bench speed, as the owner asked for every headline number.

## Results (MEASURED, `results/session2_gap_launches.md`, raw `results/raw/session2_gap/launches.jsonl`, run id gap20261207T013106)

5 blocks, random order in each block, 45 measured launches and 25 warm-up launches (not counted). Machine load before each measured launch: median 6%, max 41% (one launch above 30%: seq 6, cli_greedy).

| cell | launches | mean tokens/s | range | ms per token |
|---|---|---|---|---|
| bench_d0 | 5 | 62.00 | 58.9 to 64.4 | 16.13 |
| bench_d128 | 5 | 61.36 | 60.1 to 62.3 | 16.30 |
| cli_greedy | 5 | 60.33 | 59.8 to 61.0 | 16.58 |
| cli_sample | 5 | 60.41 | 59.7 to 61.2 | 16.55 |
| cli_nommap | 5 | 60.88 | 59.9 to 61.6 | 16.43 |
| server_warm | 5 | 59.43 | 56.9 to 60.6 | 16.83 |
| pr_bench_d0 | 5 | 75.65 | 74.1 to 77.5 | 13.22 |
| pr_cli_greedy | 5 | 70.05 | 65.4 to 71.7 | 14.28 |
| pr_cli_sample | 5 | 71.28 | 70.3 to 72.7 | 14.03 |

Sampling time per token in the `llama-completion` cells (MEASURED): 0.264 to 0.279 ms. End-to-end rate (eval plus sampling): cli_greedy 59.36, cli_sample 59.44, cli_nommap 59.92, pr_cli_greedy 68.70, pr_cli_sample 69.90 tokens/s. Every `llama-completion` answer ran the full 256 tokens (255 eval runs each, raw `launches.jsonl`).

**server_warm is not a clean decode speed.** The test PC has the user-level environment variable `LLAMA_ARG_SPEC_TYPE=ngram-simple` (it predates the project). The runner started `llama-server` with the inherited environment, and `llama-server` reads that variable as `--spec-type`, so n-gram self-speculation (drafting from earlier text) was on in every server_warm launch (SOURCE-READ, `common/arg.cpp`; the runner discarded the server's log and did not record the environment, so the number of drafted and accepted tokens is unknown). Its 59.4 tokens/s therefore mixes decoding with drafting, and comparison 5 does not compare like with like. `llama-bench` and `llama-completion` do not read the variable, so the other cells are not affected.

| # | base | test | difference | 95% interval | verdict |
|---|---|---|---|---|---|
| 1 | bench_d0 | cli_greedy | -2.7% | -7.9 to +2.5% | not clear |
| 2 | bench_d128 | cli_greedy | -1.7% | -3.4 to +0.1% | not clear |
| 3 | cli_greedy | cli_sample | +0.1% | -1.4 to +1.7% | not clear |
| 4 | cli_greedy | cli_nommap | +0.9% | -0.5 to +2.4% | not clear |
| 5 | cli_greedy | server_warm | -1.5% | -4.5 to +1.5% | not clear (server_warm had n-gram self-speculation on; not like with like) |
| 6 | bench_d0 | bench_d128 | -1.0% | -6.2 to +4.1% | not clear |
| 7 | bench_d0 | pr_bench_d0 | +22.0% | +16.8 to +27.2% | clear |
| 8 | cli_greedy | pr_cli_greedy | +16.1% | +10.7 to +21.5% | clear |
| 9 | cli_sample | pr_cli_sample | +18.0% | +15.6 to +20.4% | clear |
| 10 | pr_bench_d0 | pr_cli_greedy | -7.4% | -11.7 to -3.1% | clear |

What the pre-declared outcome list says, applied to these verdicts:
- (2) is not clear, but (6) is not clear either, so the "gap is the chat depth" branch does not apply.
- Neither (4) nor (5) is clear, so the "cold-start effect" branch does not apply.
- The headline gap (1) itself was not clear in this run. The 55.3 tokens/s of the single proof-log run was not seen here: the lowest cli_greedy launch was 59.8.
- Real-text speed next to `llama-bench` speed, as declared: original 62.0 (`llama-bench`) against 60.3 greedy, 60.4 sampled and 59.4 (warm server, with n-gram self-speculation on, so not a clean speed); pruned head 75.7 (`llama-bench`) against 70.1 greedy and 71.3 sampled. There is no warm-server cell for the pruned head.
- 70.1 and 71.3 are decode-only rates (llama.cpp's "eval time"). The rate a user sees, eval plus sampling, is 68.7 greedy and 69.9 sampled for the pruned head (one essay prompt, 4 threads, 256 tokens, patched build).
- The same pruned file has two `llama-bench` speeds in this package: 73.7 tokens/s in run prune20261207T010456 (`results/session2_prune.md`, range 70.8 to 76.5) and 75.7 in this run gap20261207T013106 (range 74.1 to 77.5). The real-text figures above are compared with 75.7, from the same run.

The step from `llama-bench` to real text, per token (CALCULATED from the ms column): 14.28 - 13.22 = 1.06 ms for the pruned file, 16.58 - 16.13 = 0.45 ms for the original. So the pruned head loses about 0.6 ms more per token, not 1 ms. The cause was not measured. The patch's logit copy and scatter do not explain it on their own: `llama-bench` also requests logits for every generated token (SOURCE-READ, `tools/llama-bench/llama-bench.cpp`, `test_gen`), so the copy and scatter are in both numbers.

## Disclosures (quoted from the original README)

> ## Fix 2026-12-07 01:33 (no data looked at except the crash)
> The first run (`gap20261207T012458`) stopped at launch 7 (the first `cli_nommap` launch): b13024's `llama-completion` has no `--no-mmap` option ("error: invalid argument"). The same setting is `--load-mode none` in this build (from `--help`); the cell now uses it, meaning unchanged. The 7 launches of the stopped run stay in `launches.jsonl` under their run id and are not used. Rerun started 01:31 as a new run id.

The stopped run's console output is `results/raw/session2_gap/run_gap_stdout.txt` (it prints the values of launches 0 to 6, then the error). The rerun's console output is `run_gap2_stdout.txt`.

Stale text in the original files (not changed in the copies):
- `results/raw/session2_gap/original_README.md` line 3 still says "script ready (`gap_ab.py`), not run yet ... about 20 minutes, 45 launches". The counted run had 45 measured and 25 warm-up launches (70 in all) and took about 10 minutes. The original README has no results section; the results above come from the raw files and the generated report.
- The docstring of `gap_ab.py` still says `--no-mmap` for cli_nommap; the code uses `--load-mode none`, which is the no-mmap setting in b13024 (SOURCE-READ), so the meaning is unchanged.
- The fix note above is headed 01:33, but the counted run started at 01:31:06 and `gap_ab.py` was saved at 01:30:49. The author's clock times are estimates; the file times are the record.
- The original README got a note at 02:49 about corrections from an independent review. In the package copy its pointer sentence is replaced by a marked line. Those corrections are applied in this document.

## What was not tested

- Why the pruned head loses 7.4 percent (about 0.6 ms per token more than the original) between `llama-bench` and real text while the original loses no clear amount. Not measured.
- A warm `llama-server` with the pruned head.
- Prompts other than this one essay prompt, and chats longer than about 316 tokens (60-token prompt plus 256 tokens).
- Only 5 launches per cell; differences of 1 to 3 percent cannot be resolved with this run (see the intervals).

## Files

| package path | original path (session2/) | what it is |
|---|---|---|
| `benchmarks/session2/exp_gap/gap_ab.py` | `exp_gap/gap_ab.py` | the runner: cells, declared comparisons, report |
| `benchmarks/session2/exp_gap/prompt.txt` | `exp_gap/prompt.txt` | the chat prompt (written by the runner at the start of a run) |
| `benchmarks/session2/window_0124.ps1`, `window_gap2.ps1` | `window_0124.ps1`, `window_gap2.ps1` | the timing windows that launched the stopped run and the rerun |
| `results/session2_gap_launches.md` | `exp_gap/report_gap20261207T013106.md` | the report written by the runner (every launch) |
| `results/raw/session2_gap/` | `exp_gap/` | `launches.jsonl` (both run ids), `run_gap_stdout.txt`, `run_gap2_stdout.txt`, `original_README.md` |

## How to reproduce

Set up the folder layout first (`benchmarks/session2/README.md`); the pruned cells also need the patched build and `session2/models_prune/st-prune2-65536.gguf` (`results/session2_prune.md`). Recorded commands (from `window_gap2.ps1`, run from `session2\exp_gap`):

```powershell
cd session2\exp_gap
python -X utf8 gap_ab.py run          # about 10 minutes; keep the PC idle; writes launches.jsonl and report_<run id>.md
python gap_ab.py report gap20261207T013106   # rewrites the report of the published run from launches.jsonl
```

`window_gap2.ps1` also deletes the project's timing lock file at the end; that is project housekeeping, not part of the measurement.
