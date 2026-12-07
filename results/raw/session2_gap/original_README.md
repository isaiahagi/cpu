# Experiment: llama-bench speed against real-text speed (direction 2)

Status: script ready (`gap_ab.py`), not run yet. Needs the timing lock (about 20 minutes, 45 launches).

## Why
The README's 64 tokens/s is `llama-bench` speed: random tokens, no sampling, empty chat. A user gets a chat template, a real prompt, a sampler, and an answer that grows the chat as it is written. One cold run of `llama-completion` gave 55.3 tokens/s against about 63 in `llama-bench` (MEASURED by the main session, `cpu-repo/results/proof/smallthinker-4b-a0.6b-q4_0.log.txt`, a single run). In that log the sampling time was 21.68 ms for 96 tokens, about 0.23 ms per token or 1.4 percent of a 16 ms token (CALCULATED), and it is printed apart from the eval time. So the sampler does not explain an eval rate that is 12 percent lower. Candidate causes, before measuring: (a) depth: the real answer is written at a mean depth of about 190 tokens of chat, and the attention step costs about 4.7 microseconds per token of depth at 4 threads (CALCULATED from `results/opprof_summary.md`: 0.36 ms at 0, 10.0 ms at 2048), so about +0.9 ms per token, or -5 percent at 190; (b) first-touch page faults of memory-mapped weights (the Q6_K head is not repacked on AVX2 in b13024, SOURCE-READ `ggml/src/ggml-cpu/repack.cpp`, so it stays memory-mapped; the Q4_0 experts and attention weights are repacked into ordinary memory at load time); (c) a cold first run in general; (d) launch noise (it was one run).

## Declared comparisons (written before the run)
1. bench_d0 against cli_greedy: the headline gap.
2. bench_d128 against cli_greedy: the gap left when the depth is matched (llama-bench at depth 128 with 128 tokens has a mean depth of 192; the real answer has a mean depth of about 60 + 128 = 188).
3. cli_greedy against cli_sample: what the default sampler chain costs (eval rate and sampling ms per token both reported).
4. cli_greedy against cli_nommap: does `--no-mmap` change the eval rate (page-fault hypothesis).
5. cli_greedy against server_warm: first answer in a fresh program against warm answers in a running server.
6. bench_d0 against bench_d128: the depth effect alone, inside llama-bench.
Verdict rule from `docs/HOW_WE_MEASURE.md`: "clear" only if the 95 percent Welch interval excludes zero and the launch ranges do not overlap.

## What each outcome means for the project
- If (2) is not clear and (6) is clear: the gap is the chat depth, and the honest real-text number is llama-bench at matched depth. Our attention kernel (paper 5) then also matters at short chats.
- If (4) or (5) is clear: the gap is a cold-start effect; real users after the first answer get the warm number.
- Two numbers are reported side by side from now on: llama-bench at an empty chat, and real-text speed (server_warm, greedy and sampled).

## Added 2026-12-07 01:15, before the first run
Three cells with the pruned output head (65,536 rows, `session2/exp_prune`; patched program `session2/build/pruned/bin`, model `session2/models_prune/st-prune2-65536.gguf`): `pr_bench_d0`, `pr_cli_greedy`, `pr_cli_sample`, with warm-ups for the two new programs in every block. New declared comparisons: bench_d0 vs pr_bench_d0, cli_greedy vs pr_cli_greedy, cli_sample vs pr_cli_sample, pr_bench_d0 vs pr_cli_greedy. Purpose: report the pruned head's real-text speed (real prompt, real sampler) next to its llama-bench speed, as the owner asked for every headline number.

## Fix 2026-12-07 01:33 (no data looked at except the crash)
The first run (`gap20261207T012458`) stopped at launch 7 (the first `cli_nommap` launch): b13024's `llama-completion` has no `--no-mmap` option ("error: invalid argument"). The same setting is `--load-mode none` in this build (from `--help`); the cell now uses it, meaning unchanged. The 7 launches of the stopped run stay in `launches.jsonl` under their run id and are not used. Rerun started 01:31 as a new run id.

## Note added 2026-12-07 02:49
[Sentence replaced for this package: the corrections from the read-only review that concern this experiment are applied in the package's results files and listed in benchmarks/session2/DISCLOSURES.md; nothing above was rewritten.] Statements here that a rule was written before its data are the author's word unless a spec file confirms them.

## Note added 2026-12-07 03:33:56 (after an independent review, 2026-12-07 [heading reworded for this package]; nothing above rewritten)
server_warm is not a clean decode speed: gap_ab.py starts llama-server with the inherited environment, and the test PC has the user-level variable LLAMA_ARG_SPEC_TYPE=ngram-simple (it predates the project), which llama-server reads as --spec-type, so n-gram self-speculation was on in every server_warm launch (SOURCE-READ, common/arg.cpp; the server log was discarded and the environment was not recorded, so drafted and accepted token counts are unknown). Its 59.4 tokens/s mixes decoding and drafting, and comparison 5 (cli_greedy vs server_warm) does not compare like with like. llama-bench and llama-completion do not read the variable.
