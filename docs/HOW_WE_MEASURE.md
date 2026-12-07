# How we measure

Speed numbers are easy to get wrong. This page lists the rules every result in this repository follows, the tools that apply them, and the traps we fell into.

## The rules

1. **A quiet machine.** Other programs change the result. We learned in Phase 3 that Roblox Studio drawing on the integrated graphics, or a large download, each cut the PC's memory read speed by about 40 percent ([measurement](../results/phase3_pc_noise.md)). Before a timing run we close other programs, check the memory speed with `benchmarks/membw` (about 41 GB/s on this PC when quiet), and the runner records the whole-machine processor load before every launch.
2. **One launch, one program run.** A "launch" starts the program fresh, runs the test and exits. Nothing is shared between launches except the files on disk.
3. **A throwaway warm-up.** The first launch of a model pays for reading it from disk, so each block starts with one warm-up per program and model that is never counted.
4. **Blocked, random order.** The run is split into blocks. In every block each setting is measured once, in a fresh random order (the seed is in the spec). This stops slow drifts (heat, background activity, disk cache) from favouring whichever setting happened to run last.
5. **Repeats inside a launch, median across them.** A launch repeats the test several times (usually 3) and we keep its median. Between launches we report the mean, the median, the spread and the lowest and highest value.
6. **Comparisons are declared before the run.** The list of "A against B" comparisons is in the spec file (for example `benchmarks/phase3/spec_kernel_st.json`) before any data exists. We do not go looking for a comparison that looks good afterwards.
7. **A difference is "clear" only if two things hold:** the 95 percent Welch interval of the difference excludes zero, and the ranges of the two groups of launches do not overlap. We also print an exact rank-test p value. With only 3 or 4 launches per setting, effects under about 10 percent cannot be judged.
8. **Labels.** A number is MEASURED (we ran it, the raw data is in `results/`), CALCULATED (arithmetic from measured numbers, with the steps shown), or CLAIMED (someone else says so and we did not check). Nothing is called "confirmed" without a direct measurement.
9. **Keep the raw data.** Every launch is one line in a `results/raw/*_launches.jsonl` file with its settings, every repeat, and its start and end time.
10. **A second reader before publishing.** Papers are checked against the raw data by someone who did not write them.

## Tools

| Tool | What it does |
|---|---|
| `benchmarks/membw` | How fast the processor can read memory, by thread count. |
| `benchmarks/phase3/speed_ab.py` | The blocked, randomized speed runner (rules 2 to 7) for `llama-bench`. |
| `benchmarks/phase3/model_survey.py` | A thread sweep for each model, then `speed_ab.py` on all of them. |
| `benchmarks/phase3/kld_compare.py` | How far a change moves a model's answers (KL divergence and top-word agreement) using llama.cpp's own tool. |
| `benchmarks/phase3/verify_curve.py` | What it costs to check N tokens at once compared with 1 token (for speculative decoding). |
| `benchmarks/phase3/sparsity_meter.cpp` | How many expert neurons are off, and how alike neighbouring tokens' experts are. |
| `benchmarks/phase3/make_proof.py` | A real CPU-only run, logged in full and rendered as an image. |
| `benchmarks/quality/` | Question-answering quality (GSM8K, HumanEval, IFEval). |

## Traps we fell into

- **Background programs.** See rule 1.
- **Unblocked order.** In an early test all runs of one setting came first and the other setting second. The result depended on the order. Rule 4 fixes it.
- **Noise of a model that picks experts.** Mixture-of-experts models such as SmallThinker choose a few experts per token. A tiny rounding difference can change a close choice, so even harmless changes (a different thread count) move the model's answers by a KL divergence of about 0.005. A change is only worth worrying about if it moves the answers clearly more than that noise level ([how we found it](../results/phase3_fa_off_kld.md)).
- **`llama-bench` does not sample.** It feeds random next tokens and skips the step that picks the next word (read in the llama.cpp source). Real chat speed can be a little lower than the benchmark speed. We have not measured that gap yet.
- **Model files that load but print nonsense.** One community ternary file ran fast and wrote garbage. A speed number for such a file means nothing, so every model gets at least a short quality check.
- **Calculated numbers that sound measured.** We write "calculated" next to every number that is arithmetic, because a calculated ceiling is not a result.
