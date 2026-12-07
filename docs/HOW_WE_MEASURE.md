# How we measure

Speed numbers are easy to get wrong. This page lists the rules we followed for the Phase 3 runs, the tools that apply them, and the traps we fell into. Papers 1 to 4 describe their own methods and limits; some of them used one launch per setting, and one comparison in paper 3 ran while the computer was in use. The rules below are stricter than that.

## The rules

1. **A quiet machine.** Other programs change the result. In Phase 3 we found that Roblox Studio drawing on the integrated graphics, or a large download running, each cut the measured memory read speed of this PC by 40 to 48 percent ([measurement](../results/phase3_pc_noise.md)). Before the first timing run of a session we close other programs and check the memory speed with `benchmarks/membw` (about 41 GB/s on this PC when quiet; we did not repeat the check before every run), and the runner records the whole-machine processor load before every launch.
2. **One launch, one program run.** A "launch" starts the program fresh, runs the test and exits. Nothing is shared between launches except the files on disk.
3. **A throwaway warm-up.** The first launch of a model pays for reading it from disk, so each block starts with one warm-up per program and model that is never counted.
4. **Blocked, random order.** The run is split into blocks. In every block each setting is measured once, in a fresh random order (the seed is in the spec). This stops slow drifts (heat, background activity, disk cache) from favouring whichever setting happened to run last.
5. **Repeats inside a launch, median across them.** A launch repeats the test several times (usually 3) and we keep its median. Between launches we report the mean, the median, the spread and the lowest and highest value.
6. **Comparisons are declared before the run.** The list of "A against B" comparisons is in the spec file (for example `benchmarks/phase3/spec_kernel_st.json`) before any data exists. We do not go looking for a comparison that looks good afterwards.
7. **A difference is "clear" only if two things hold:** the 95 percent Welch interval of the difference excludes zero, and the ranges of the two groups of launches do not overlap. We also print an exact rank-test p value. With only 3 or 4 launches per setting, small effects cannot be judged. (Paper 4 called a 7 percent drop "clear" with 4 launches, because the launch-to-launch spread there was tiny.)
8. **Labels.** A number is MEASURED (we ran it, the raw data is in `results/`), CALCULATED (arithmetic from measured numbers, with the steps shown), or CLAIMED (someone else says so and we did not check). Nothing is called "confirmed" without a direct measurement.
9. **Keep the raw data.** Every launch is one line in a `results/raw/*_launches.jsonl` file with its settings, every repeat, and its start and end time. The Phase 3 launch files are added to the repository as each test finishes.
10. **A second reader.** Results are checked against the raw data by a reviewer who did not write them. In Phase 3 that reviewer is a separate AI model session with read-only access, and the project owner decides what is published. The first batch of Phase 3 files, and later the survey and Qwen4 pages, were published before this review and were corrected afterwards; the commit history shows what changed.

## Known exceptions

A few things in this repository are not backed by a file you can re-run: the conditions in the memory-noise note were written down by hand, the full log of the 6218-case backend test is not published (only its summary), and the text of the first, small whole-model kernel check was not recorded (the final answer-shift tests use a recorded text). The notes that use them say so, and a larger, recorded repeat is planned.

## Tools

| Tool | What it does |
|---|---|
| `benchmarks/membw` | How fast the processor can read memory, by thread count. |
| `benchmarks/phase3/speed_ab.py` | The blocked, randomized speed runner (rules 2 to 7) for `llama-bench`. Each launch records its program, flags, the `GGML_FA_*` switches in effect (from the launches made after this was added), processor load and every repeat. |
| `benchmarks/phase3/model_survey.py` | A thread sweep for each model, then `speed_ab.py` on all of them. |
| `benchmarks/phase3/kld_compare.py` | How far a change moves a model's answers (KL divergence and top-word agreement) using llama.cpp's own tool. |
| `benchmarks/phase3/verify_curve.py` | What it costs to check N tokens at once compared with 1 token (for speculative decoding). Not run yet. |
| `benchmarks/phase3/sparsity_meter.cpp` | How many expert neurons are off, and how alike neighbouring tokens' experts are. |
| `benchmarks/phase3/survey_table.py` | Turns the launches of a survey run into one summary table (mean, lowest and highest launch, load check). |
| `benchmarks/phase3/make_proof.py` | A real CPU-only run, logged in full and rendered as an image. |
| `benchmarks/phase3/make_proof_ollama.py` | The same for Ollama: one answer with every layer forced onto the CPU, with the server's own log lines. |
| `benchmarks/quality/` | Question-answering quality (GSM8K, HumanEval, IFEval). |

## Traps we fell into

- **Background programs.** See rule 1.
- **Unblocked order.** In an early test all runs of one setting came first and the other setting second. The result depended on the order. Rule 4 fixes it.
- **The answers of a mixture-of-experts model move for small reasons.** Running SmallThinker's old attention code with 4 or 3 threads instead of 8 moved its answers by a KL divergence of about 0.0045 on our common text (two controls). The old code gives the same answer every time for one thread count, so this is the effect of a harmless change in the order of the arithmetic, not run-to-run noise. The likely reason (not yet tested) is that SmallThinker picks 4 of 32 experts per token and a tiny rounding difference can change a close choice. We therefore judge every change that could alter the answers by the same rule against these controls ([phase3_kl_controls.md](../results/phase3_kl_controls.md)). We wrote that rule down after we had seen the results of all the rows it judges except three final head rows (and flash attention off was already in hand when the thresholds were picked), so it is one yardstick applied the same way to every row, not a rule fixed in advance. A different choice moves the borderline verdicts (the file shows two), and the noise level rests on only two controls. A paired per-token comparison and a rule fixed before the run would be better, and we have not done them.
- **`llama-bench` does not sample.** It feeds random next tokens and skips the step that picks the next word (read in the llama.cpp source). Real chat speed can be lower than the benchmark speed. We have not measured that gap properly. Single cold runs with a real prompt hint at it: four mixture-of-experts models wrote 12 to 38 percent slower than in `llama-bench` and five dense models 2 to 14 percent slower, while the Qwen4 run was not slower ([table](RUN_ON_CPU.md)). Those are one run each, so they are a hint, not a measurement of the gap.
- **Model files that load but print nonsense.** One community ternary file ran fast and wrote garbage. A speed number for such a file means nothing, so every model gets at least a short quality check.
- **Calculated numbers that sound measured.** We write "calculated" next to every number that is arithmetic, because a calculated ceiling is not a result.
- **A quick thread sweep is noisy.** The survey picks a thread count per model with one short test (4, 6 and 8 threads, 64 tokens, 2 repeats). For SmallThinker it picked 6 threads, while the blocked test with 5 launches per setting gave 4 threads the highest speed with an empty chat (64.5 against 61.4 tokens/s at 6 threads, [results](../results/phase3_st_threads.md)). Neighbouring thread counts differ by about 15 percent between runs of the quick sweep, so read the thread count of a survey model as "good", not "best".
- **Our own commands during a run.** In the thread test, one launch made while we were running other commands on the same PC was 9 percent lower than the later launches of the same setting (57.8 against about 63.6 tokens/s, the first 5-thread launch at an empty chat in [phase3_st_threads.md](../results/phase3_st_threads.md)). We cannot prove that the commands caused it. We now start a run and then do only things that use almost no processor time until it ends.
- **The fastest thread count can depend on the chat length.** For SmallThinker the highest speed was at 4 threads with an empty chat (clearly above 3 and 6, not clearly above 5) and at 5 threads with 2048 tokens of chat (+6 percent over 4, clear; not clearly different from 6). Without one low 5-thread launch, 4 against 5 at an empty chat would also be clear (-1.4 percent), and without its one launch that began with the machine 27 percent busy the 4-thread speed at 2048 tokens is 40.3 and the gain of 5 threads is +5.1 percent (still clear). A thread count chosen at an empty context is not necessarily the fastest at a long one.
