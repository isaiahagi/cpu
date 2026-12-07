### Phase 3: speed of the new attention kernel (measured)

**Setup.** SmallThinker-4B-A0.6B Q4_0, 4 threads, `llama-bench` with 128 generated tokens, 3 repeats per launch (median kept). The machine was quiet on purpose (Roblox Studio and the dev server closed; the whole-machine load before each launch is recorded, median 6 percent). The run was blocked and randomized as in Paper 4: 4 blocks, every setting at every context length once per block in a fresh random order, after one warm-up per program. Four settings:
- **stock**: the self-built program with the new kernel switched off (`GGML_FA_GQA=0`);
- **gqa**: the same program with the new kernel (the default);
- **fa0**: the same program with flash attention off (`-fa 0`);
- **official**: the official llama.cpp b13024 binary with default settings.

The comparisons were written down before the run (`benchmarks/phase3/spec_kernel_st.json`). Every launch is in `results/raw/phase3_kernel_st_launches.jsonl`, and the generated tables (with all 56 launches) are in [phase3_kernel_st.md](phase3_kernel_st.md).

**Tokens per second (mean of the 4 launch medians).**

| context | stock | new kernel | change vs stock (95% interval) | flash attention off | official binary |
|---|---|---|---|---|---|
| empty | 61.7 (one low launch, 56.6) | **63.4** | +2.8% (-6.0% to +11.6%), not clear | 60.4 | 63.3 |
| 2048 tokens | 38.8 | **52.0** | **+34.0%** (+21.8% to +46.3%), clear | 47.4 | 40.4 |
| 8192 tokens | 18.9 | **32.8** | **+73.3%** (+57.6% to +89.1%), clear | 28.0 | 21.4 |

Against flash attention off (a pre-declared comparison): at 8192 tokens the new kernel is +17.2% (+6.4% to +28.0%), clear. At 2048 tokens it is +9.8% (+0.0% to +19.6%), not clear. At an empty context flash attention off is 5.0% slower than the new kernel (clear).

Against the official binary (CALCULATED ratios of the means, not pre-declared): 52.0 / 40.4 = 1.29 at 2048 tokens and 32.8 / 21.4 = 1.53 at 8192 tokens. Our self-built program's stock path is as fast as the official binary with an empty context but 4 percent slower at 2048 tokens and 13 percent slower at 8192 tokens (both clear), most likely because of compiler differences (not tested). The stock-against-new comparison above is not affected, because both ran in the same program.

**One slow launch.** One new-kernel launch at 2048 tokens (block 2) was slow (47.6; its repeats were 47.6, 47.3 and 50.1). The machine load recorded just before it was low (3 percent), and a reviewer was reading the repository at that time, so something short may have run; we cannot show that. It is included above because the analysis was declared before the run. Without it the new kernel at 2048 tokens is 53.5 (spread 0.4), which is +37.8% against stock and +12.9% against flash attention off (clear). Likewise the low stock launch at an empty context (56.6, block 1) is included; without it stock is 63.4, the same as the new kernel. Two launches (41 and 42) ran while we were committing files (load before them 79 and 41 percent); their values are in line with their neighbours.

**What the extra time per token is now (CALCULATED from the table).** Taking the empty-context time of the new kernel (15.77 ms) as the time of everything except attention over the cache, and 67 MB (2048 tokens) or 268 MB (8192 tokens) of cache read per token (32 layers x 1024 bytes per token and layer):

| | stock | new kernel |
|---|---|---|
| extra time at 2048 tokens | 10.0 ms (6.7 GB/s) | 3.5 ms (19.5 GB/s) |
| extra time at 8192 tokens | 37.0 ms (7.2 GB/s) | 14.7 ms (18.3 GB/s) |

So the attention step now reads the cache at about 18 to 20 GB/s instead of about 7 GB/s: 2.7 times faster, but still about half of the 37 GB/s of the weight steps. If it reached 37 GB/s, the calculated speeds would be about 57 tokens/s at 2048 tokens and about 43 at 8192. This assumes the other steps are unchanged. We did not run the per-operation timer on the new kernel.

**Against the goal (40 to 50+ tokens per second).** At 2048 tokens SmallThinker now writes 52 tokens per second in this test (38.8 before, 47.4 with flash attention off), which is inside the goal. At 8192 tokens it writes 32.8, still below it. The empty-chat speed did not change in a clear way: 63.3 for the official binary and 63.4 for the new kernel on this quiet machine, against 60.9 in Paper 2, which was measured with other programs running (see [phase3_pc_noise.md](phase3_pc_noise.md)).

**Limits.** One model, one thread count, `llama-bench` only (it does not sample, so real chat speed can be a little lower). The new kernel applies only to one-token generation with a 16-bit cache. Whether the answers change is covered in [phase3_kernel_correctness.md](phase3_kernel_correctness.md); a repeat on one common text is under way. A second model (Llama 3.2 3B) and the effect of the prefetch and of the thread split are specified (`spec_kernel_llama.json`, `spec_kernel_ablate.json`) and not yet run.
