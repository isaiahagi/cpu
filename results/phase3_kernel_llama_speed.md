### Phase 3: does the new attention kernel also speed up a second model? Llama 3.2 3B (measured)

**Setup.** The same method and program as the main kernel test ([phase3_kernel_speed.md](phase3_kernel_speed.md)): llama-bench with 128 generated tokens, 3 repeats per launch (median kept), 4 blocks in random order, a quiet machine (whole-machine load before each launch: median 4 percent, highest 12). Model: Llama-3.2-3B-Instruct Q4_K_M, 5 threads (its best thread count in Paper 2). Llama 3.2 3B has 24 query heads and 8 stored key and value heads (3 query heads per stored head, so a smaller sharing ratio than SmallThinker's 6) and 28 layers. Three settings, all from the self-built program: old code (`GGML_FA_GQA=0`), new kernel, and flash attention off. Empty context and 2048 tokens (8192 was not run: the model reads its prompt at about 110 tokens per second, so each launch would take many minutes). The comparisons were declared before the run in `benchmarks/phase3/spec_kernel_llama.json`. All launches: `results/raw/phase3_kernel_llama_launches.jsonl`; generated tables: [phase3_kernel_llama.md](phase3_kernel_llama.md).

**Tokens per second (mean of 4 launch medians).**

| context | old code | new kernel | change (95% interval) | flash attention off |
|---|---|---|---|---|
| empty | 18.57 | 18.36 | -1.1% (-2.5% to +0.3%), not clear | 17.55 |
| 2048 tokens | 13.14 | **15.18** | **+15.5%** (+13.3% to +17.8%), clear | 14.86 |

Against flash attention off the new kernel is +2.1% at 2048 tokens (+0.1% to +4.2%), not clear, and +4.6% at an empty context (not clear). Flash attention off is 5.5 percent slower than the old code with an empty context (clear) and 13.1 percent faster at 2048 tokens (clear), as in Paper 4 for this model.

**What the extra time per token is (CALCULATED).** Taking each setting's own empty-context time as the time of everything except attention over the cache, and 235 MB of cache read per token at 2048 tokens (28 layers x 8 stored heads x 128 values x 2 (keys and values) x 2 bytes x 2048):

| | old code | new kernel |
|---|---|---|
| extra time at 2048 tokens | 22.2 ms (10.6 GB/s) | 11.4 ms (20.6 GB/s) |

So for this model too the attention step reads the cache at about 20 GB/s with the new kernel (19.5 GB/s for SmallThinker). The old code was at 10.6 GB/s here against about 7 for SmallThinker, which fits a smaller sharing ratio (3 query heads per stored head instead of 6) and fewer wasted reads.

**What it means.** The gain is not special to SmallThinker. With a sharing ratio of 3 the new kernel gives +15.5 percent at 2048 tokens, about as much as flash attention off (the two are not clearly different), and no clear change with an empty context. The larger the sharing ratio and the longer the context, the more the new kernel should matter (a calculation from the two models, not tested on more).

**Limits.** One extra model, one thread count, 2048 tokens only. The new kernel was not tested on a model with a ratio of 1 (no sharing) or on a quantized cache.
