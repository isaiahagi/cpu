# Which top models can a 16 GB CPU-only PC run? (survey, 2026-12-06)

This is the Phase 3 survey: which of the most downloaded open models on Hugging Face can this PC (Ryzen 7 5700G, 16 GB DDR4-3200, no graphics card) load and run with llama.cpp, and how fast?

**Status of the numbers.** Every speed in the "calculated" columns is arithmetic from file sizes and our measured memory speed, not a measurement. Measured speeds are added to the tables below only when they come from our benchmark runs (`results/`). Model facts (parameter counts, release dates, licenses) come from the Hugging Face model cards and repository listings as read on 2026-12-06, and were not independently checked. Statements about what software can do (for example that llama.cpp can read a lookup table from disk) and about how speed behaves (for example "stays flat with context") come from the model cards or the llama.cpp source. They are CLAIMED, not measured by us.

## How we judge "can it run"

- **Speed is set by memory.** Writing one token means reading the weights it needs from memory. This PC reads about 41 GB/s when nothing else runs ([paper 1](../papers/01-memory-bandwidth-limits.md)). So the speed ceiling is `41 GB/s ÷ (bytes read per token)`. For the 4-bit models in [paper 2](../papers/02-eight-model-benchmark.md) real speeds were 59 to 77 percent of that ceiling (and the paper says these are upper limits). We use "realistic = 60 to 75 percent of the ceiling". Some low-bit formats seem to be slower than their size suggests; we think because unpacking them costs more processor time, but we have not tested that.
- **Size matters twice.** Windows and other programs take several GB of the 15.4 GB that is visible (the amount varies: 6.9 GB were free at one snapshot, [results/environment.md](../results/environment.md)), and the chat memory (KV cache) needs room too. We treat a model file up to about 10.5 GB as fitting, 10.5 to 11.5 GB as tight, and anything larger as not fitting. A larger file can still be read from the SSD while it runs, but that is much slower.
- **Mixture-of-experts models read only part of their weights per token**, so a model with 35B weights and 3B "active" weights is read like a 3B model, but it still has to fit in memory (or be read from disk).

## What is trending (Hugging Face, GGUF, sorted by trending score, 2026-12-06)

Source: `https://huggingface.co/api/models?filter=gguf&sort=trendingScore&direction=-1&limit=40`. Downloads are the counts shown by the API at that time. We left out community fine-tunes ("uncensored", "abliterated" and similar) and kept the original base models.

| Order in the list (fine-tunes removed) | Repository | Downloads | What it is | Fits 16 GB? |
|---|---|---|---|---|
| 1 | unsloth/Qwen4-35B-A3B-GGUF | 11.2 M | Alibaba Qwen4, mixture of experts, 35B weights, about 3B active, plus a 20B lookup table | Not fully (the smallest file is 21.3 GB), but it still runs; see below |
| 2 | prism-ml/Ternary-Bonsai-2.5-27B-GGUF | 1.2 M | 27B ternary (about 2-bit) dense model | Yes, 6.0 to 7.9 GB |
| 3 | unsloth/Inkling-2-Mini-GGUF | 6.1 M | Thinking Machines Lab Inkling 2 Mini, 26.4B weights, 3.4B active | Yes at 2-bit, 7.8 to 9.1 GB |
| 4 | openbmb/MiniCPM5-15B-A2.5B-GGUF | 0.1 M | OpenBMB mixture of experts, 15B weights, 2.5B active | Yes: 9.1 GB at 4-bit |
| 5 | unsloth/Qwen3.8-27B-GGUF | 9.0 M | Alibaba Qwen3.8, dense 27B | No: about 16 GB at 4-bit |
| 6 | unsloth/medgemma-2-E4B-it-GGUF | 0.07 M | Google medical Gemma | not tested |

Also seen in the first 40: many fine-tuned copies of Qwen4-35B-A3B and Inkling 2 Mini, and image and speech models. We do not test those.

## Models we were asked to try

| Model | Facts | Calculated speed on this PC | Result |
|---|---|---|---|
| **Qwen4-35B-A3B** (Alibaba, released 2026-12-03, Apache 2.0) | 35B-weight body plus a 20B lookup table plus a 2B draft head; 3B read per token; 256 experts per layer, 8 used. The smallest files are 21.3 GB (two files, 9.75 GB and 11.52 GB). CLAIMED (from the llama.cpp b13024 source, not run by us): llama.cpp can leave the lookup table on disk and read it on demand. | 22 to 66 tok/s ceiling, 13 to 50 realistic (wide, because the bit mix inside the file is unknown) | **Result: it loads and runs on the CPU alone, at about 8 tok/s** (a 21.3 GB file on a PC with 15.4 GB of visible memory; see the measured results below). b13024 ignores the last layer of the file, a speculative-decoding head. This is the smallest file Unsloth offers (the IQ1_S mix, a very low-bit setting for most weights); how smart the model is at this compression is not measured yet. |
| **Inkling 2 Mini** (Thinking Machines Lab, 2026-11-20, Apache 2.0) | 26.4B weights, 3.4B active, but 12 of its 24 layers run three times per token, so it does about 5.4B of work per token | 18 to 30 tok/s ceiling, 11 to 23 realistic at 2-bit | **Result: UD-IQ2_XXS (8.49 GB) runs on the CPU alone, at about 9 tok/s**, below the calculated range. |
| **GLM 5.3** (Z.ai, August 2026) | 753B weights, about 40B active; smallest file 217 GB. GLM-5.3-Flash is 320B / 18B active, smallest file 75 GB. | Reading from the SSD instead of RAM: at most about 0.1 to 2 tok/s (upper bounds) | Cannot run on 16 GB. Not tested. |
| **DeepSeek distills** | DeepSeek-R1-Distill-Qwen-1.5B (1.12 GB at Q4_K_M) and DeepSeek-R1-0528-Qwen3-8B (5.03 GB at Q4_K_M). Dense models that think out loud before answering. | 1.5B: about 36 ceiling, about 25 realistic. 8B: about 8 ceiling, about 5 to 6 realistic. | **Result: both run. 1.5B at 36.8 tok/s and 8B at 7.6 tok/s** (empty chat), about at the ceiling. |
| **Ternary-Bonsai-2.5-27B** (prism-ml) | Dense 27B, ternary weights, Q2_0 file 7.67 GB. Same family as the Bonsai-2 2B and 4B we already benchmarked. | about 5 ceiling (it reads its whole 7.7 GB file per token) | **Result: runs, at 3.8 tok/s** (about 72 percent of the calculated ceiling of 5.3: 41 GB/s divided by the 7.7 GB file). The biggest dense model that fits. |
| **Gemma-4-E2B-it** (Google) | 5.1B weights with lookup tables, about 2.3B actually used; Q4_K_M file 3.11 GB. | about 12 to 18 realistic | **Result: runs, at 22.9 tok/s**, above the calculated range. |

For comparison, the models in [paper 2](../papers/02-eight-model-benchmark.md): SmallThinker-4B-A0.6B reached 60.9 tok/s (0.6B weights read per token, 2.5 GB file).

## Smaller models with the best calculated chance of staying above 25 tok/s

From the model cards (benchmark scores on those cards are the makers' own claims, not ours; statements about speed staying flat with context are CLAIMED from the architecture, not measured):

| Model | Weights (total / read per token) | File | Calculated realistic speed | Notes |
|---|---|---|---|---|
| Ling-3.0-tiny (inclusionAI, MIT) | 7.9B / about 1.1B | 4.82 GB (Q4_K_M) | 31 to 45 tok/s | 18 of 24 layers are linear attention, so speed may stay flat in long chats (CLAIMED) |
| LFM2.5-8B-A1B (Liquid AI) | 8.5B / about 1.7B | 4.84 GB (Q4_0) | 22 to 31 tok/s | 18 convolution layers and 6 attention layers |
| LFM3-1.7B (Liquid AI) | 1.7B dense | 1.10 GB (Q4_K_M) | 22 to 27 tok/s | the maker says speed stays flat with context (CLAIMED) |
| ZAYA1-8B (Zyphra, Apache 2.0) | 8.8B / about 1.3B | 5.6 GB | 25 to 37 tok/s | only community GGUF files seen |

**Measured** (quiet machine, empty chat): Ling-3.0-tiny 36.3, LFM2.5-8B-A1B 35.9 and LFM3-1.7B 32.2 tok/s. All three are above 25, as calculated, but none is as fast as SmallThinker. With 2048 tokens of chat they write 31.2, 30.7 and 29.3 tok/s, so they lose 14, 14 and 9 percent against the 33 percent that SmallThinker loses (61.3 to 40.9). That fits their designs (most layers do not use ordinary attention, from the model cards) but we did not test why. ZAYA1-8B was not tested (no official GGUF file).

## Not worth testing here

- GLM 5.3 and GLM 5.3 Flash: they do not fit.
- Dense models of about 27B and up (Qwen3.8-27B): about 16 GB at 4-bit, which does not fit.
- Dense models of 14B: about 8.5 to 9 GB at 4-bit, which fits, but the speed ceiling is only about 5 tok/s.
- gpt-oss-20b: the 12.1 GB file does not leave room.
- DeepSeek V4 and Kimi K3 class models: far beyond 16 GB.

## What the numbers will be compared with

Every measured speed is compared with SmallThinker-4B-A0.6B measured in the same run: with an empty chat 61.3 tok/s at 6 threads and 64.5 at 4 threads, and with 2048 tokens of chat 40.9 at 6 threads and 42.4 at 5 threads (all official llama.cpp b13024, quiet machine). A model "passes the peak" only if its measured speed beats that in the same test conditions.

## Measured results (Phase 3, quiet PC)

**Method.** Official llama.cpp b13024 `llama-bench`, CPU only. Seven models of the first table (SmallThinker and six new ones) ran with an empty chat and with 2048 tokens of earlier chat: 3 blocks, every setting once per block in random order after one throwaway warm-up launch per model, 3 repeats of 128 generated tokens per launch, median kept ([how we measure](HOW_WE_MEASURE.md)). The three big models (second table) ran with an empty chat only, 3 blocks, 2 repeats of 64 tokens per launch, because they are slow. The PC was quiet: no launch of the first table or of the older-model table started with the processor more than 30 percent busy (highest 17 and 30 percent). Two of the nine launches of the big models did start above that (59 and 66 percent, both in the last block; their speeds are in the data). The thread count of each new model came from a quick test of 4, 6 and 8 threads, which is noisy, so read it as a good choice and not the best one. Data: [phase3_survey_table.md](../results/phase3_survey_table.md), [phase3_survey_big_table.md](../results/phase3_survey_big_table.md), [phase3_survey_old_table.md](../results/phase3_survey_old_table.md) and the reports with every launch next to them.

**The new models (tokens per second).**

| Model | What it is (model card, not checked by us) | File (GiB) | Threads | Empty chat | 2048 tokens of chat |
|---|---|---|---|---|---|
| SmallThinker-4B-A0.6B (reference) | mixture of experts, 0.6B read per token | 2.30 | 6 | 61.3 | 40.9 |
| DeepSeek-R1-Distill-Qwen-1.5B | dense, distilled reasoning model | 1.04 | 4 | 36.8 | 28.3 |
| Ling-3.0-tiny | mixture of experts, about 1.1B read per token | 4.49 | 6 | 36.3 | 31.2 |
| LFM2.5-8B-A1B | mixture of experts, about 1.7B read per token | 4.51 | 4 | 35.9 | 30.7 |
| LFM3-1.7B | dense | 1.02 | 4 | 32.2 | 29.3 |
| Gemma-4-E2B | dense with lookup tables, about 2.3B used | 2.89 | 4 | 22.9 | 20.1 |
| Inkling 2 Mini (UD-IQ2_XXS) | mixture of experts, 3.4B active | 7.90 | 6 | 9.0 | not measured |
| Qwen4-35B-A3B (UD-IQ1_S, 2 files) | mixture of experts, about 3B active, plus a 20B lookup table | 19.81 (21.3 GB) | 6 | 8.1 | not measured |
| DeepSeek-R1-0528-Qwen3-8B | dense, distilled reasoning model | 4.68 | 4 | 7.6 | 6.1 |
| Ternary-Bonsai-2.5-27B | dense ternary | 7.15 | 6 | 3.8 | not measured |

SmallThinker was run at 6 threads here because the quick test chose 6. At 4 threads it is faster with an empty chat (62.8 to 64.5 tokens/s in three runs, 5 launches in the best one) and slower at 2048 tokens (39.9 against 42.4 at 5 threads), see [phase3_st_threads.md](../results/phase3_st_threads.md).

The big models: in two of the three Qwen4 launches the first repeat was slow (4.4 and 4.1 tokens/s) and the second ran at 10.2 and 9.7; in the third launch the repeats were 9.3 and 10.9. So the average of its launches (8.1, range 6.9 to 10.1) depends on how much of the file was already in memory; the slow first repeats are probably the file being read from the SSD, which we did not test. A live run of a 320-token answer gave 9.0 tokens/s after the first token, and an earlier one 9.4 ([proof](../results/proof)). Those runs are single runs, not blocked tests.

**The Paper 2 models, measured again on the quiet PC (empty chat, the thread counts of paper 2, 3 launches each).**

| Model | Paper 2 (machine load not recorded) | Quiet PC, Phase 3 | Difference |
|---|---|---|---|
| SmallThinker-4B-A0.6B | 60.9 | 62.8 | +3% |
| Ternary-Bonsai-2 2B | 46.8 | 48.3 | +3% |
| BitNet b1.58 2B4T (community file that prints nonsense) | 35.8 | 39.2 | +9% |
| Qwen3.5-2B | 24.6 | 24.9 | +1% |
| Ternary-Bonsai-2 4B | 19.9 | 21.2 | +7% |
| Llama-3.2-3B | 15.3 | 17.7 | +16% |
| Qwen3-4B-Instruct | 11.7 | 13.5 | +15% |
| Qwen3.5-4B | 9.0 | 10.6 | +18% |

The order of the models did not change. Paper 2 did not record the load of the machine, so we cannot say why its speeds were 1 to 18 percent lower; other programs running at the time is one possible reason. We did not test it.

**What we can say.**

- **No model we tried is faster than SmallThinker-4B-A0.6B** on this PC: about 63 to 64 tokens/s with an empty chat and 40 to 42 with 2048 tokens of chat. The next fastest is Ternary-Bonsai-2 2B (48.3, a model from paper 2). The fastest of the new models are DeepSeek-R1-Distill-1.5B, Ling-3.0-tiny and LFM2.5-8B-A1B at 36 to 37.
- **Ling-3.0-tiny, LFM2.5-8B-A1B and LFM3-1.7B slow down less with a longer chat** than SmallThinker: they lose 14, 14 and 9 percent at 2048 tokens against 33 percent for SmallThinker (61.3 to 40.9). That fits their designs, where most layers do not use ordinary attention (from the model cards), but we did not test why. Even so, SmallThinker is still faster at 2048 tokens (40.9 against 31.2 at most).
- **The two biggest models run, even though the Qwen4 file is bigger than the memory of the PC** (21.3 GB against 15.4 GB visible). That is a measurement, not an explanation. We did not test how it works; Windows reading the parts of the file it needs from the SSD is the likely way.
- **Our calculated speeds were too low for the small models and too high for the big ones.**

| Model | Calculated before measuring (this file) | Measured, empty chat | Outcome |
|---|---|---|---|
| Ling-3.0-tiny | 31 to 45 | 36.3 | inside the range |
| LFM2.5-8B-A1B | 22 to 31 | 35.9 | 16% above the range |
| LFM3-1.7B | 22 to 27 | 32.2 | 19% above the range |
| DeepSeek-R1-Distill-Qwen-1.5B | about 25 realistic, about 36 ceiling | 36.8 | at the ceiling |
| DeepSeek-R1-0528-Qwen3-8B | 5 to 6 realistic, about 8 ceiling | 7.6 | close to the ceiling |
| Gemma-4-E2B | 12 to 18 | 22.9 | 27% above the range |
| Ternary-Bonsai-2.5-27B | about 5 ceiling | 3.8 | 72% of the ceiling (5.3) |
| Inkling 2 Mini | 11 to 23 realistic, 18 to 30 ceiling | 9.0 | below the range |
| Qwen4-35B-A3B | 13 to 50 realistic, 22 to 66 ceiling | 8.1 | below the range |

  The calculated range assumed 60 to 75 percent of the memory-speed ceiling, a rule taken from paper 2, whose speeds turned out to be low (table above). Possible reasons for the two big models being slow (guesses, not tested): unpacking very low-bit formats costs processor time, and the Qwen4 file does not fit in memory. For the dense models, speed times file size (a calculation) comes to 35 to 41 GB/s for the three Q4_K_M models and 29 GB/s for Bonsai-27B, against 34 to 42 GB/s from the memory test at 3 and 4 threads. For the 1.5B model it is as high as the best memory-test result, so the bytes read per token may be a little below the file size; we did not check.
- **We have not measured how smart the new models are**, except by the small tests of paper 2 for the older ones. A fast model that writes nonsense is not useful (one community file did exactly that). Quality checks of the new models are the next step.
