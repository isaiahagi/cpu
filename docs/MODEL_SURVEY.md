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
| 1 | unsloth/Qwen4-35B-A3B-GGUF | 11.2 M | Alibaba Qwen4, mixture of experts, 35B weights, about 3B active, plus a 20B lookup table | Only the 1-bit files; see below |
| 2 | prism-ml/Ternary-Bonsai-2.5-27B-GGUF | 1.2 M | 27B ternary (about 2-bit) dense model | Yes, 6.0 to 7.9 GB |
| 3 | unsloth/Inkling-2-Mini-GGUF | 6.1 M | Thinking Machines Lab Inkling 2 Mini, 26.4B weights, 3.4B active | Yes at 2-bit, 7.8 to 9.1 GB |
| 4 | openbmb/MiniCPM5-15B-A2.5B-GGUF | 0.1 M | OpenBMB mixture of experts, 15B weights, 2.5B active | Yes: 9.1 GB at 4-bit |
| 5 | unsloth/Qwen3.8-27B-GGUF | 9.0 M | Alibaba Qwen3.8, dense 27B | No: about 16 GB at 4-bit |
| 6 | unsloth/medgemma-2-E4B-it-GGUF | 0.07 M | Google medical Gemma | not tested |

Also seen in the first 40: many fine-tuned copies of Qwen4-35B-A3B and Inkling 2 Mini, and image and speech models. We do not test those.

## Models we were asked to try

| Model | Facts | Calculated speed on this PC | Decision |
|---|---|---|---|
| **Qwen4-35B-A3B** (Alibaba, released 2026-12-03, Apache 2.0) | 35B-weight body plus a 20B lookup table plus a 2B draft head; 3B read per token; 256 experts per layer, 8 used. The smallest files are 21.3 GB (two files, 9.75 GB and 11.52 GB). CLAIMED (from the llama.cpp b13024 source, not run by us): llama.cpp can leave the lookup table on disk and read it on demand. We have not yet checked that b13024 loads this model. | 22 to 66 tok/s ceiling, 13 to 50 realistic (wide, because the bit mix inside the file is unknown) | Test the 1-bit file (UD-IQ1_S). Only the 9.75 GB body has to stay in RAM if the on-demand table works. Quality at 1 bit is unknown. |
| **Inkling 2 Mini** (Thinking Machines Lab, 2026-11-20, Apache 2.0) | 26.4B weights, 3.4B active, but 12 of its 24 layers run three times per token, so it does about 5.4B of work per token | 18 to 30 tok/s ceiling, 11 to 23 realistic at 2-bit | Test UD-IQ2_XXS (8.49 GB). Not a speed champion; it is here to see if it runs. |
| **GLM 5.3** (Z.ai, August 2026) | 753B weights, about 40B active; smallest file 217 GB. GLM-5.3-Flash is 320B / 18B active, smallest file 75 GB. | Reading from the SSD instead of RAM: at most about 0.1 to 2 tok/s (upper bounds) | Cannot run on 16 GB. Not tested. |
| **DeepSeek distills** | DeepSeek-R1-Distill-Qwen-1.5B (1.12 GB at Q4_K_M) and DeepSeek-R1-0528-Qwen3-8B (5.03 GB at Q4_K_M). Dense models that think out loud before answering. | 1.5B: about 36 ceiling, about 25 realistic. 8B: about 8 ceiling, about 5 to 6 realistic. | Test both. |
| **Ternary-Bonsai-2.5-27B** (prism-ml) | Dense 27B, ternary weights, Q2_0 file 7.67 GB. Same family as the Bonsai-2 2B and 4B we already benchmarked. | about 5 ceiling (it reads its whole 7.7 GB file per token) | Test: the biggest dense model that fits. |
| **Gemma-4-E2B-it** (Google) | 5.1B weights with lookup tables, about 2.3B actually used; Q4_K_M file 3.11 GB. | about 12 to 18 realistic | Test. |

For comparison, the models in [paper 2](../papers/02-eight-model-benchmark.md): SmallThinker-4B-A0.6B reached 60.9 tok/s (0.6B weights read per token, 2.5 GB file).

## Smaller models with the best calculated chance of staying above 25 tok/s

From the model cards (benchmark scores on those cards are the makers' own claims, not ours; statements about speed staying flat with context are CLAIMED from the architecture, not measured):

| Model | Weights (total / read per token) | File | Calculated realistic speed | Notes |
|---|---|---|---|---|
| Ling-3.0-tiny (inclusionAI, MIT) | 7.9B / about 1.1B | 4.82 GB (Q4_K_M) | 31 to 45 tok/s | 18 of 24 layers are linear attention, so speed may stay flat in long chats (CLAIMED) |
| LFM2.5-8B-A1B (Liquid AI) | 8.5B / about 1.7B | 4.84 GB (Q4_0) | 22 to 31 tok/s | 18 convolution layers and 6 attention layers |
| LFM3-1.7B (Liquid AI) | 1.7B dense | 1.10 GB (Q4_K_M) | 22 to 27 tok/s | the maker says speed stays flat with context (CLAIMED) |
| ZAYA1-8B (Zyphra, Apache 2.0) | 8.8B / about 1.3B | 5.6 GB | 25 to 37 tok/s | only community GGUF files seen |

Ling-3.0-tiny, LFM2.5-8B-A1B and LFM3-1.7B are downloaded and will be benchmarked with the same method as paper 2.

## Not worth testing here

- GLM 5.3 and GLM 5.3 Flash: they do not fit.
- Dense models of about 27B and up (Qwen3.8-27B): about 16 GB at 4-bit, which does not fit.
- Dense models of 14B: about 8.5 to 9 GB at 4-bit, which fits, but the speed ceiling is only about 5 tok/s.
- gpt-oss-20b: the 12.1 GB file does not leave room.
- DeepSeek V4 and Kimi K3 class models: far beyond 16 GB.

## What the numbers will be compared with

Every measured speed is compared with the same two reference points from the earlier papers: 61 tok/s (SmallThinker with an empty chat) and 38 tok/s (the same model at 2048 tokens of chat). A model "passes the peak" only if its measured speed beats the reference in the same test conditions.

*(Measured results for the models above are added here as soon as the benchmark runs finish.)*
