# Training and fine-tuning on a plain CPU

**Status: reading and arithmetic only (7 December 2026). We have not trained anything yet.**

**Update, 10 December 2026:** two third-party CPU LoRA runs, text-to-speech and speech-to-text options, and a plan for the first five experiments are in [Training on the CPU-only PC: an update and a first-experiment plan](TRAINING_FIRST_EXPERIMENTS.md). The new sources move the planning speed to about 150 GFLOP/s (range 100 to 250, CALCULATED, mainly from one third-party run), and still nothing has been trained here.

**On paper, a desktop with only a CPU should be able to train a tiny language model from scratch and fine-tune a small open model, if you are patient.** The reference PC here is a Ryzen 7 5700G (8 cores, AVX2, no AVX-512) with 16 GB of DDR4-3200 memory and Windows 11. **What looks practical (estimates, CALCULATED from assumed speeds and memory):** models of about 1 to 10 million parameters from scratch, and LoRA fine-tuning of models up to roughly 1 billion parameters, with 2 billion possible but tight. **What takes too long:** 100 million parameters from scratch means weeks to months, and 1 billion means years. **What does not fit:** training 1 billion parameters from scratch in standard precision, or full fine-tuning much above 0.6 billion. **No training was run or timed on the reference PC.** Every training time for it below is arithmetic built on an assumed speed.

## How to read the numbers

**MEASURED** means this project measured it. There is only one such number: the reference PC reads its memory at **up to about 41 GB/s (MEASURED)**, from a 60-second run on 3 threads; short runs gave about 38 to 40 ([results](../results/membw_summary.md)). **CALCULATED** means arithmetic shown here. **CLAIMED** means a linked source says it, and we did not reproduce it. **Unchecked** means we saw only a search-engine summary, not the page. An **assumption** is a value we chose because nobody has measured it. The information is current to 7 December 2026.

A **parameter** is one number inside a model. A **token** is a word or part of a word. A **FLOP** is one arithmetic operation, and **GFLOP/s** means billions of them per second. **fp32** stores a number in 4 bytes. **bf16** and **fp16** use 2 bytes. **Quantization** squeezes weights into fewer bits, such as 8 or 4. **Fine-tuning** means continuing to train an existing model on your own data. **LoRA** is a cheap form of it: the original model stays frozen, and only small add-on matrices (an **adapter**) are trained.

## From scratch, plan on about 10 million parameters

Small models can write simple English. The TinyStories study found that **models under 10 million parameters can write fluent, consistent short stories (CLAIMED)** ([Source](https://arxiv.org/abs/2305.07759)). The later SimpleStories project released models from 1.25 million to 35 million parameters and reports better results than TinyStories-33M (CLAIMED) ([Source](https://arxiv.org/html/2504.09184v3)). Both trained on graphics cards (GPUs). These are story writers, not assistants.

CPU reports of from-scratch training are few, and we found none for this chip. The nearest Zen 3 figure we found is a short fine-tuning timing, described below. One hobby project on a 4-core Intel laptop trained a 1.35-million-parameter story model for 8,000 steps in 3,569 seconds, about an hour (CLAIMED). Its output read like story English but lost track of meaning ([Source](https://github.com/EdwardA113/from-scratch-llm)). The nanoGPT project reports a character-level Shakespeare model in about 3 minutes on an unnamed CPU (CLAIMED) ([Source](https://github.com/karpathy/nanoGPT)).

### What you can do today from scratch

Use the CPU build of PyTorch, the common Python training library, with a small nanoGPT-style training loop. nanoGPT is MIT-licensed and runs on CPU, but its author calls it deprecated ([Source](https://github.com/karpathy/nanoGPT)). Its successor nanochat has a CPU example and warns that "You will not get strong results in this way" ([Source](https://raw.githubusercontent.com/karpathy/nanochat/HEAD/README.md)). Its README does not mention Windows. Use a recent PyTorch, because important Windows CPU speed fixes arrived in versions 2.1.2 and 2.4.1 (CLAIMED) ([Source](https://pytorch.org/blog/performance-boost-windows/)).

Start with the Shakespeare example, then a 1 to 2 million parameter story model overnight, then 10 million. Keep everything in fp32. Use a small vocabulary (the list of tokens the model knows) and a narrow subject. Save checkpoints you can resume from, because multi-day runs get interrupted. Time a few hundred steps first, with 6, 8 and 16 threads.

Better settings may matter as much as more time. Muon is a newer optimizer (the rule that updates the weights). Studies report that it reaches the same loss, or error score, with **about half the compute of the usual AdamW (CLAIMED)** ([Source](https://arxiv.org/html/2502.16982v1), [Source](https://arxiv.org/abs/2509.24406)). PyTorch includes it ([Source](https://docs.pytorch.org/docs/2.15/generated/torch.optim.Muon.html)). The smallest models in those studies were 30 million parameters or more, and neither measured CPUs. Learning rate (the update step size) matters too. A preprint (a paper not yet peer reviewed) tested models of about 0.25 to 2 million parameters with AdamW. A rule fitted on larger models, called Step Law, came out about 4 times too high for them (CLAIMED) ([Source](https://arxiv.org/html/2609.27581v1)).

## Fine-tuning should fit, up to about 2 billion parameters

Two CPU routes exist. The first is the standard Hugging Face libraries (Transformers, PEFT and TRL) on CPU PyTorch. The second is Unsloth, which merged a CPU training path on 24 October 2026. Its authors report that tiny LoRA test runs matched the standard libraries to five decimal places, and that it is tested on Windows (CLAIMED) ([Source](https://github.com/unslothai/unsloth-zoo/pull/1970)). **So CPU LoRA training already exists.** What we did not find is a full run on a Windows PC limited to AVX2 with a 1 to 4 billion parameter model. The nearest we found is a 5-step timing of a 0.8 billion model on a Windows Zen 3 test machine (below).

Published speeds are hard to use. The Unsloth change reports median LoRA step times for Qwen3.5-0.8B. Its settings were rank 8, one example per batch, 2 accumulation steps and 5 steps. A step took **4.9 seconds in fp32 on a Windows Zen 3 test machine**. It took 1.3 seconds in bf16 on a Linux server chip with bf16 hardware, which the reference PC lacks (CLAIMED). Another table there gives 4.4 seconds (Linux, AVX2, fp32) and 2.3 seconds (Windows, AVX-512, bf16) ([Source](https://github.com/unslothai/unsloth-zoo/pull/1970)). We found no text length or thread count there, so these cannot be turned into tokens per second.

### What you can do today with Qwen or Gemma

First, try without training. Write a better prompt. If the model lacks facts, give it the relevant documents at question time (**retrieval**). Merging existing fine-tunes also runs on CPU with mergekit ([Source](https://github.com/arcee-ai/mergekit)). Any trained model should beat these cheap baselines.

If you still need training, pick a small base. **Qwen3.5-0.8B** has the most CPU evidence we found. For Gemma, the older **Gemma 3 1B** appears in a llama.cpp CPU training draft ([Source](https://github.com/ggml-org/llama.cpp/pull/31258)). Gemma 4 E2B is much heavier than its name suggests. It has 2.3 billion "effective" parameters but **5.1 billion in total** (CLAIMED) ([Source](https://huggingface.co/google/gemma-4-E2B/blob/main/README.md)). In fp32 that is 20.4 GB (CALCULATED), more than the PC holds. It also accepts images and audio, and Unsloth's CPU path does not yet support vision or audio models ([Source](https://github.com/unslothai/unsloth-zoo/pull/1970)). We do not know whether it can load there as text only.

Next, set the number format yourself: pass `dtype=torch.float32` (`torch_dtype` in older versions). Use one example per batch and add up gradients (the correction signals) over several. Keep examples at 512 tokens or fewer. Turn on **gradient checkpointing**, which saves memory by recomputing some values. Close other programs, then time 10 to 20 steps while watching memory.

To use the result in llama.cpp, a popular program for running models locally, you have two routes. You can convert the adapter with `convert_lora_to_gguf.py` and load it beside a quantized base (GGUF is llama.cpp's file format). Or you can merge the adapter into the base in PyTorch, convert with `convert_hf_to_gguf.py`, then shrink it with `llama-quantize`. We tested neither route. Compare answers before and after converting.

## Time runs out before memory does

### Training from scratch

The rough cost is **FLOPs = 6 x parameters x training tokens**, a standard rule of thumb (CLAIMED) ([Source](https://arxiv.org/pdf/2204.02311)). Time is FLOPs divided by speed. Standard AdamW in fp32 needs 16 bytes per parameter (weight, gradient and two running averages, CALCULATED).

Our speed columns of **50, 100 and 200 GFLOP/s are assumptions**. We roughly converted other people's reports as 6 x parameters x tokens per second (CALCULATED). The results run from about 7 GFLOP/s (a 4-core laptop with a large vocabulary) to roughly 150 to 200 (assumed model sizes, partly Apple hardware) ([Source](https://github.com/EdwardA113/from-scratch-llm), [Source](https://github.com/Lawson-Dong/nano-GPT), [Source](https://github.com/karpathy/llm.c)). Real runs could be several times slower than our slowest column. The chip's theoretical fp32 peak is about 973 GFLOP/s (CALCULATED as 8 cores x 3.8 GHz x 32 operations per cycle, from unchecked specifications: [Source](https://en.wikichip.org/wiki/FLOPs), [Source](https://techpowerup.com/cpu-specs/ryzen-7-5700g.c2472)).

| Parameters | Training tokens | Weights and optimizer (CALCULATED) | Time at 50 GFLOP/s (assumption) | Time at 100 GFLOP/s (assumption) | Time at 200 GFLOP/s (assumption) |
|---|---|---|---|---|---|
| 1 million | 100 million | 16 MB | 3.3 hours | 1.7 hours | 50 minutes |
| 1 million | 470 million | 16 MB | 16 hours | 8 hours | 4 hours |
| 10 million | 200 million | 160 MB | 2.8 days | 1.4 days | 17 hours |
| 10 million | 470 million | 160 MB | 6.5 days | 3.3 days | 1.6 days |
| 30 million | 470 million | 480 MB | 20 days | 10 days | 5 days |
| 100 million | 470 million | 1.6 GB | 65 days | 33 days | 16 days |
| 100 million | 2 billion | 1.6 GB | 278 days | 139 days | 69 days |
| 1 billion | 2 billion | 16 GB, does not fit | 7.6 years | 3.8 years | 1.9 years |
| 1 billion | 20 billion | 16 GB, does not fit | 76 years | 38 years | 19 years |

All times are CALCULATED and leave out data loading, testing, saving and some attention arithmetic, so real runs would be longer. The figure of 470 million tokens is roughly one pass over the TinyStories data with one study's tokenizer (CLAIMED) ([Source](https://arxiv.org/pdf/2405.17767)). Working memory comes on top, and we have no figure for it.

Be careful with fast headline figures. A nanochat script says base training takes about 30 minutes on a MacBook Pro M3 Max (CLAIMED) ([Source](https://raw.githubusercontent.com/karpathy/nanochat/HEAD/runs/runcpu.sh)). The script does not set the device, and nanochat then picks the Mac's GPU before its CPU, so do not read this as a CPU time.

### Fine-tuning

A LoRA step costs about **4 x parameters x tokens** in FLOPs. Full fine-tuning costs about 6 x, or 1.5 times as long (both are CALCULATED estimates). The time columns below cover one pass over 1,000 examples of 512 tokens. Multiply by the number of passes, called **epochs**.

| Model size | LoRA, fp32 base | LoRA, bf16 storage | LoRA, 4-bit base | Full fine-tune, fp32 | LoRA hours at 50 GFLOP/s (assumption) | at 100 GFLOP/s (assumption) | at 200 GFLOP/s (assumption) |
|---|---|---|---|---|---|---|---|
| 0.27 billion | 1.1 GB | 0.5 GB | 0.14 GB | 4.3 GB | 3.1 | 1.5 | 0.8 |
| 0.8 billion | 3.2 GB | 1.6 GB | 0.4 GB | 12.8 GB | 9.1 | 4.6 | 2.3 |
| 2 billion | 8 GB | 4 GB | 1 GB | 32 GB | 23 | 11 | 5.7 |
| 3 billion | 12 GB | 6 GB | 1.5 GB | 48 GB | 34 | 17 | 8.5 |
| 4 billion | 16 GB | 8 GB | 2 GB | 64 GB | 46 | 23 | 11 |

Memory columns count weights and optimizer only (CALCULATED at 4, 2, 0.5 and 16 bytes per parameter). Add working memory, Python and your data. We assume Windows leaves 11 to 12 GB free. A 4-bit base saves memory, not necessarily time.

**"bf16 storage" means keeping weights small but doing the arithmetic in fp32.** Unsloth reports that this lowers peak memory by 20% to 22% on a Windows test machine (CLAIMED) ([Source](https://github.com/unslothai/unsloth-zoo/pull/1970)). That is much less than half, because weights are only part of the total.

Where does the measured 41 GB/s matter? A 1-billion-parameter model stored at an assumed 4.5 bits per weight is about 0.56 GB. Reading it twice takes about 27 milliseconds (CALCULATED from the MEASURED speed). The arithmetic for 512 tokens takes about 20 seconds at an assumed 100 GFLOP/s. So we expect batched training to be limited mainly by arithmetic. This ignores other memory traffic, which we have not measured.

## Tools exist, but few are proven on this hardware

Statuses and figures in this table are CLAIMED by the sources.

| Tool | CPU training status, as found | Source |
|---|---|---|
| Transformers, PEFT, TRL on PyTorch | The baseline route. Force fp32 | [Source](https://github.com/unslothai/unsloth-zoo/pull/1970) |
| Unsloth Core | CPU path merged October 2026. Very new | [Source](https://github.com/unslothai/unsloth-zoo/pull/1970) |
| Unsloth Studio | CPU training merged November 2026, Windows listed as not tested. The documentation still says otherwise | [Source](https://github.com/unslothai/unsloth/pull/16175), [Source](https://unsloth.ai/docs/get-started/fine-tuning-for-beginners/unsloth-requirements.md) |
| bitsandbytes (4-bit, 8-bit) | CPU packages for Windows, AVX2 minimum. Check results carefully | [Source](https://huggingface.co/docs/bitsandbytes/main/en/installation) |
| llama.cpp `llama-finetune` (b13024) | Full training of fp32 weights only, work in progress | `examples/training/README.md` |
| llama.cpp CPU LoRA | Open draft pull request, not merged | [Source](https://github.com/ggml-org/llama.cpp/pull/31258) |
| QVAC BitNet fork | LoRA for 1.58-bit models. Vendor tested fine-tuning on GPU only | [Source](https://huggingface.co/blog/qvac/fabric-llm-finetune-bitnet) |
| nanoGPT | CPU works; deprecated | [Source](https://github.com/karpathy/nanoGPT) |
| nanochat | CPU example; Windows not documented | [Source](https://raw.githubusercontent.com/karpathy/nanochat/HEAD/README.md) |
| llm.c | CPU reference code; last commit seen May 2025 | [Source](https://github.com/karpathy/llm.c) |
| LLaMA-Factory | Open issue: CPU runs can stall on bf16 | [Source](https://github.com/hiyouga/LlamaFactory/issues/8982) |
| ONNX Runtime training (CPU) | Last release seen September 2024 | [Source](https://pypi.org/project/onnxruntime-training-cpu/) |
| torchtune | Development wound down in 2025 | [Source](https://github.com/meta-pytorch/torchtune) |
| ipex-llm | Archived January 2026 | [Source](https://github.com/intel/ipex-llm) |

We read the llama.cpp b13024 source and did not build or run it. File paths in this section are paths inside that source, not inside this repository. It reads raw text, with no chat format (`examples/training/finetune.cpp`). It saves the model only after the last epoch. Only fp32 tensors become trainable, and the token embedding table is skipped (`src/llama-context.cpp`). **It never marks adapter weights as trainable, so b13024 cannot train a LoRA.** We saw no `llama-finetune.exe` in the official Windows CPU build.

It also lacks some backward passes, the code that sends corrections back through a layer. Gemma uses a gated GELU layer (`src/llama-graph.cpp`), and the backward code handles only the SwiGLU type of gated layer (`ggml/src/ggml.c`). Qwen3.5 uses a "gated delta net" layer (`src/models/delta-net-base.cpp`) that has no backward case. **From the source, we expect training either family in b13024 to stop with an error.** The draft pull request adds these missing pieces, LoRA, chat data and resumable checkpoints. Its author tested Qwen and Gemma models on an AMD EPYC 9654 server CPU using 16 threads, and reports no speed or memory numbers ([Source](https://github.com/ggml-org/llama.cpp/pull/31258)).

## Check the licence before you publish a model

This table is a pointer, not legal advice. Sizes and terms are CLAIMED by the sources. Training data has its own licence; TinyStories uses CDLA-Sharing-1.0 ([Source](https://huggingface.co/datasets/roneneldan/TinyStories)).

| Model | Size | Licence | Note for a 16 GB PC |
|---|---|---|---|
| Qwen3.5-0.8B-Base | 0.8 billion | Apache 2.0 ([Source](https://huggingface.co/Qwen/Qwen3.5-0.8B-Base)) | Looks practical. Mixed layer design; large vocabulary costs memory. The file also holds a vision part: about 0.87 billion in total (CALCULATED from file size), about 3.5 GB in fp32 |
| Qwen3.5 2B and 4B | 2 and 4 billion | Apache 2.0 ([2B](https://huggingface.co/Qwen/Qwen3.5-2B), [4B](https://huggingface.co/Qwen/Qwen3.5-4B)) | 2B tight in fp32; 4B needs 4-bit or bf16 storage |
| Gemma 3 and earlier | Several | Gemma Terms of Use ([Source](https://ai.google.dev/gemma/terms)) | Use restrictions and notices travel with your fine-tune |
| Gemma 4 E2B / E4B | 5.1 / 8 billion total | Apache 2.0 ([Source](https://huggingface.co/google/gemma-4-E2B/blob/main/README.md)) | Heavy. E4B card not opened |
| SmolLM3-3B-Base | 3 billion | Apache 2.0 ([Source](https://huggingface.co/HuggingFaceTB/SmolLM3-3B-Base)) | Needs 4-bit or bf16 storage |
| SmallThinker-4BA0.6B | About 4 billion total, 0.6 active | Apache 2.0 ([Source](https://huggingface.co/Tiiny/SmallThinker-4BA0.6B-Instruct)) | A mixture-of-experts model: all experts still use memory |
| Phi-4-mini | About 3.8 billion | MIT ([Source](https://huggingface.co/microsoft/Phi-4-mini-instruct)) | Needs 4-bit or bf16 storage |
| Llama 3.2 | Several | Llama Community Licence, with naming and credit rules ([Source](https://raw.githubusercontent.com/meta-llama/llama-models/refs/heads/main/models/llama3_2/LICENSE)) | Read before publishing |
| LFM2.5 | Several | LFM Open License, with a company revenue limit of 10 million US dollars ([Source](https://huggingface.co/LiquidAI/LFM2.5-230M/blob/main/LICENSE)) | Read before publishing |

## One wrong number format can stall a run

**The worst trap is bf16.** Many models are published in bf16, and software can keep that format automatically. This CPU lacks the AVX-512 instructions that speed it up. Unsloth timed a LoRA-shaped network block (forward and backward, not a whole training step) with bf16 autocast: **about 180 times slower** than fp32 on a Linux server with AVX-512 switched off to leave AVX2, and about 100 times slower on a Windows machine without bf16 support (CLAIMED) ([Source](https://github.com/unslothai/unsloth-zoo/pull/1970)). Another user measured about 500 times on one layer's backward pass. Runs looked frozen at step 0 ([Source](https://github.com/hiyouga/LlamaFactory/issues/8982)). Asking for fp16 did not fix it there.

Figures in this table are CLAIMED by the sources.

| Other trap | What can happen | What to do |
|---|---|---|
| `torch.compile` on Windows | One CPU test found steps 1.11 times (fp32) to 1.40 times (bf16) slower ([Source](https://github.com/unslothai/unsloth-zoo/pull/1970)) | Leave it off unless your own timing says otherwise |
| CPU 4-bit math | Recent bitsandbytes bugs gave silently wrong results; they were confirmed on AVX-512 machines ([Source](https://github.com/unslothai/unsloth/pull/14717), [Source](https://github.com/unslothai/unsloth-zoo/pull/2971)). AVX2 behaviour is unknown to us | Compare loss and gradients with an unquantized run |
| Memory spills to disk | Speed collapses | Smaller model, shorter examples |
| Training on 4-bit, running on a different 4-bit format | The adapter meets a slightly different base | Test the converted model |
| New tokens added in training | Adapter conversion stops (`convert_lora_to_gguf.py`) | Keep the original vocabulary |
| DoRA, a LoRA variant | No direct GGUF adapter route ([Source](https://github.com/ggml-org/llama.cpp/issues/6536)) | Merge first, or use plain LoRA |
| `llama-finetune` on a quantized file | By its fp32-only filter, the quantized matrices would not train (our inference, untested) | Do not treat it as QLoRA |
| Long runs | Sleep, updates or heat interrupt them | Resumable checkpoints |

## The open gap is measurement on ordinary CPUs

The simplest useful contribution is to **publish full training speeds and memory use on a named, ordinary CPU**, with code and settings. We searched for an end-to-end LoRA tokens-per-second figure on any AVX2 desktop and found none we could verify. Three directions go further. None is presented as a new idea.

**Direction 1: speed up the backward pass through frozen quantized weights.** In b13024, the CPU kernel (low-level math routine) unpacks a row of weights inside the loop over outputs (`ggml/src/ggml-cpu/ops.cpp`). A phone GPU study read the source code of llama.cpp, bitsandbytes and ONNX Runtime and found no fast GPU routine for this step; it also notes that llama.cpp unpacks row by row on the CPU (CLAIMED) ([Source](https://arxiv.org/html/2610.06325)). It does not measure CPU speed. Faster versions already exist elsewhere, including on phones. On one phone, all frozen-weight math, forward and backward together, was 55% of CPU time (CLAIMED) ([Source](https://arxiv.org/html/2610.24816v2)). If that held here, making all of it 2 to 3 times faster would speed a step by 1.4 to 1.6 times (CALCULATED). A backward-only kernel would gain less. An unofficial bitsandbytes fork adds CPU kernels but lists no general backward one ([Source](https://pypi.org/project/bitsandbytes-cpu-fork/0.50.2.dev4/)). A related 8-bit backward routine elsewhere is for GPUs only (CLAIMED) ([Source](https://github.com/Nynxz/ZenTrainer/pull/104)). Our web searches found no x86 AVX2 measurement.

**Direction 2: train only the top layers and save the rest.** If the lower layers never change, their outputs can be computed once, stored and reused. This is published: on a data-center GPU (H200), caching the lower half while also training fewer layers gave about 1.7 times faster training over three epochs for 3 and 8 billion parameter models, and 1.4 times for a 0.5 billion one (CLAIMED) ([Source](https://arxiv.org/html/2610.34756v1)), and implemented in an open trainer ([Source](https://github.com/MakazhanAlpamys/Soup/pull/3549)). For a top quarter, the arithmetic suggests 2.7 times over three epochs (CALCULATED: per token, full LoRA costs 4 units in each epoch; the top quarter costs 2.5 in the first and 1 in each later one; 12 / 4.5 = 2.7; the output layer and reading the cache are ignored). Quality can suffer: one partial-depth test of a LoRA variant on a 7 billion parameter model lost most of its gain when only the top half was trained (CLAIMED) ([Source](https://arxiv.org/html/2507.08833v1)). We found no CPU measurement of quality per hour.

**Direction 3: skip most of the backward pass.** A preprint called FPO applies the final error signal directly to late layers. It reports 2.7 to 3.2 times the throughput of full fine-tuning (not LoRA) on models of 7 to 8 billion parameters on data-center GPUs, with gains mainly on in-domain text (CLAIMED) ([Source](https://arxiv.org/abs/2608.14563)). We saw no released code; the authors say it will follow. We did not search for follow-up work.

| Direction | First experiment | Result that would kill it (our proposed limits) |
|---|---|---|
| 1. Backward kernel | On a model near 0.6 billion with an 8-bit base, time each part of a LoRA step. Then compare the current routine with unpacking a block once and using fast fp32 matrix math | The frozen backward part is under 20% of step time (at most 1.25 times gain), or current code is within 1.3 times of the better routine, or the faster gradients worsen results on unseen data |
| 2. Cached top layers | Give full, top-half and top-quarter LoRA the same wall-clock time on one small dataset. Add a prompt-only baseline | Full LoRA does as well or better, or cached epochs are under 1.5 times faster for the top quarter |
| 3. Direct late-layer error | Check how closely the shortcut signal matches the true gradient in each late layer (cosine similarity) | Similarity is under 0.3 (the paper reports 0.47 to 0.59, CLAIMED), or it does not beat direction 2 at equal time |

Some paths look poor for this PC. bf16 training is ruled out above. "Zeroth-order" methods, which guess updates without a backward pass, still need about two forward passes per step, the same arithmetic as a LoRA step (CALCULATED). In one phone test they trailed normal training by 20 accuracy points or more (CLAIMED) ([Source](https://arxiv.org/html/2610.24816v2)). Pooling home PCs is hard too. Low-communication training works in GPU studies ([Source](https://arxiv.org/abs/2311.08105)), but sending 4 GB of weights at an assumed 20 Mbit/s upload takes 27 minutes per sync (CALCULATED). The Petals project, which shares models across volunteers, advises against CPU-only servers ([Source](https://github.com/bigscience-workshop/petals/wiki/FAQ:-Frequently-asked-questions)). Sharing only small adapters would be cheaper, and we found no study of it with CPU workers.

## What we have not tested

We ran, built, installed and downloaded no training software or model. We did not measure training speed, memory use, heat or sustained clock speed on the reference PC. We did not test Windows setup, any model's output quality, or either conversion route. We did not try any architecture in the llama.cpp trainer; our statements come from reading its source. We do not know whether the 4-bit bugs affect AVX2.

Web pages were read through an automated page reader, some only in part, so check exact figures at the link. Preprint review status was not checked. We did not run GitHub code search, search non-English sources or follow citation trails. We did not check the software licences of Transformers, PEFT, TRL, Unsloth or llama.cpp. Coverage of the newest small model releases is incomplete. When we say we did not find something, it may still exist.

## Conclusion

The question has shifted from "can a CPU train at all?" to "how fast, and is the result any good?" Software now exists for CPU fine-tuning, but the numbers needed to plan with it mostly do not. The speeds we assume here span a fourfold range, which turns one night into four. A short, honest benchmark would settle more than any further reading.

For a project, that means timing LoRA steps on Qwen and Gemma, and a short run of a 10-million-parameter model, then publishing everything, including failures. Measured columns can then replace the assumed ones. Only then is it clear which speed-up deserves code.
