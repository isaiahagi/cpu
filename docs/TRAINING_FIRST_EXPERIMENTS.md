# Training on the CPU-only PC: an update and a first-experiment plan

**Status: reading and arithmetic only (10 December 2026). Nothing was trained, installed or downloaded for this page.** It updates [Training and fine-tuning on a plain CPU](TRAINING_ON_CPU.md) (7 December) with sources found since, and proposes the first experiments. A research agent of this project wrote the first version; the web pages were read through an automated summariser, so check exact figures at the links before relying on them.

Labels: **MEASURED-by-source** (a third party measured it), **MEASURED** (this project), **CLAIMED** (a source states it without showing the measurement), **CALCULATED** (arithmetic shown here), **ASSUMPTION** (a value we chose).

The reference PC: AMD Ryzen 7 5700G (Zen 3, 8 cores / 16 threads, AVX2 and FMA, no AVX-512, 16 MB L3), 16 GB DDR4-3200 (15.4 GiB visible to Windows, memory read up to about 41.7 GB/s MEASURED), integrated Radeon Vega 8 only, Windows 11, Python 3.13, Visual Studio 2022.

## Bottom line

- **LoRA fine-tuning of a 0.5B model on a desktop CPU has been done by others, in hours.** Qwen2.5-0.5B on a 4-core Haswell i5 in fp32: 1,600 examples, 1.5 epochs, 117 minutes, 58.8 training tokens/s (MEASURED-by-source). Qwen2.5-0.5B as a classifier on a Ryzen 5 4600H laptop: 105 minutes, 89.8% on Banking77 (MEASURED-by-source). For the 5700G we expect about 50 to 125 training tokens/s at 0.5B (CALCULATED below).
- **A planning speed of about 150 GFLOP/s** (range 100 to 250) for well-shaped training on the 5700G, from the Haswell run's effective 116 GFLOP/s (CALCULATED). This replaces the old page's 50 to 200.
- **Tiny from-scratch models use the CPU badly**: a 1.34M-parameter model ran at about 16 GFLOP/s effective (CALCULATED from MEASURED-by-source). Aim for 10M to 50M parameters, model width at least 384, a 4k to 8k vocabulary.
- **A custom voice needs no training.** Kyutai Pocket TTS (about 100M parameters, CPU-native, clones from a WAV, a Windows binary exists) and NeuTTS Air (0.5B, GGUF, 3 to 15 s reference, Apache-2.0) clone voices zero-shot on a CPU (CLAIMED). Fine-tuning a Piper voice on this CPU works out at roughly 3 to 14 days (CALCULATED). Training Pocket TTS, Kokoro, StyleTTS2, F5 or XTTS is GPU-only in practice.
- **Speech-to-text fine-tuning is realistic**: Whisper tiny or base costs about 5 to 11 minutes per epoch per hour of audio (CALCULATED).
- **Classifiers and embeddings are the easiest wins**: Model2Vec distils in about 30 s on a CPU, SetFit trains in minutes (CLAIMED).
- **The Vega 8 is not a realistic training device on Windows**: torch-directml's last release was September 2024 (PyTorch up to 2.3.1), and AMD's Windows ROCm PyTorch supports only Ryzen AI APUs and RDNA3/4.
- **The safe software path is plain PyTorch + Transformers + PEFT in fp32.** llama.cpp CPU LoRA training (PR #31258) is still an unmerged draft; Intel's IPEX reached end of life in March 2026; AMD's zentorch targets EPYC inference.

## 1. Text-to-text

### 1a. A tiny language model from scratch

Evidence (MEASURED-by-source, an i5-10210U laptop, 4 threads, PyTorch CPU): 0.83M parameters with a 65-character vocabulary ran 10,860 tokens/s (about 54 GFLOP/s effective, CALCULATED as 6 × parameters × tokens/s); 1.34M with a 4,096 vocabulary 1,949 tokens/s (about 16 GFLOP/s); 5.0M with a 32,768 vocabulary 244 tokens/s (about 7 GFLOP/s); GPT-2 124M over 35 s per step. On a CPU, a large vocabulary and small matrices waste most of the time. A Windows 11 project on a Ryzen 5 7500F plans 6.8M, 17M and 36M models (CLAIMED plans, no results yet). Quality targets from llama2.c on TinyStories: validation loss 1.072 at 15M and 0.847 at 42M (CLAIMED, GPU-trained).

CALCULATED throughput on the 5700G (6 × N FLOPs per token plus about 10% for attention at a 256-token context; the speeds are ASSUMPTIONS):

| model | FLOPs per token | assumed speed | tokens/s | 1 hour | 10-hour night | 1 week |
|---|---|---|---|---|---|---|
| ~6M (width 256, 6 layers, vocab 4k) | ~40 MFLOP | 60–100 GFLOP/s | 1.5k–2.5k | 5–9M | 55–90M | 0.9–1.5B |
| ~17M (width 384, 8 layers, vocab 8k) | ~115 MFLOP | 100–200 GFLOP/s | 0.9k–1.7k | 3–6M | 30–60M | 0.5–1.0B |
| ~45M (width 512, 12 layers, vocab 8k) | ~300 MFLOP | 150–250 GFLOP/s | 500–830 | 1.8–3M | 18–30M | 0.3–0.5B |
| 125M | ~800 MFLOP | ~200 GFLOP/s | ~250 | ~0.9M | ~9M | ~150M |

At about 20 tokens per parameter (CLAIMED rule of thumb), 17M parameters want 340M tokens: 6 to 11 nights (CALCULATED). AdamW in fp32 needs 16 bytes per parameter (0.3 GB at 17M); keep micro-batches at 4k to 8k tokens and use gradient accumulation (1 to 4 GB in total, rough CALCULATED). Tools: nanoGPT- or llama2.c-style PyTorch scripts on the CPU wheel, with `torch.compile` off.

### 1b. LoRA fine-tuning of 0.5B to 4B models

Measured CPU runs (MEASURED-by-source): Qwen2.5-0.5B, LoRA rank 16 on all 7 projections (8.8M trainable parameters), fp32, 4-core i5-4570S, max length 384, 600 steps: 117 min, 11.7 s per step, 58.8 tokens/s, validation loss 2.68 to 1.99. Qwen2.5-0.5B classifier, Ryzen 5 4600H, rank 16, about one epoch over 9,618 messages: 105 min, 89.8% accuracy. The Unsloth CPU path (October 2026) ran Qwen3.5-0.8B on a Windows Zen 3 machine at 4.9 s per step (batch 1, accumulation 2); without the `causal_conv1d` package Qwen3.5's linear-attention layers fall back to a slower path, and `UNSLOTH_CPU_BF16` must stay off on Zen 3 (CLAIMED).

CALCULATED for the 5700G at 150 GFLOP/s (range 100 to 250), LoRA cost about 4 × N FLOPs per token:

| base model | FLOPs per token | tokens/s (range) | 1,000 examples × 300 tokens, one epoch | RAM (fp32 base) |
|---|---|---|---|---|
| Qwen2.5-0.5B / Qwen3-0.6B | 2–2.4 GFLOP | ~65–75 (40–125) | ~1.1–1.3 h | ~3–4 GB |
| Qwen3.5-0.8B | ~3.2 GFLOP | ~47 (30–80) | ~1.8 h | ~4.5–5 GB |
| Qwen3.5-2B | ~8 GFLOP | ~19 (12–30) | ~4.5 h | ~10–11 GB, tight |
| Qwen3.5-4B | ~16 GFLOP | ~9 (6–15) | ~9 h | does not fit in fp32 |

One night (10 hours) covers about 1.7 to 2.7 million training tokens at 0.5 to 0.8B, about 6,000 to 9,000 examples of 300 tokens (CALCULATED); a few hundred to a few thousand good examples is a normal LoRA set. bf16 stays ruled out on this processor (no native bf16).

## 2. Text-to-speech and speech-to-text

### A custom voice with no training (CPU-practical)

| system | size | CPU claim | cloning input | licence and caveats |
|---|---|---|---|---|
| Kyutai Pocket TTS | ~100M (also 18M, 7M, 2M English models) | ~2.3–2.5× real time on a 4-vCPU x86 VM, ~200 ms to first audio (CLAIMED) | any clean WAV | code MIT, weights CC-BY-4.0 and gated (accept terms on Hugging Face); explicit consent required for cloning; Windows binary; 7 European languages |
| NeuTTS Air | 0.5B backbone | "real-time on CPU"; 119 tokens/s on a Ryzen 9 HX 370 (CLAIMED) | 3–15 s WAV plus its transcript | Apache-2.0; Q4/Q8 GGUF; output watermarked; English |
| Kokoro-82M | 82M | fast on CPU | no native cloning (a community random-walk tool exists) | Apache-2.0 |
| F5-TTS, XTTS-v2 | | GPU-oriented | cloning | non-commercial weights |

### Training a voice on a CPU

Piper (VITS): fine-tune from a medium checkpoint; small datasets need about 2,000 epochs; on an RTX 3090 "roughly 25 s per hour of audio per epoch" (CLAIMED). For 30 minutes of audio that is about 7 to 8 hours on that GPU; with an ASSUMED 20 to 50 times slowdown on this CPU, **about 6 to 14 days, or 3 to 7 days for 1,000 epochs** (CALCULATED). Installation is Linux-first (WSL2 on Windows, not checked). Pocket TTS, Kokoro and StyleTTS2 training budgets are hundreds of GPU-hours or more (Kokoro about 1,000 A100-hours, CLAIMED): not practical here.

### Speech-to-text: fine-tuning Whisper (CALCULATED, no CPU timing found)

Every input is padded to 30 s; training costs about 3 × forward. At 150 GFLOP/s: Whisper tiny (39M) about 0.8 s per clip, **about 5 minutes per epoch over one hour of 10-second clips**; base (74M) about 1.8 s per clip, **about 11 minutes**; small (244M) about 42 minutes. Freezing the encoder cuts this further.

## 3. Other small models (easy and fast)

- **Text classification**: Model2Vec distils a static embedding model in about 30 s on a CPU with no data, then trains a classifier (CLAIMED); SetFit trains on a CPU in minutes with 8 to 64 examples per class (CLAIMED).
- **Embedding fine-tuning**: all-MiniLM-L6-v2 on 10,000 query-passage pairs of about 32 tokens, about 5 to 10 minutes per epoch (CALCULATED at 100 to 150 GFLOP/s).
- **Small image classifiers**: frozen ResNet18 features for 2,000 images in about 25 s, then logistic regression in seconds; a full ResNet18 fine-tune about 70 s per epoch for 2,000 images (CALCULATED).

## 4. Tricks for speed and for fitting in 16 GB

| trick | value on this PC |
|---|---|
| fp32 compute, never bf16 autocast | essential |
| gradient checkpointing | saves activation memory for about 30% more compute (CALCULATED); only when memory is short |
| short sequences and packing | cost scales with tokens; keep 256 to 512 |
| LoRA rank | barely affects speed; 8 to 16 is fine |
| 8-bit optimizers | pointless for LoRA (optimizer state for 8.8M parameters is about 140 MB) |
| 4-bit base (QLoRA) | saves memory only; CPU correctness on AVX2 not verified |
| threads | training is mostly compute-bound, unlike inference: time 4, 6 and 8 threads |
| large vocabulary | the logits can dominate small models; use chunked cross-entropy, or a small vocabulary from scratch |
| `torch.compile` | 1.11 times slower on Windows CPU in one test (CLAIMED); leave off |
| distillation from generated data | the most useful trick: Qwen3.5-4B at about 12 tokens/s (MEASURED) writes about 430,000 tokens a night, SmallThinker at about 64 tokens/s about 2.3 million (CALCULATED); then LoRA a 0.5 to 0.8B student on it (check the teacher's licence) |
| iGPU via DirectML or ROCm | not worth it on Windows (see the bottom line) |

## 5. First experiments, cheapest first

Common install for 2 to 5, in a Python 3.13 venv: `pip install torch --index-url https://download.pytorch.org/whl/cpu`, then `pip install transformers peft trl datasets accelerate`.

1. **Zero-shot voice with Pocket TTS** (about 15 minutes, no training). Clone a consenting voice from a clean 10 to 20 s WAV. Success: recognisable, faster than real time. Risk: the gated-licence step.
2. **Model2Vec and SetFit text classifier** (under 30 minutes). The project's first measured training numbers at almost no cost.
3. **LoRA on Qwen2.5-0.5B-Instruct or Qwen3-0.6B, then Qwen3.5-0.8B** (about 1 to 2 hours per run, CALCULATED). fp32, rank 16, all 7 projections, max length 384, batch 1, accumulation 4. First a 20-step speed check at 4, 6 and 8 threads (tokens/s and peak RAM): above 58.8 tokens/s beats the Haswell run; under 40 means something is wrong. Success: held-out answers beat the base model; the adapter converts with `convert_lora_to_gguf.py` and runs in llama.cpp b13024.
4. **A ~17M-parameter TinyStories model from scratch** (overnight for a first run, 1 to 2 weeks to about 20 tokens per parameter, CALCULATED). 8,192-token vocabulary, width 384, 8 layers, context 256; checkpoint every 30 minutes.
5. **Whisper-base fine-tune** (about 1 hour for one hour of audio × 5 epochs, CALCULATED).

Stretch: a Piper fine-tune on 30 minutes of generated audio, 3 to 14 days (CALCULATED), after 1 to 5.

## 6. Honest limits

- **A useful 1B+ model from scratch**: 1B parameters × 20B tokens × 6 = 1.2e20 FLOP, about 25 years at 150 GFLOP/s (CALCULATED); AdamW state alone is 16 GB. Even 125M parameters at 2.5B tokens is about 4 months.
- **Full fine-tuning above about 0.6B** does not fit: 16 bytes per parameter × 0.8B = 12.8 GB before activations.
- **LoRA at 4B** is about 9 hours per 300,000 tokens, with unverified CPU 4-bit math.
- **Every 5700G figure here is CALCULATED.** Experiment 3's 20-step speed check is the number that matters most.

## Sources (read 10 December 2026)

- hotaru Qwen2.5-0.5B CPU LoRA card: https://huggingface.co/tiedanshenlvu/hotaru-qwen2.5-0.5b-lora
- Banking77 Qwen2.5-0.5B CPU LoRA card: https://huggingface.co/Riz695/qwen2.5-0.5b-banking77-lora
- Unsloth CPU training PR (October 2026): https://github.com/unslothai/unsloth-zoo/pull/1970
- llama.cpp CPU LoRA draft PR #31258 (opened 27 October 2026): https://github.com/ggml-org/llama.cpp/pull/31258
- CPU TinyStories benchmarks: https://github.com/EdwardA113/from-scratch-llm
- Windows CPU-only LLM project (September 2026): https://github.com/jimbuido08/llm-from-scratch
- llama2.c (2023): https://github.com/karpathy/llama2.c
- Piper training docs: https://github.com/OHF-Voice/piper1-gpl/blob/main/docs/TRAINING.md
- Hackaday on training a Piper voice from one phrase (9 July 2025): https://hackaday.com/2025/07/09/how-to-train-a-new-voice-for-piper-with-only-a-single-phrase
- Pocket TTS: https://github.com/kyutai-labs/pocket-tts and https://huggingface.co/kyutai/pocket-tts
- NeuTTS Air: https://huggingface.co/neuphonic/neutts-air and https://github.com/neuphonic/neuTTS
- KVoiceWalk: https://github.com/RobViren/kvoicewalk
- Kokoro fine-tuning discussion: https://huggingface.co/hexgrad/Kokoro-82M/discussions/10
- F5-TTS licence: https://huggingface.co/SWivid/F5-TTS ; XTTS-v2 licence: https://huggingface.co/coqui/XTTS-v2
- Whisper fine-tuning: https://huggingface.co/blog/fine-tune-whisper and https://huggingface.co/learn/audio-course/chapter5/hands_on
- SetFit: https://huggingface.co/blog/setfit ; Model2Vec: https://github.com/MinishLab/model2vec
- torch-directml: https://pypi.org/project/torch-directml ; AMD PyTorch on Windows release notes: https://www.amd.com/en/resources/support-articles/release-notes/RN-AMDGPU-WINDOWS-PYTORCH-7-2.html
- IPEX end of life: https://intel.github.io/intel-extension-for-pytorch ; ZenDNN: https://www.amd.com/en/developer/zendnn.html
- PyTorch CPU tuning guide: https://docs.pytorch.org/tutorials/recipes/recipes/tuning_guide.html
