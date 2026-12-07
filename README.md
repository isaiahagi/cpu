<div align="center">
  <h1>cpu</h1>
  <p><strong>fast local intelligence. no graphics card required.</strong></p>
  <p>open research into high-speed, cpu-only language model inference.</p>
  <img alt="Research phase 3" src="https://img.shields.io/badge/research-phase%203-blue?style=flat-square">
  <img alt="CPU only" src="https://img.shields.io/badge/inference-CPU%20only-555555?style=flat-square">
  <img alt="Peak generation speed 61 tokens per second" src="https://img.shields.io/badge/peak-61%20tok%2Fs-238636?style=flat-square">
  <img alt="Every number reproducible" src="https://img.shields.io/badge/numbers-reproducible-8957e5?style=flat-square">
  <p><a href="#research">research</a> · <a href="#results-so-far">results</a> · <a href="#benchmarks">benchmarks</a> · <a href="#hardware">hardware</a> · <a href="#reproduce">reproduce</a> · <a href="#roadmap">roadmap</a></p>
</div><hr>

## research

`cpu` is an independent research project about how fast a capable language model can write text on an ordinary computer processor, with no graphics card.

Our target is a sustained **40–50+ tokens per second** from models with 2–4 GB of weights, without a noticeable loss in reasoning, coding or instruction following.

We measure first and optimize second. Every number in this repository comes with the command that produced it, the raw data, and the conditions it was measured under. A number that was calculated and not measured is labelled as calculated.

We look at memory bandwidth, mixture-of-experts models, sparse activation, ternary weights, CPU kernels and speculative decoding.

## results so far

1. **Memory speed is the limit, not the processor's math.** This PC reads memory at about 41.7 GB/s at best. A model's speed is that number divided by the bytes it has to read for each word it writes. ([paper 1](papers/01-memory-bandwidth-limits.md), [paper 3](papers/03-context-slowdown-profiling.md))
2. **The fastest model we found is SmallThinker-4B-A0.6B at about 61 tokens/s** with an empty chat. It is a mixture-of-experts model: it holds 4B weights but reads only about 0.6B of them per token. ([paper 2](papers/02-eight-model-benchmark.md))
3. **Long chats slow it down.** At 2048 tokens of chat it writes about 38–40 tokens/s, and about 19 at 8192. The slow part is the attention step, which reads memory at about 7 GB/s while the weight steps read at 36–38 GB/s. ([paper 3](papers/03-context-slowdown-profiling.md))
4. **Turning flash attention off speeds up long chats**: +20% at 2048 tokens and +56% at 8192 (and 7% slower with an empty chat). ([paper 4](papers/04-flash-attention-off-speedup.md)) The model's answers move by no more than they move when you simply change the thread count, so the setting is inside the model's own noise level. ([results](results/phase3_fa_off_kld.md))
5. **A new attention kernel for long chats** passes llama.cpp's own test suite (6218 of 6218 cases) and our accuracy tests, with smaller errors than the stock kernel. The patch is in [patches](patches). Its speed result is still being measured. ([correctness results](results/phase3_kernel_correctness.md))
6. **Some ideas that did not work.** Storing the output head in fewer bits changes the model's top word for 1 token in 22 (5.5 bits) to 1 in 8 (4.5 bits). An 8-bit KV cache gave no speed gain. ([head results](results/phase3_head_kld.md))
7. **Other programs matter as much as the code.** With Roblox Studio drawing on the integrated graphics, the measured memory read speed fell from 41 to 22 GB/s. Close everything else before you benchmark. ([results](results/phase3_pc_noise.md))

## benchmarks

<div align="center">
  <h1>61 tok/s</h1>
  <p>SmallThinker-4B-A0.6B · 4 CPU threads · CPU-only · empty chat</p>
</div>

Speed is tokens per second written (decode), best thread count per model, median of repeated runs ([paper 2](papers/02-eight-model-benchmark.md)). Quality is the share of the first 30 questions of each test answered correctly, so the intervals are wide.

| Model | Type | Threads | Empty chat | 2048-token chat | GSM8K (math) | HumanEval (code) | IFEval (instructions) |
|---|---|---|---|---|---|---|---|
| SmallThinker-4B-A0.6B | mixture of experts | 4 | **60.9** | **38.4** | 77% | 100% | 83% |
| Ternary-Bonsai-2 2B | ternary | 8 | 46.8 | 33.7 | 70% | 60% | 67% |
| BitNet b1.58 2B4T (community file) | ternary | 6 | 35.8 | 22.8 | 3% (the file prints nonsense) | 0% | 3% |
| Qwen3.5-2B | dense | 4 | 24.6 | 22.6 | 67% | 63% | 77% |
| Ternary-Bonsai-2 4B | ternary | 8 | 19.9 | 17.5 | 87% | 93% | 87% |
| Llama-3.2-3B | dense | 5 | 15.3 | 11.4 | 87% | 83% | 63% |
| Qwen3-4B-Instruct | dense | 6 | 11.7 | 8.6 | 93% | 97% | 80% |
| Qwen3.5-4B | dense | 6 | 9.0 | 8.6 | 93% | 100% | 87% |

<sub>All runs use unmodified llama.cpp b13024 (CPU backend) on a quiet machine. The wider model survey for Phase 3 (more recent open models, CPU only) is in progress and will be added here with the same method.</sub>

## hardware

| | |
|---|---|
| **Processor** | AMD Ryzen 7 5700G (8 cores / 16 threads, AVX2, no AVX-512) |
| **Memory** | 16 GB DDR4-3200, dual channel (two 8 GB modules) |
| **Acceleration** | CPU only; no GPU offload |
| **Inference backend** | [llama.cpp](https://github.com/ggml-org/llama.cpp) b13024 |
| **Operating system** | Windows 11 |

### memory bandwidth

| Threads | Measured read bandwidth |
|---|---|
| 3 | **41.7 GB/s** |
| 8 | 25.3 GB/s |
| 16 | ~23 GB/s |

More threads do not mean more memory bandwidth on this PC. We do not know why yet; a guess we have not tested is that too many simultaneous streams hurt single-rank memory modules.

### what steals bandwidth

| Running at the same time | Measured read speed (3 threads) |
|---|---|
| nothing else | 41.3 GB/s |
| Roblox Studio drawing a 3D scene | 21.6 GB/s |
| a model download in progress | 25.0 GB/s |

The integrated graphics chip shares the processor's memory. Details and caveats are in [results/phase3_pc_noise.md](results/phase3_pc_noise.md).

## reproduce

You need Windows, a recent AVX2 processor, the llama.cpp b13024 CPU build, and the model files. Close other programs first.

```powershell
# memory speed (build once with: cl /O2 /arch:AVX2 membw.c)
benchmarks\membw\membw.exe --modes read --threads 3 --mib 1024 --passes 20

# blocked, randomized A/B speed test of two settings (specs are declared before the run)
python benchmarks\phase3\speed_ab.py benchmarks\phase3\spec_kernel_st.json

# how far a change moves the model's answers (KL divergence against the original)
python benchmarks\phase3\kld_compare.py text
python benchmarks\phase3\kld_compare.py base models\MODEL.gguf TAG
python benchmarks\phase3\kld_compare.py cmp models\OTHER.gguf TAG LABEL -- --flash-attn off

# the attention kernel: apply to an unpacked b13024 source tree, then build
git apply -p2 patches\ggml-cpu-fa-gqa-decode.patch
powershell benchmarks\phase3\build_gqa.ps1
```

Model files are not stored here. The scripts in [benchmarks/setup](benchmarks/setup) download them from Hugging Face and check their SHA256.

## roadmap

| Phase | Status |
|---|---|
| Literature review and hypotheses ([RESEARCH](docs/RESEARCH.md), [HYPOTHESES](docs/HYPOTHESES.md)) | Complete |
| Hardware and memory bandwidth measurements | Complete |
| Baseline speed of eight small models | Complete |
| Quality evaluation (GSM8K, HumanEval, IFEval, 30 questions each) | Complete; larger runs planned |
| Where the time goes at long context | Complete |
| Long-context speed-up by turning flash attention off | Complete; answer-quality question settled at noise level |
| New attention kernel for long context | Built and correct; speed measurement in progress |
| Speculative decoding on mixture-of-experts models | Measuring (expert reuse measured, check cost next) |
| Wider survey of recent open models, CPU only | In progress |
| Reproducible cross-hardware evaluation | Planned |

## papers

Plain-language write-ups of what we measured. Licensed CC BY 4.0, see [LICENSE-PAPERS.md](LICENSE-PAPERS.md).

1. [Why small AI models are slow on ordinary CPUs: a memory bandwidth study](papers/01-memory-bandwidth-limits.md)
2. [Speed, memory use, and accuracy of eight small language models on a Ryzen 7 5700G](papers/02-eight-model-benchmark.md)
3. [Where does the time go when a language model reads a long context? Per-operation timing on a CPU](papers/03-context-slowdown-profiling.md)
4. [A setting that speeds up long context on a CPU: turning flash attention off](papers/04-flash-attention-off-speedup.md)

Scripts are in [benchmarks](benchmarks), patches in [patches](patches), and all raw and summary results in [results](results).

## documentation

- [docs/RESEARCH.md](docs/RESEARCH.md): the literature review, the math of the memory limit, and the experiment plan we started from (written before any measurement; it has an update note at the top).
- [docs/HYPOTHESES.md](docs/HYPOTHESES.md): the scoreboard of what we predicted and what held up.

## contributing

Interested in CPU inference, quantization or low-level optimization? Reproducible benchmarks, research feedback and technical discussions are welcome. When you report a result, include your hardware, the model and quantization, the backend version, the thread count, and what else was running.

<hr>
<div align="center">
  <p>built for local intelligence.</p>
  <p><a href="https://github.com/isaiahagi">github</a> · <a href="https://x.com/IsaiahSrc">x</a> · <a href="https://isaiahboyd.xyz">portfolio</a></p>
</div>
