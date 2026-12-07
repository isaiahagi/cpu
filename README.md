<div align="center">
  <h1>cpu</h1>
  <p><strong>fast local intelligence. no graphics card required.</strong></p>
  <p>open research into high-speed, cpu-only language model inference.</p>
  <img alt="Research phase 3" src="https://img.shields.io/badge/research-phase%203-blue?style=flat-square">
  <img alt="CPU only" src="https://img.shields.io/badge/inference-CPU%20only-555555?style=flat-square">
  <img alt="Peak generation speed 64 tokens per second" src="https://img.shields.io/badge/peak-64%20tok%2Fs-238636?style=flat-square">
  <img alt="Measured and calculated numbers are labelled" src="https://img.shields.io/badge/numbers-labelled-8957e5?style=flat-square">
  <p><a href="#research">research</a> · <a href="#results-so-far">results</a> · <a href="#benchmarks">benchmarks</a> · <a href="#hardware">hardware</a> · <a href="#reproduce">reproduce</a> · <a href="#roadmap">roadmap</a></p>
</div><hr>

## research

`cpu` is an independent research project about how fast a capable language model can write text on an ordinary computer processor, with no graphics card.

Our target is a sustained **40–50+ tokens per second** from models with 2–4 GB of weights, without a noticeable loss in reasoning, coding or instruction following.

We measure first and optimize second. Every measured number in this repository comes with the command that produced it, the raw data and the conditions it was measured under, with a few exceptions that are listed in [docs/HOW_WE_MEASURE.md](docs/HOW_WE_MEASURE.md). A number that was calculated and not measured is labelled as calculated.

We look at memory bandwidth, mixture-of-experts models, sparse activation, ternary weights, CPU kernels and speculative decoding.

## results so far

1. **Memory speed is the limit, not the processor's math.** This PC reads memory at about 41.7 GB/s at best. A model can write at most that number divided by the bytes it reads for each token. In paper 2 real speeds were about 60 to 75 percent of that ceiling; on a quiet PC in Phase 3 seven dense 4-bit models reached 71 to 100 percent of a 41 GB/s ceiling (calculated from speed times file size, [table](docs/MODEL_SURVEY.md)). ([paper 1](papers/01-memory-bandwidth-limits.md), [paper 2](papers/02-eight-model-benchmark.md), [paper 3](papers/03-context-slowdown-profiling.md))
2. **The fastest model we found is SmallThinker-4B-A0.6B at about 64 tokens/s** with an empty chat (62.8, 63.3 and 64.5 in three runs on a quiet PC with 4 threads, 63.7 on average over their 12 launches, or 63.6 without one launch that began with the machine 41% busy; paper 2 measured 61, when the machine load was not recorded). It is a mixture-of-experts model: it holds 4B weights but reads only about 0.6B of them per token. ([paper 2](papers/02-eight-model-benchmark.md), [thread test](results/phase3_st_threads.md))
3. **Long chats slow it down.** At 2048 tokens of chat it writes about 38–40 tokens/s, and about 18–19 at 8192. The slow part is the attention step, which reads memory at about 7 GB/s while the weight steps read at 36–38 GB/s. ([paper 3](papers/03-context-slowdown-profiling.md))
4. **Turning flash attention off speeds up long chats**: +20% at 2048 tokens and +56% at 8192 (interval +34% to +79%, and the default setting ran at two different speeds at 8192), and 7% slower with an empty chat. ([paper 4](papers/04-flash-attention-off-speedup.md)) It moves the model's answers a little more than a change of thread count does (mean KL divergence 0.0053 against 0.0045 to 0.0046 for the thread-count controls; at the edge of the noise level, because the verdict depends on how the limit is set), so we do not call it free. ([results](results/phase3_fa_off_kld.md))
5. **A new attention kernel for long chats makes SmallThinker 34% faster at 2048 tokens (38.8 to 52.0 tokens/s) and 73% faster at 8192 tokens (18.9 to 32.8)**, with no clear change at an empty chat. ([paper 5](papers/05-new-attention-kernel.md), [speed results](results/phase3_kernel_speed.md))
   - **Other thread counts.** At 2048 tokens the gain was 33 to 36% with 4, 5 and 6 threads (35.5, 32.7 and 33.8%; one old-code launch with 4 threads began with the machine 42% busy, and without it the 4-thread gain is 34.4%). We did not test whether the gain differs between thread counts. ([results](results/phase3_kernel_threads.md))
   - **Against other settings.** It beats turning flash attention off by 17% at 8192 tokens (clear) and by about 10% at 2048 tokens (not clear). Against the unmodified official build, which was 4 and 13 percent faster than our own build's old code at 2048 and 8192 tokens, it is 1.29 and 1.53 times as fast (52.0 against 40.4, and 32.8 against 21.4).
   - **A second model.** On Llama 3.2 3B it is 15.5% faster at 2048 tokens (13.14 to 15.18 tokens/s, clear) and not clearly different from turning flash attention off (+2%). ([results](results/phase3_kernel_llama_speed.md))
   - **Tests.** It passed every test we ran: all 6218 flash-attention cases of llama.cpp's own backend test (only some of them reach the new kernel) and our own float64 comparison, where its largest error was smaller than the stock kernel's (2.9e-6 against 9.9e-6). The patch is in [patches](patches). ([correctness results](results/phase3_kernel_correctness.md))
   - **Answers.** It moves the model's answers no more than a change of thread count does (mean KL divergence 0.0042 to 0.0045 against 0.0045 to 0.0046), so it is inside the noise level of this model. That test used contexts of up to 512 tokens only, and the noise level rests on two controls. ([answer-shift results](results/phase3_kl_controls.md))
6. **Fewer bits for the output head is not free.** At 4.5 bits (Q4_K, Q4_0) the model's top token changes for 1 token in 12 to 8 (KL divergence 0.019 to 0.036), 4 to 8 times the noise level. At 5.5 bits the average shift (0.0049) is at the edge of the noise level, but the typical token shifts more than in the controls (median shift 2.6 times the noise, top token differs for 1 in 21), so it is a small real change; its speed is not measured yet. An 8-bit KV cache gave no speed gain at 2048 tokens (not clear at 8192, [paper 4](papers/04-flash-attention-off-speedup.md)). ([head results](results/phase3_head_kld.md))
7. **Other programs on the PC matter a lot.** With Roblox Studio drawing on the integrated graphics, the measured memory read speed fell from 41 to 22–24 GB/s, and with a download running (machine about 67% busy, cause not identified) to 25 GB/s. ([results](results/phase3_pc_noise.md))
8. **Nine more models run on the CPU alone, and none is faster than SmallThinker.** On a quiet PC the fastest of them write 32 to 37 tokens/s with an empty chat (DeepSeek-R1-Distill-1.5B, Ling-3.0-tiny, LFM2.5-8B-A1B, LFM3-1.7B) and 28 to 31 with 2048 tokens of chat. DeepSeek-R1-0528-8B writes 7.6. We are still testing how smart they are. ([survey](docs/MODEL_SURVEY.md), [results](results/phase3_survey_table.md))
9. **Big models run too, slowly.** Qwen4-35B-A3B, Inkling 2 Mini and Ternary-Bonsai-2.5-27B write about 8, 9 and 4 tokens/s with no graphics card. The Qwen4 file (Unsloth's smallest, UD-IQ1_S: 19.8 GiB, 21.3 GB in two parts) is bigger than the 15.4 GiB of memory Windows sees in this PC. On a 10-question math quiz Qwen4 got 10 right and Inkling 9, which is too few questions to say more. GLM 5.3 (at least 75 GB) does not fit. ([results](results/phase3_survey_big_table.md), [quiz](results/phase3_quality_probe.md), [evidence](docs/RUN_ON_CPU.md))
10. **The fastest thread count changed with the chat length** (SmallThinker, official build). With an empty chat 4 threads gave the highest speed (64.5 tokens/s), clearly above 3 and 6 threads and not clearly above 5 (without one low 5-thread launch, 4 against 5 would be clear). With 2048 tokens of chat 5 threads were 6% faster than 4 (clear) and not clearly different from 6. ([results](results/phase3_st_threads.md))

## benchmarks

<div align="center">
  <h1>64 tok/s</h1>
  <p>SmallThinker-4B-A0.6B · 4 CPU threads · CPU-only · empty chat · quiet PC</p>
</div>

Speed is tokens per second written (decode) at the best thread count for each model: the mean of 5 repeats inside one launch ([paper 2](papers/02-eight-model-benchmark.md)). Other launches differed by up to 15% (Llama) and 3% (SmallThinker), so read these as rough values. Quality is the share of the first 30 questions of each test answered correctly, so the intervals are wide.

| Model | Type | Threads | Empty chat (paper 2) | Empty chat, quiet PC (Phase 3) | 2048-token chat (paper 2) | GSM8K (math) | HumanEval (code) | IFEval (instructions) |
|---|---|---|---|---|---|---|---|---|
| SmallThinker-4B-A0.6B | mixture of experts | 4 | **60.9** | **62.8** | **38.4** | 77% | 100% | 83% |
| Ternary-Bonsai-2 2B | ternary | 8 | 46.8 | 48.3 | 33.7 | 70% | 60% | 67% |
| BitNet b1.58 2B4T (community file) | ternary | 6 | 35.8 | 39.2 | 22.8 | 3% (the file prints nonsense) | 0% | 3% |
| Qwen3.5-2B | dense | 4 | 24.6 | 24.9 | 22.6 | 67% | 63% | 77% |
| Ternary-Bonsai-2 4B | ternary | 8 | 19.9 | 21.2 | 17.5 | 87% | 93% | 87% |
| Llama-3.2-3B | dense | 5 | 15.3 | 17.7 | 11.4 | 87% | 83% | 63% |
| Qwen3-4B-Instruct | dense | 6 | 11.7 | 13.5 | 8.6 | 93% | 97% | 80% |
| Qwen3.5-4B | dense | 6 | 9.0 | 10.6 | 8.6 | 93% | 100% | 87% |

<sub>The paper 2 columns use unmodified llama.cpp b13024 (CPU backend); no other heavy work was started on purpose, but the machine load was not recorded. The quiet-PC column is the same models and thread counts measured again in Phase 3 (3 launches each in random order, load recorded, no launch above 30% busy; [results](results/phase3_survey_old_table.md)). It is 1 to 18 percent higher, and we do not know why (other programs running during paper 2 is one possibility).</sub>

#### model survey (Phase 3, quiet PC, official llama.cpp b13024, CPU only)

Nine more models, all with the official llama.cpp build on a quiet PC; the three big ones were timed in a shorter way (see the note below the table) ([survey](docs/MODEL_SURVEY.md), [table](results/phase3_survey_table.md)). Speeds are tokens per second; "2048-token chat" means 2048 tokens of earlier chat.

| Model | Type | File | Threads | Empty chat | 2048-token chat |
|---|---|---|---|---|---|
| SmallThinker-4B-A0.6B (reference, same run) | mixture of experts | 2.3 GiB | 6 | 61.3 | 40.9 |
| DeepSeek-R1-Distill-Qwen-1.5B | dense, distilled | 1.0 GiB | 4 | 36.8 | 28.3 |
| Ling-3.0-tiny | mixture of experts | 4.5 GiB | 6 | 36.3 | 31.2 |
| LFM2.5-8B-A1B | mixture of experts | 4.5 GiB | 4 | 35.9 | 30.7 |
| LFM3-1.7B | dense | 1.0 GiB | 4 | 32.2 | 29.3 |
| Gemma-4-E2B | dense with lookup tables | 2.9 GiB | 4 | 22.9 | 20.1 |
| Inkling 2 Mini (UD-IQ2_XXS) | mixture of experts | 7.9 GiB | 6 | 9.0 | not measured |
| Qwen4-35B-A3B (UD-IQ1_S, Unsloth's smallest file) | mixture of experts | 19.8 GiB (21.3 GB, 2 files) | 6 | 8.1 | not measured |
| DeepSeek-R1-0528-Qwen3-8B | dense, distilled | 4.7 GiB | 4 | 7.6 | 6.1 |
| Ternary-Bonsai-2.5-27B | dense ternary | 7.1 GiB | 6 | 3.8 | not measured |

<sub>The thread count of each model comes from a quick test and is good, not necessarily the best (SmallThinker at 4 threads writes 62.8 to 64.5 with an empty chat). The Inkling, Qwen4 and Bonsai-27B rows used 3 blocks of 2 repeats of 64 tokens, empty chat only; two of their nine launches began with the machine more than 30% busy (59% and 66%, one of them Qwen4's lowest). The Qwen4 file is bigger than the memory of this PC (19.8 GiB against 15.4 GiB visible). Its first repeat was slower than its second in all three launches (4.4 and 4.1 tokens/s in two); we did not test why (reading the file from the SSD is one guess). Mean 8.1, range 6.9 to 10.1; without the launch that began with the machine 59% busy the mean is 8.7. Three complete live runs wrote 9.0, 9.4 and 9.8 tokens/s after the first token. A 10-question math quiz of the two biggest models is in [results](results/phase3_quality_probe.md); the other new models are still being tested.</sub>

#### proof that it runs on the CPU only

A real screenshot of two console windows while Qwen4-35B-A3B writes an answer on this PC. Left: the answer as it is written. Right: live stats about once per second (up to two seconds behind the left window; the graphics line counts every program on the PC, not only the model). The llama.cpp build has no graphics backend and lists no device ([evidence](results/proof/llama-cpp-b13024-cpu-build.txt)). A short hidden question runs first so that the model is loaded, and the speed shown is an average since the first token. The answer text is the model's own and was not checked. More runs, logs and how to repeat them: [docs/RUN_ON_CPU.md](docs/RUN_ON_CPU.md).

![Qwen4-35B-A3B answering on the CPU only, with live stats](results/proof/qwen4-live-2.png)

#### long chats with the new attention kernel (Phase 3, quiet machine, load recorded)

SmallThinker-4B-A0.6B, 4 threads, mean of 4 launches ([details](results/phase3_kernel_speed.md)):

| Context | Old code | Flash attention off | **New kernel** | Official llama.cpp |
|---|---|---|---|---|
| empty | 61.7 | 60.4 | **63.4** | 63.3 |
| 2048 tokens | 38.8 | 47.4 | **52.0** | 40.4 |
| 8192 tokens | 18.9 | 28.0 | **32.8** | 21.4 |

On this quieter machine the empty-chat speed of the official build is 63.3, higher than the 60.9 of paper 2 (paper 2 did not record the machine load, so other programs may have been running).

<sub>The kernel table uses our own build of llama.cpp b13024 with the patch (one program, with switches for the old code, flash attention off and the new kernel), except the last column, which is the unmodified official binary.</sub>

## hardware

| | |
|---|---|
| **Processor** | AMD Ryzen 7 5700G (8 cores / 16 threads, AVX2, no AVX-512) |
| **Memory** | 16 GB DDR4-3200, dual channel (two 8 GB modules) |
| **Acceleration** | CPU only; no GPU offload |
| **Inference backend** | [llama.cpp](https://github.com/ggml-org/llama.cpp) b13024 |
| **Operating system** | Windows 11 |

### memory bandwidth

| Threads | Mean of 3 launches (20 passes each) | 60-second sustained run |
|---|---|---|
| 2 | 38.2 GB/s | |
| 3 | 37.6 GB/s | **41.7 GB/s** |
| 4 | 33.8 GB/s | |
| 8 | 25.2 GB/s | 25.3 GB/s |
| 16 | 23.3 GB/s | |

More threads do not mean more memory bandwidth on this PC. We do not know why yet. A guess we have not tested is that too many simultaneous streams hurt the memory modules (for example if they are single-rank, which we did not check).

### what else was running

| Running at the same time | Measured read speed (3 threads) |
|---|---|
| nothing else | 41.3 GB/s |
| Roblox Studio drawing a 3D scene | 21.6 and 24.0 GB/s (two readings) |
| a model download in progress (machine about 67% busy, cause not identified) | 25.0 GB/s |

The integrated graphics chip shares the processor's memory, which is the likely reason for the Studio case. Details and caveats are in [results/phase3_pc_noise.md](results/phase3_pc_noise.md).

## reproduce

You need Windows, a recent AVX2 processor, the llama.cpp b13024 CPU build, and the model files. Close other programs first.

The scripts assume this folder layout, which is not in the repository (see `.gitignore`): `models/` for model files, `tools/llama.cpp-b13024/` for the official CPU build, `tools/src/llama.cpp-b13024/` for the unpacked source, and `.venv/` with cmake and ninja (the kernel build also needs Visual Studio 2022 Community). The scripts in [benchmarks/setup](benchmarks/setup) download the models from Hugging Face and check their SHA256.

```powershell
# memory speed (build once with: cl /O2 /arch:AVX2 membw.c)
benchmarks\membw\membw.exe --modes read --threads 3 --mib 1024 --passes 20

# blocked, randomized A/B speed test of two settings (specs are declared before the run)
python benchmarks\phase3\speed_ab.py benchmarks\phase3\spec_kernel_st.json

# speed of a list of models with the same method (quick thread test, then blocked timing)
python benchmarks\phase3\model_survey.py survey models\MODEL1.gguf models\MODEL2.gguf
python benchmarks\phase3\survey_table.py survey

# proof that a model runs on the CPU only: the full log and a picture of it go to results\proof
python benchmarks\phase3\make_proof.py LABEL models\MODEL.gguf 4 96
python benchmarks\phase3\make_proof_ollama.py LABEL OLLAMA_MODEL_NAME 4 96

# how far a change moves the model's answers (KL divergence against the original)
python benchmarks\phase3\kld_compare.py text
python benchmarks\phase3\kld_compare.py base models\MODEL.gguf TAG
python benchmarks\phase3\kld_compare.py cmp models\OTHER.gguf TAG LABEL -- --flash-attn off

# the attention kernel: apply the patch to the unpacked source copy, then build it
git apply -p2 patches\ggml-cpu-fa-gqa-decode.patch
powershell benchmarks\phase3\build_gqa.ps1
```

## roadmap

| Phase | Status |
|---|---|
| Literature review and hypotheses ([RESEARCH](docs/RESEARCH.md), [HYPOTHESES](docs/HYPOTHESES.md)) | Complete |
| Hardware and memory bandwidth measurements | Complete |
| Baseline speed of eight small models | Complete |
| Quality evaluation (GSM8K, HumanEval, IFEval, 30 questions each) | Complete; larger runs planned |
| Where the time goes at long context | Complete |
| Long-context speed-up by turning flash attention off | Complete; the answers move by about the noise level (at its edge) |
| New attention kernel for long context | Built, passed every test we ran, and measured: +34% at 2048 tokens, +73% at 8192; second-model check done; answers inside the noise level (tested up to 512 tokens of context) |
| Speculative decoding on mixture-of-experts models | Measuring (expert reuse measured, check cost next) |
| Wider survey of recent open models, CPU only | Speed measured for nine more models, including Qwen4-35B-A3B; answer-quality checks next |
| Reproducible cross-hardware evaluation | Planned |

## papers

Plain-language write-ups of what we measured. Licensed CC BY 4.0, see [LICENSE-PAPERS.md](LICENSE-PAPERS.md).

1. [Why small AI models are slow on ordinary CPUs: a memory bandwidth study](papers/01-memory-bandwidth-limits.md)
2. [Speed, memory use, and accuracy of eight small language models on a Ryzen 7 5700G](papers/02-eight-model-benchmark.md)
3. [Where does the time go when a language model reads a long context? Per-operation timing on a CPU](papers/03-context-slowdown-profiling.md)
4. [A setting that speeds up long context on a CPU: turning flash attention off](papers/04-flash-attention-off-speedup.md)
5. [A faster attention step for long context on a CPU: our own kernel for one-token generation](papers/05-new-attention-kernel.md)

Scripts are in [benchmarks](benchmarks), patches in [patches](patches), and all raw and summary results in [results](results) (start with the [index](results/README.md)).

## documentation

- [docs/RESEARCH.md](docs/RESEARCH.md): the literature review, the math of the memory limit, and the experiment plan we started from (written before any measurement; it has an update note at the top).
- [docs/HYPOTHESES.md](docs/HYPOTHESES.md): the scoreboard of what we predicted and what held up.
- [docs/MODEL_SURVEY.md](docs/MODEL_SURVEY.md): which top open models can run on a 16 GB CPU-only PC, and the calculated and measured speeds.
- [docs/RUN_ON_CPU.md](docs/RUN_ON_CPU.md): how to load and run a model with no graphics card (llama.cpp and Ollama), with proof logs of our runs.
- [docs/HOW_WE_MEASURE.md](docs/HOW_WE_MEASURE.md): the rules, tools and traps of our measurements.
- [docs/GLOSSARY.md](docs/GLOSSARY.md): plain-language meanings of the terms.

## contributing

Interested in CPU inference, quantization or low-level optimization? Reproducible benchmarks, research feedback and technical discussions are welcome. When you report a result, include your hardware, the model and quantization, the backend version, the thread count, and what else was running.

<hr>
<div align="center">
  <p>built for local intelligence.</p>
  <p><a href="https://github.com/isaiahagi">github</a> · <a href="https://x.com/IsaiahSrc">x</a> · <a href="https://isaiahboyd.xyz">portfolio</a></p>
</div>
