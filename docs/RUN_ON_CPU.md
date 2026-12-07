# Run a model on your CPU only

This page shows how to load and run a language model with no graphics card, using the same programs and flags as our tests. The speeds are the ones we measured on one PC (Ryzen 7 5700G, 16 GB DDR4-3200, Windows 11); yours will differ.

## 1. Pick a model that fits

- The model file has to fit in memory next to Windows and your other programs. On a 16 GB PC we treat files up to about 10.5 GB as fitting. Larger files can still run (Qwen4 did, from a file bigger than memory). The likely way is that Windows reads the parts it needs from the SSD, but we did not test that, and we have no run of the same model from a file that fits (see the Qwen4 note in [MODEL_SURVEY.md](MODEL_SURVEY.md)).
- Speed is limited by how fast your processor can read memory. A model can write at most `memory speed / bytes read per token` tokens per second. For a dense model the bytes per token are about the file size; a mixture-of-experts model reads only its active part (see the [glossary](GLOSSARY.md)).
- Close other programs. In our tests a 3D program drawing on the integrated graphics cut the measured memory speed by 42 to 48 percent ([results](../results/phase3_pc_noise.md)).

## 2. llama.cpp (the program our tests use)

1. Download the CPU build for Windows from the [llama.cpp releases](https://github.com/ggml-org/llama.cpp/releases). We use release b13024, file `llama-b13024-bin-win-cpu-x64.zip`, and unpack it into a folder. This build has no graphics backend at all (`llama-server.exe --list-devices` lists no device, [evidence](../results/proof/llama-cpp-b13024-cpu-build.txt)), so nothing can run on a graphics card.
2. Download a model in GGUF format from Hugging Face (see [MODEL_SURVEY.md](MODEL_SURVEY.md) for ones we tried).
3. Write one answer and exit:

```powershell
llama-completion.exe -m model.gguf -p "Explain what a CPU cache is in two sentences." -n 128 -t 4 -ngl 0 --temp 0 -no-cnv
```

`-t 4` is the number of threads. More is not better: on our 16-thread processor 4 to 8 threads were fastest, and for the fastest model 4 threads gave the highest speed with an empty chat and 5 threads with 2048 tokens of earlier chat (not clearly above every other count, see the [results](../results/phase3_st_threads.md)). `-ngl 0` keeps every layer on the CPU. At the end the program prints timing lines; the `eval time` line shows the tokens per second of the answer.

4. Chat in your browser:

```powershell
llama-server.exe -m model.gguf -t 4 -c 4096 -ngl 0 --port 8080
```

then open `http://localhost:8080`.

5. Measure the speed the way our papers do:

```powershell
llama-bench.exe -m model.gguf -p 0 -n 128 -t 4 -r 3
llama-bench.exe -m model.gguf -p 0 -n 128 -t 4 -r 3 -d 2048   # with 2048 tokens of earlier chat
```

`llama-bench` does not run the sampling step, so real chat can be slower (see the table in section 3).

## 3. Proof that it ran on the CPU

[`benchmarks/phase3/make_proof.py`](../benchmarks/phase3/make_proof.py) runs `llama-completion` on one model with the flags above, keeps everything the program printed (the `$` line at the top of each log is rebuilt by the script and leaves out `-no-cnv` and `--no-display-prompt`), and draws the important lines as an image. The images are renderings of the logs, not screenshots of a window. Every image has its full log next to it in [results/proof](../results/proof).

What we have so far, all on the test PC, CPU only:

- **Qwen4-35B-A3B** (a 19.8 GiB, 21.3 GB, file on a PC with 15.4 GiB of visible memory): the log of a short run with 4 threads ([log](../results/proof/qwen4-35b-a3b-iq1s.log.txt), [image](../results/proof/qwen4-35b-a3b-iq1s.svg); `-n 24`, the log counts 23 timed steps, 8.35 tokens/s, one run) and **real screenshots** of a 320-token answer with 6 threads and a live-stats window next to it: [early](../results/proof/qwen4-live-1.png), [while writing](../results/proof/qwen4-live-2.png) and [finished](../results/proof/qwen4-live-3.png) (9.8 tokens/s after the first token; [answer](../results/proof/qwen4-live.answer.txt), [token counts](../results/proof/qwen4-live.tokens.csv), [server log](../results/proof/qwen4-live-server.log.txt)). Two earlier complete runs of the same demo, before we changed some labels in the stats window, gave 9.4 tokens/s ([token counts](../results/proof/qwen4-live-run1.tokens.csv); no server log was kept) and 9.0 ([token counts](../results/proof/qwen4-live-run2.tokens.csv), [server log](../results/proof/qwen4-live-run2-server.log.txt)). The server log of the live run does not name a device; the evidence that the build is CPU only is in [llama-cpp-b13024-cpu-build.txt](../results/proof/llama-cpp-b13024-cpu-build.txt).

![Qwen4-35B-A3B answering on the CPU only, with live stats](../results/proof/qwen4-live-2.png)

**One CPU-only run of each other model** (the same prompt, up to 96 generated tokens, `llama-completion` with `-ngl 0`; each log has an image drawn from it; 4 threads, except Ling-3.0-tiny, Inkling 2 Mini and Ternary-Bonsai-2.5-27B with 6, the counts of the survey; SmallThinker stopped after 75 tokens and Gemma after 48):

| Model | Decode speed in this run (tokens/s) | Log | Image |
|---|---|---|---|
| SmallThinker-4B-A0.6B | 55.3 | [log](../results/proof/smallthinker-4b-a0.6b-q4_0.log.txt) | [image](../results/proof/smallthinker-4b-a0.6b-q4_0.svg) |
| DeepSeek-R1-Distill-Qwen-1.5B | 31.8 | [log](../results/proof/deepseek-r1-distill-qwen-1.5b-q4km.log.txt) | [image](../results/proof/deepseek-r1-distill-qwen-1.5b-q4km.svg) |
| LFM2.5-8B-A1B | 28.6 | [log](../results/proof/lfm2.5-8b-a1b-q4_0.log.txt) | [image](../results/proof/lfm2.5-8b-a1b-q4_0.svg) |
| LFM3-1.7B | 28.0 | [log](../results/proof/lfm3-1.7b-q4km.log.txt) | [image](../results/proof/lfm3-1.7b-q4km.svg) |
| Ling-3.0-tiny | 24.3 | [log](../results/proof/ling-3.0-tiny-q4km.log.txt) | [image](../results/proof/ling-3.0-tiny-q4km.svg) |
| Gemma-4-E2B | 21.8 | [log](../results/proof/gemma-4-e2b-q4km.log.txt) | [image](../results/proof/gemma-4-e2b-q4km.svg) |
| DeepSeek-R1-0528-Qwen3-8B | 7.3 | [log](../results/proof/deepseek-r1-0528-qwen3-8b-q4km.log.txt) | [image](../results/proof/deepseek-r1-0528-qwen3-8b-q4km.svg) |
| Inkling 2 Mini (UD-IQ2_XXS) | 5.6 | [log](../results/proof/inkling-2-mini-iq2xxs.log.txt) | [image](../results/proof/inkling-2-mini-iq2xxs.svg) |
| Ternary-Bonsai-2.5-27B | 3.75 | [log](../results/proof/ternary-bonsai-2.5-27b-q2_0.log.txt) | [image](../results/proof/ternary-bonsai-2.5-27b-q2_0.svg) |

These are single, cold runs with a real prompt, and they are not the survey numbers. For the four mixture-of-experts models in this table they are lower than the blocked survey with the same thread counts (SmallThinker 55 against 62.8, Ling 24 against 36, LFM2.5 29 against 36, Inkling 5.6 against 9.0); the Qwen4 run above is not (8.35 against 8.1). For the dense models they are 2 to 14 percent lower. We did not measure why. `llama-bench` feeds made-up tokens and skips the step that picks the next word, so real text may behave differently, and a cold start (the first prompt after loading) is slow. Use the survey table for speeds and these runs only as evidence that the models run on the CPU.

The screenshots are captures of two console windows that [`benchmarks/phase3/live_demo/run_demo.ps1`](../benchmarks/phase3/live_demo/run_demo.ps1) opens: one shows the answer as it is written, the other shows processor, graphics chip, memory and SSD use once per second. The graphics line counts every program on the PC, not only the model; this llama.cpp build has no graphics backend.

What the screenshots are and are not:

- A short hidden question ("Say hello in five words.") runs before the shown answer, so that the model is loaded. The shown speed is an average since the first token, which includes the start of the answer (the speed shown after 40 to 44 tokens was 6.8 to 9.0 tokens/s in the three runs, the final average 9.0 to 9.8).
- The demo's server is `llama-server`, which on this PC had n-gram self-speculation switched on by a user setting ([How we measure](HOW_WE_MEASURE.md)). The kept server log is trimmed, so we cannot show whether it drafted (in the quiz of the same model about 1 percent of the tokens came from accepted drafts). The speeds of the demo are therefore not clean speed measurements; the survey speed of the same model (8.1 tokens/s) comes from `llama-bench`.
- The stats window is refreshed about once per second but can be up to two seconds behind the left window. Each image is two window captures taken one after the other and joined.
- Three lines in the windows are fixed text from our scripts and not measurements: the setup line (CPU build, `-ngl 0`) in each window and the model file size. The first graphics line is system-wide; the second is the model server process only (the same Windows counter, filtered by process).
- The answer text is the model's own and was not checked. Some of it is wrong about this very run, so it is no evidence of the model's quality or of how the run works.

## 4. Ollama

Ollama is a friendly wrapper around llama.cpp. On the PC we tested (Ollama 0.40.16, Windows) the integrated graphics chip was in use: its log said `offloaded 29/29 layers to GPU` and named an AMD Radeon graphics device (Vulkan). That is because the environment variable `OLLAMA_IGPU_ENABLE` is set to 1 on this PC; with it unset, Ollama's oldest log on this PC says it dropped the integrated GPU ([log lines](../results/proof/ollama-igpu-log-lines.txt)). The chip shares the processor's memory, so it is not a separate pool of fast memory, and the speed with it on is not a CPU-only number.

To keep every layer on the CPU, set `num_gpu` to 0. Per request, through the API:

```powershell
$body = @{ model = "llama3.2:3b"; prompt = "Say hello."; stream = $false; options = @{ num_gpu = 0; num_thread = 4 } } | ConvertTo-Json
Invoke-RestMethod -Uri http://127.0.0.1:11434/api/generate -Method Post -Body $body -ContentType "application/json"
```

The reply includes `eval_count` and `eval_duration` (in nanoseconds): tokens per second is `eval_count / eval_duration * 1e9`. [`benchmarks/phase3/make_proof_ollama.py`](../benchmarks/phase3/make_proof_ollama.py) does this and keeps the lines the Ollama server wrote to its log while loading the model.

We ran exactly this on the test PC with `llama3.2:3b` (one run of 90 generated tokens, 4 threads). The Ollama server log says `loaded CPU backend ... ggml-cpu-haswell.dll`, `no usable GPU found` and `CPU model buffer size = 618.98 MiB`, and the reply reports 17.5 tokens per second ([log](../results/proof/ollama-llama3.2-3b.log.txt), [image rendered from the log](../results/proof/ollama-llama3.2-3b.svg)). For comparison, `llama-bench` gave 17.7 for the same model in the llama.cpp program of this repository (with 5 threads; the Ollama run used 4). The same log also has two lines about `ngram-simple`: a Windows user variable on this PC (`LLAMA_ARG_SPEC_TYPE`, see [How we measure](HOW_WE_MEASURE.md)) switches on n-gram self-speculation in llama.cpp programs that read it, Ollama's runner included. In this run it made no drafts (`#gen drafts = 0`), so it did not change the speed.

## 5. What to expect

See the tables in the [README](../README.md) and [MODEL_SURVEY.md](MODEL_SURVEY.md). With nothing else running, our best result is about 64 tokens per second from a mixture-of-experts model that reads only 0.6B weights per token (SmallThinker). The next fastest was a ternary 2B model at 48 and, among the models we added in Phase 3, 32 to 37. Big models run too, but slowly: Qwen4-35B-A3B and Inkling 2 Mini at about 8 to 9 tokens per second.
