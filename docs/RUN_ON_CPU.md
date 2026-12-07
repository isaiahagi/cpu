# Run a model on your CPU only

This page shows how to load and run a language model with no graphics card, using the same programs and flags as our tests. The speeds are the ones we measured on one PC (Ryzen 7 5700G, 16 GB DDR4-3200, Windows 11); yours will differ.

## 1. Pick a model that fits

- The model file has to fit in memory next to Windows and your other programs. On a 16 GB PC we treat files up to about 10.5 GB as fitting. Larger files can still run, because Windows reads the parts it needs from the SSD, but they are slower and the speed varies more (see the Qwen4 note in [MODEL_SURVEY.md](MODEL_SURVEY.md)).
- Speed is limited by how fast your processor can read memory. A model can write at most `memory speed / bytes read per token` tokens per second. For a dense model the bytes per token are about the file size; a mixture-of-experts model reads only its active part (see the [glossary](GLOSSARY.md)).
- Close other programs. In our tests a 3D program drawing on the integrated graphics cut the measured memory speed by 42 to 48 percent ([results](../results/phase3_pc_noise.md)).

## 2. llama.cpp (the program our tests use)

1. Download the CPU build for Windows from the [llama.cpp releases](https://github.com/ggml-org/llama.cpp/releases). We use release b13024, file `llama-b13024-bin-win-cpu-x64.zip`, and unpack it into a folder. This build has no graphics backend at all, so nothing can run on a graphics card.
2. Download a model in GGUF format from Hugging Face (see [MODEL_SURVEY.md](MODEL_SURVEY.md) for ones we tried).
3. Write one answer and exit:

```powershell
llama-completion.exe -m model.gguf -p "Explain what a CPU cache is in two sentences." -n 128 -t 4 -ngl 0 --temp 0 -no-cnv
```

`-t 4` is the number of threads. More is not better: on our 16-thread processor 4 to 8 threads were fastest, and for the fastest model 4 threads were best with an empty chat and 5 with 2048 tokens of earlier chat ([results](../results/phase3_st_threads.md)). `-ngl 0` keeps every layer on the CPU. At the end the program prints timing lines; the `eval time` line shows the tokens per second of the answer.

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

`llama-bench` does not run the sampling step, so real chat can be a little slower.

## 3. Proof that it ran on the CPU

[`benchmarks/phase3/make_proof.py`](../benchmarks/phase3/make_proof.py) runs `llama-completion` on one model with the flags above, keeps the complete log of the run, and draws the important lines as an image. The images are renderings of the logs, not screenshots of a window. Every image has its full log next to it in [results/proof](../results/proof).

What we have so far, all on the test PC, CPU only:

- **Qwen4-35B-A3B** (a 21.3 GB file on a PC with 16 GB of memory): the log of a short run ([log](../results/proof/qwen4-35b-a3b-iq1s.log.txt), [image](../results/proof/qwen4-35b-a3b-iq1s.svg); 23 generated tokens at 8.35 tokens/s, one run) and **real screenshots** of a 320-token answer with a live-stats window next to it: [while writing](../results/proof/qwen4-live-2.png) and [finished](../results/proof/qwen4-live-3.png) (9.0 tokens/s after the first token; [answer](../results/proof/qwen4-live.answer.txt), [token counts](../results/proof/qwen4-live.tokens.csv), [server log](../results/proof/qwen4-live-server.log.txt)). A first run of the same demo gave 9.4 tokens/s ([data](../results/proof/qwen4-live-run1.tokens.csv)).

![Qwen4-35B-A3B answering on the CPU only, with live stats](../results/proof/qwen4-live-2.png)

The screenshots are captures of two console windows that [`benchmarks/phase3/live_demo/run_demo.ps1`](../benchmarks/phase3/live_demo/run_demo.ps1) opens: one shows the answer as it is written, the other shows processor, graphics chip, memory and SSD use once per second. The graphics line counts every program on the PC, not only the model; this llama.cpp build has no graphics backend.

## 4. Ollama

Ollama is a friendly wrapper around llama.cpp. On the PC we tested (Ollama 0.40.16, Windows) it **uses the integrated graphics chip by default**: its log said `offloaded 29/29 layers to GPU` and named an AMD Radeon graphics device (Vulkan). That chip shares the processor's memory, so it is not a separate pool of fast memory, and the speed is not a CPU-only number.

To keep every layer on the CPU, set `num_gpu` to 0. Per request, through the API:

```powershell
$body = @{ model = "llama3.2:3b"; prompt = "Say hello."; stream = $false; options = @{ num_gpu = 0; num_thread = 4 } } | ConvertTo-Json
Invoke-RestMethod -Uri http://127.0.0.1:11434/api/generate -Method Post -Body $body -ContentType "application/json"
```

The reply includes `eval_count` and `eval_duration` (in nanoseconds): tokens per second is `eval_count / eval_duration * 1e9`. [`benchmarks/phase3/make_proof_ollama.py`](../benchmarks/phase3/make_proof_ollama.py) does this and keeps the lines the Ollama server wrote to its log while loading the model.

We have not yet run this on the test PC, so `num_gpu = 0` is Ollama's documented way and not yet something we have checked ourselves. The proof run is next; its log and image will be linked here.

## 5. What to expect

See the tables in the [README](../README.md) and [MODEL_SURVEY.md](MODEL_SURVEY.md). With nothing else running, our best result is about 64 tokens per second from a mixture-of-experts model that reads only 0.6B weights per token (SmallThinker). The next fastest was a ternary 2B model at 48 and, among the models we added in Phase 3, 32 to 37. Big models run too, but slowly: Qwen4-35B-A3B and Inkling 2 Mini at about 8 to 9 tokens per second.
