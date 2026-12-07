# 100 tokens/s on a plain CPU: where we got, and where we did not

2026-12-07. One PC: Ryzen 7 5700G, 16 GB DDR4-3200, no graphics card. Official llama.cpp b13024, original model files.
Labels: **MEASURED** (our PC), **CALCULATED** (arithmetic from measurements), **CLAIMED** (someone else's number, not tested by us).

## Short answer

| what "100 tokens/s" means | reached? | number |
|---|---|---|
| Total of many requests running at once | **yes** (MEASURED) | SmallThinker: 106 to 111 with 8 requests, 149 to 152 with 16 |
| One request whose answer repeats text it was given | **yes** (MEASURED earlier) | 112 to 139 with n-gram speculation ([results](../results/session2_speculation.md)) |
| One ordinary chat reply | **no** | about 51 to 64 unmodified; up to 76 with a patched output head, at a cost ([levers](SPEED_LEVERS.md)) |

The first row is not a faster chat. With 8 requests each one gets about 14.5 tokens/s, and with 16 about 10.
It helps batch jobs, agents and test runs that ask many things at once.

## The model

SmallThinker-4B-A0.6B-Instruct, Q4_0, 2.30 GiB: 4 billion weights, about 0.6 billion used per token.
On our first 30 questions of three tests it scored 23 (math, GSM8K), 30 (code, HumanEval) and 25 (instructions, IFEval);
Qwen3-4B-Instruct scored 28, 29 and 24 and writes only about 13.5 tokens/s (MEASURED). So it is close to that Qwen
model on code and instructions and weaker on math. 30 questions cannot rank close models.
Those scores come from earlier runs through `llama-server` with parallel requests and n-gram speculation on. The answers
of the throughput runs below were not graded.

## How to run it

```powershell
$env:LLAMA_ARG_SPEC_TYPE = 'none'
llama-server -m SmallThinker-4B-A0.6B-Instruct.Q4_0.gguf -t 8 -np 8 -c 16384 --spec-type none --no-webui
```

Then send 8 or more requests at the same time. `-np 16` gave more total speed and less per request.
Note that `-t 8` is for this use: one chat alone was faster with `-t 4` in our probe (59 against 49.5, one run each).

## The confirm run (MEASURED)

Rules were written before the data ([README](../benchmarks/session2/exp_100/README.md)): a setting "reaches 100" only if all
3 launches do. 32 different prompts per launch, up to 200 tokens each (all 32 answers hit that limit), greedy, no
speculation. Value = all tokens written divided by wall time, prompt reading included. 3 blocks in random order.
Every launch: [launches.jsonl](../benchmarks/session2/exp_100/confirm/launches.jsonl).

| model | requests at once | total tokens/s, 3 launches | mean | each request | reaches 100 |
|---|---|---|---|---|---|
| SmallThinker | 1 | 50.7, 50.7, 50.8 | 50.7 | 52.3 | no |
| SmallThinker | 4 | 96.0, 97.7, 96.5 | 96.8 | 25.5 | no |
| SmallThinker | 8 | 106.1, 111.2, 110.8 | 109.3 | 14.5 | **yes** |
| SmallThinker | 16 | 148.9, 151.4, 152.2 | 150.8 | 10.1 | **yes** |
| LFM2.5-8B-A1B | 16 | 90.9, 91.3, 91.5 | 91.2 | 6.0 | no |

Processor load before a launch was 2 to 26 percent, except one launch at 76 percent (1 request, block 2), which gave the
same value as the other two.

## The probe that led there (MEASURED, one launch each, decides nothing)

`llama-batched-bench`, 64-token prompts, total generation tokens/s. Data: [probe](../benchmarks/session2/exp_100/probe),
[probe2](../benchmarks/session2/exp_100/probe2).

| model, threads | 1 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|
| SmallThinker, 4 | 59.0 | 105.8 | 110.7 | 147.2 | |
| SmallThinker, 8 | 49.5 | 122.0 | 138.4 | 190.5 | 218.9 |
| Qwen3-4B-Instruct, 8 | 12.2 | 47.2 | 52.3 | 85.0 | 94.6 |
| LFM2.5-8B-A1B, 8 | 30.0 | 65.6 | 77.9 | 107.8 | |
| Ling-3.0-tiny, 8 | 28.2 | 61.1 | 68.4 | 85.0 | |

The server gives less than this tool (151 against 190 at 16): it reads real prompts, picks tokens and serves requests,
and answers do not all end together. We did not split the gap into those parts.

## Why one chat does not get there

- This PC reads at most about 41 GB/s from memory (MEASURED, [membw](../results/membw_summary.md)). Our speed model is
  time per token (ms) = megabytes read / 37 + 1.04 (CALCULATED fit).
- 100 tokens/s means 10 ms per token, so about **330 MB or less** read per token.
- SmallThinker reads about 550 MB: experts 255, output head 191, attention 99, rest 6 (MEASURED).
- Even if the output head cost nothing, 359 MB would give about **93 tokens/s** (CALCULATED).
- A dense model would have to be about 330 MB in total, far below the models we would call smart.

## Other routes we looked at

| route | what we know | verdict |
|---|---|---|
| Smaller output head, pruned head | 66 to 76 (MEASURED) | below 100 |
| Fewer experts and a smaller head | up to 86, fails our answer-quality bar (MEASURED) | below 100 and worse |
| N-gram speculation | 2 to 2.5 times on repeated text, 1.15 to 1.5 on edits, nothing on free text (MEASURED) | only for copying work |
| Draft-model speculation | not measured here; a draft must share the vocabulary and be far cheaper than the target, and no such model is on this PC | open |
| Multi-token prediction (Gemma 4) | up to 2.98 times on a 31B dense model on a server CPU, little on an MoE ([CLAIMED](https://github.com/ikawrakow/ik_llama.cpp/pull/1744)); 3 times our Gemma-4-E2B would be about 69 (CALCULATED) | not tested; unlikely to reach 100 |
| Built-in graphics chip (Vulkan) | shares the same memory as the processor | not tested; we do not expect a decode gain |
| A graphics card with faster memory | web figures for this class of model disagree (about 48 to 98 tokens/s on an RTX 3060, CLAIMED) | the likely way, not tested |

## Not tested

Long prompts or long chats with parallel requests, memory use of the server at 8 or 16 requests, grading of the answers
of these runs, other applications open at the same time, power draw, any other PC.
