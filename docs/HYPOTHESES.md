# HYPOTHESES — Crack the CPU

Each hypothesis is testable. **Status** is updated as evidence arrives: `untested` → `testing` → `supported` / `partly supported` / `refuted` / `inconclusive`. The evidence column links what we measured.

Predictions in the sections below the table are expectations written before any measurement, **not measurements**. They are the original text and are kept unchanged, including their technical wording. The table is the current scoreboard (updated 2026-12-06, after Phases 1 to 3).

| ID | Hypothesis | Status | Evidence so far |
|---|---|---|---|
| H1 | Decode is memory-bandwidth bound | **supported** | Memory reads peak at about 41.7 GB/s (Paper 1). The weight steps of SmallThinker run at 36 to 38 GB/s, 86 to 91 percent of that (Paper 3). Whole-model speeds were 59 to 77 percent of the bandwidth ceiling for the dense 4-bit models (Paper 2). |
| H2 | Lower-bit weights raise decode speed about in proportion to bytes saved | **partly supported** | The 2-bit ternary Bonsai models are 1.9 to 2.2 times faster than 4-bit models of the same size class, but their files are 2.3 times smaller, so they get less than the size alone suggests and use only 58 to 61 percent of the memory speed (Paper 2). |
| H3 | The best thread count is below the logical core count | **supported** | Reads peak at 2 to 3 threads (Paper 1); the best decode speed came at 4 to 8 threads, never 16 (Paper 2). |
| H4 | Speculative decoding improves single-stream decode | **testing** | Built into llama.cpp b13024 (many modes). For SmallThinker, neighbouring tokens share 1.4 of 4 experts, so checking 4 tokens reads about 2.7 times the expert bytes of one token, less than independent routing would give (`results/phase3_sparsity_routing.md`). The cost of an N-token check is not timed yet (`benchmarks/phase3/verify_curve.py`). No end-to-end speed result yet. |
| H5 | Custom weight layout or kernels beat stock on Zen 3 | **partly supported** (an attention kernel, not the weight kernels) | The stock weight kernels are already interleaved ("repacked") and run at 86 to 91 percent of the memory speed, so little is left there; we did not try our own. The part that is far from the limit is the attention step at long context. Our new kernel for it passes all correctness tests (`results/phase3_kernel_correctness.md`) and makes SmallThinker 34 percent faster at 2048 tokens and 73 percent faster at 8192 (clear, same program, quiet PC), with no clear change at an empty chat; the gain was 33 to 36 percent at 4, 5 and 6 threads at 2048 tokens (Paper 5). One model, one PC. |
| H6 | KV-cache quantization helps at long context | **refuted for speed** (tested at 2048 tokens) | An 8-bit KV cache gave no speed gain (Paper 4). In b13024 a quantized cache also switches off the fast one-token attention path. |
| H7 | System-level tuning gives a measurable gain | **testing** (no gain found yet; one negative effect found) | No tuning setting has been tested for a gain: the power plan was already Ultimate Performance, and thread pinning, priority and polling are specified but not run (`benchmarks/phase3/spec_knobs.json`). The only effect found is negative: Roblox Studio drawing on the integrated graphics, or a model download running (the machine was 67 percent busy; we did not find which program), cut the measured read speed by 39 to 48 percent (`results/phase3_pc_noise.md`). |
| H8 | A smaller or distilled model meets the quality bar much faster | **inconclusive (small sample, no quality bar defined yet)** | SmallThinker-4B-A0.6B is 5.2 times faster than Qwen3-4B. Its scores on 30-question sets are lower on math (77 vs 93 percent) and similar or higher on code and instruction following (Paper 2). The sets are small, so the intervals overlap and are wide. |

---

## H1 — Decode is memory-bandwidth bound
- **Why it might work / hold:** each generated token streams (nearly) all weights through the cache hierarchy once; arithmetic per byte is low, so DRAM bandwidth, not FLOPs, limits speed.
- **Test:** measure peak memory bandwidth; run decode at several model sizes/quants; compare tokens/sec against `bandwidth ÷ model_bytes`. Also check scaling with thread count (bandwidth-bound workloads saturate early).
- **Supported if:** measured tok/s is within ~70–90% of the bandwidth-derived ceiling and flattens with more threads.
- **Refuted if:** tok/s is far below the ceiling and scales with threads → compute/kernel-bound.
- **Why it matters:** decides whether to spend effort on compression (H2, H6, H8) or on kernels (H5).

## H2 — Lower-bit quantization gives near-proportional decode speedup
- **Why:** fewer bytes per weight → fewer bytes per token (follows from H1).
- **Test:** same model at Q8_0, Q6_K, Q5_K, Q4_K, ~Q3, ~Q2; record tok/s, perplexity, file size.
- **Supported if:** speedup tracks size reduction until dequantization cost dominates.
- **Watch for:** diminishing returns when unpack/dequant is compute-bound on AVX2; accuracy cliffs below ~4 bit.

## H3 — Optimal threads < logical cores
- **Why:** bandwidth saturates before 16 threads; SMT siblings compete for the same caches/ports; extra threads add sync overhead.
- **Test:** sweep threads 1…16 (and physical-core pinning) for decode and prefill separately.
- **Expect:** decode peaks near 4–8 threads; prefill (compute-bound) may prefer more.

## H4 — Speculative decoding improves single-stream decode
- **Why:** verifying k draft tokens in one forward pass reuses a single weight read across k positions, amortizing the bandwidth cost.
- **Test:** pair a small draft model with the target; sweep draft length and acceptance rate; compare end-to-end tok/s with identical outputs (greedy) to confirm correctness.
- **Risk:** on CPU the verify pass is compute-heavier; gain depends on acceptance rate and draft cost. Memory (16 GB) must hold both models.

## H5 — Custom weight layout / kernels beat stock on Zen 3
- **Why:** Zen 3 has AVX2 only; layouts tuned to its 256-bit registers, L1/L2 sizes and prefetchers may reduce cycles/byte.
- **Test:** micro-benchmark a quantized GEMV kernel (stock vs. repacked/blocked) in isolation, then integrate.
- **Supported if:** isolated kernel reaches a higher fraction of memory bandwidth and end-to-end tok/s improves.
- **Cost:** highest implementation effort; do after H1–H3 confirm kernel-bound behaviour.

## H6 — KV-cache quantization helps at long context
- **Why:** at long context the KV cache becomes a large share of per-token bytes read and of RAM use.
- **Test:** context lengths 512 / 2k / 8k with FP16 vs. Q8 vs. Q4 KV; record tok/s, memory, accuracy on a long-context eval.
- **Expect:** negligible at short context, increasing benefit as context grows.

## H7 — System-level tuning yields a measurable gain
- **Why:** power plan, background load, core affinity, memory speed/XMP and large pages affect sustained clocks and bandwidth.
- **Test:** A/B the same benchmark with each knob changed one at a time; report mean ± stdev over ≥5 runs.
- **Note:** the largest single lever is often memory speed/channel configuration — verify first.

## H8 — Smaller/distilled model meets the quality bar faster
- **Why:** bytes per token scales with parameter count; a good small model may beat a heavily quantized large one on speed per unit quality.
- **Test:** define a fixed eval; compare (small model, higher-precision) vs. (large model, low-bit) on quality **and** tok/s.
- **Outcome:** a Pareto frontier of quality vs. speed, recorded in `results/`.

---

## Priority order
1. Environment + bandwidth baseline → **H1**
2. **H3**, **H7** (cheap, no code)
3. **H2**, **H8** (model/quant sweeps)
4. **H4**, **H6**
5. **H5** (only if kernel-bound)

## Template for new hypotheses
```
## Hn — <short claim>
- Why it might work:
- Test:
- Supported if / Refuted if:
- Risks:
- Status:
```
