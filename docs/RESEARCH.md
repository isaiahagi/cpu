# RESEARCH.md — Crack the CPU

**Goal under study:** 40–50+ tok/s single-stream decode from a 2–4 GB local LLM, CPU-only, on a Ryzen 7 5700G with 16 GB DDR4-3200, without a meaningful loss of intelligence.

**Status when written (2026-12-05):** literature and analysis only. Nothing was implemented, and no model was run. The only things measured on this machine were its hardware inventory (§2). Everything else is read from sources or computed from them.

> **Update (2026-12-06).** The text below is the original and has not been edited, so it still says "predicted" where we have since measured. Phases 1 to 3 tested a good part of it: decode is memory-bound (H1, Paper 1 and Paper 3), the best thread count is below the core count (H3, Papers 1 and 2), and a small-active-parameter mixture-of-experts model is by far the fastest we found (Route 1: SmallThinker-4B-A0.6B at about 61 tok/s, Paper 2). Section 3.6's worry about speculation and mixture-of-experts models was partly measured in Phase 3: neighbouring tokens share 1.4 of their 4 experts, so checking several tokens reads fewer new expert bytes than the independent-routing arithmetic below assumes (`results/phase3_sparsity_routing.md`). The scoreboard of which hypotheses held is in [HYPOTHESES.md](HYPOTHESES.md). Speed results are in the [papers](../papers) and `results/`.

**Date:** 2026-12-05.

---

## 0. How to read this document

Evidence tags used throughout:

| Tag | Meaning |
|---|---|
| **[M]** | Measured on the reference machine in this session (hardware inventory only). |
| **[V]** | A research agent opened the source, and a second pass re-opened it and confirmed the numbers. 10 load-bearing claims only (§12). |
| **[R]** | A research agent opened the source and reported the number. Not independently re-checked. |
| **[D]** | Derived: my own arithmetic from the inputs stated next to it. Every assumption is listed. |
| **[J]** | Judgement: my conclusion from the evidence. It can be wrong. |

Rules followed: only pages that were actually opened are cited. When something wasn't found, the text says "not found". Snippet-only search results are not used as evidence. A few sources were internally inconsistent; they are flagged in §12 and excluded or down-weighted.

Many sources are 2026 preprints. Preprints are not peer-reviewed, and several have table-vs-abstract mismatches, which are listed in §12.

---

## 1. Executive summary

1. **The target cannot be reached by running a 2–4 GB dense model one token at a time.** Decode is limited by DRAM bandwidth: tok/s ≈ bandwidth ÷ bytes read per token. At 40–45 GB/s achievable, a 2 GB model tops out near 20–22 tok/s and a 4 GB model near 10–11 tok/s [D]. No source we opened shows a dense 2–4 GB model above its bandwidth/size line on a desktop CPU.
2. **To hit 40–50 tok/s the *average bytes read per generated token* must be about 0.8–1.1 GB** [D]. For a 2–4 GB model that means a 1.8–5× reduction in bytes per token (§3.2). "Model file size" and "bytes read per token" are different quantities, and every viable route below attacks the second one.
3. **There are only four levers**, and they interact:
   - (a) fewer bits per weight (4-bit → ternary);
   - (b) read only some weights (MoE, activation sparsity, a sparse output head);
   - (c) reuse each weight read across several tokens (speculative decoding, parallel decoding);
   - (d) close the gap between achieved and peak bandwidth (kernels, threading).
4. **Two interactions are, as far as we found, unreported.** Both can erase gains:
   - (i) **Levers (b) and (c) are substitutes, not multipliers.** Verifying k draft tokens touches the *union* of the experts or neurons that each token needs. Illustrative arithmetic [D] shows a k=4 verify can cost 2–3× the bytes of a single token on a top-4-of-32 MoE (§3.6).
   - (ii) **Speculative-decoding speedups reported against BF16 baselines shrink or vanish against a 4-bit baseline** at equal bytes (§3.5). The comparison that matters is bytes per token at equal quality.
5. **Best on-paper routes, ranked by our judgement [J]:**
   - **Route 1:** a small-active-parameter MoE or a natively ternary model on a well-tuned AVX2 kernel. This is a model-selection and kernel problem. The best evidence is SmallThinker-4B-A0.6B (108 tok/s on an i9-14900K, Q4_0 [V]) and the BitNet family.
   - **Route 2:** CPU-aware speculation (cheap drafter, adaptive k) on a dense 1.5–3B model, restricted to workloads with high draft acceptance. Gain is 1.5–2.5× at best on code/structured text and about 1× on chat.
   - **Route 3:** actual new research. These are certified-exact sparse output head (§7 H5), CPU activation-sparsity kernels for block-quantized weights (H6), and cost-aware speculation control (H3). Each is individually modest, and the stack is where a breakthrough could come from.
6. **The honest framing of "without sacrificing intelligence" is the hardest part.** Routes 1 and 3 change which model runs. We need a fixed quality yardstick before comparing anything (§8.3). This is an open decision for you (§11).
7. **Most of the training-based ideas need GPU compute you don't have locally** (the reference machine has only an iGPU). §7 separates inference-only experiments from ones that need training.

---

## 2. Reference hardware

### 2.1 Facts from this machine [M]

| Item | Value |
|---|---|
| CPU | AMD Ryzen 7 5700G: 8 cores / 16 threads |
| Cache (as reported by Windows) | L2 4096 KB total (8 × 512 KB); L3 16384 KB |
| RAM | 2 × 8 GB, A-DATA part AX4U320038G16A-BB10, one DIMM on each of channel A and channel B; configured speed 3200 MT/s |
| Visible RAM | 16,124,856 KB (15.38 GiB) |
| Free RAM at check time | 4,473,788 KB (4.27 GiB), with other applications running |
| iGPU | AMD Radeon Graphics, reported adapter RAM 536,870,912 B (512 MB carve-out) |
| Power plan | Ultimate Performance |
| OS | Windows 11 Home |

Practical consequences:
- Dual-channel DDR4-3200 is confirmed, so theoretical peak = 2 × 8 B × 3200 MT/s = **51.2 GB/s** [D].
- **Only 4.27 GiB was free** when checked. A 4 GB model plus KV cache would crowd out the OS, and swapping would destroy any benchmark. Benchmarks need a clean boot state (§8.2).
- Windows Home has no Group Policy editor, which complicates large-page setup (§6.2).

### 2.2 Measured and published facts about the architecture

| Fact | Value | Evidence |
|---|---|---|
| Zen 3 desktop DRAM read bandwidth | "just above 50 GB/s", "just above 88% of theoretical", on a **5950X (chiplet part) with DDR4-3600** | [V] Chips and Cheese |
| Chiplet fabric read limit (32 B/cycle) and half-speed write penalty | Property of Matisse/Vermeer chiplet parts. KitGuru reports the **monolithic** 5700G does not have the write penalty (charts only, no numbers in text). | [R] |
| Zen 2 single-CCX achieved DRAM fraction | ~45 GB/s, 84.4% of DRAM peak at DDR4-3333 | [R] |
| Zen 2 per-core DRAM bandwidth | 24–25 GB/s | [R] |
| Zen 3 caches | 32 KB L1D, 512 KB L2/core, 16 MB L3 on Cezanne; L3 is a victim cache; the core↔L3 path is 32 B/cycle each way | [R] |
| Zen 3 outstanding misses | "up to 64 misses per core and 192 misses to memory" (8-core CCX slide; assumed identical for Cezanne) | [R] |
| AVX2 FMA | VFMADD231PS ymm: 0.5 cycle throughput on 2 ports | [R] uops.info |
| int8 dot-product path | No VNNI on Zen 3. `vpmaddubsw` + `vpmaddwd`, each 0.5-cycle throughput on ports FP0/3, plus `vpaddd` | [R] uops.info |
| Cezanne DRAM measurements | **Not found**: no measured 5700G read/write/copy number, no FCLK, no measured per-core DRAM bandwidth. | gap |
| iGPU effect on CPU bandwidth | Not measured anywhere we found. Only a Renoir forum post saying its iGPU is "hugely bottlenecked by memory bandwidth". | [R], LOW |

### 2.3 Working bandwidth assumption

We assume **40–45 GB/s achievable** (about 78–88% of 51.2 GB/s), with a plausible range of 35–46 GB/s. The upper end rests on a *different* chip's 88% [V]. The lower end allows for Cezanne's unknown fabric behaviour and Windows overhead. **This number is the single most important unknown.** Experiment E0.1 replaces it with a measurement.

### 2.4 The only real 5700G data point

A 2023 GitHub comment reports "11 tokens/sec" on a 5700G with DDR4-3600 overclocked to 4000 MT/s. Model, quant, threads and channel count are not stated, so it is probably 7B-class [V, but weak: LOW]. It indicates the right order of magnitude (about 10 tok/s for ~3.8 GB) and nothing more.

### 2.5 Real llama.cpp numbers on Zen 3 DDR4

We did not find a single trustworthy llama-bench table for a Zen 3 desktop on DDR4-3200. Several "5600G tok/s" pages were AI-generated estimates and were excluded. **Our baseline must be measured (E0.2).**

---

## 3. Mathematical limits

All numbers in this section are [D] unless noted. Assumptions are stated; none are measured yet.

### 3.1 Bandwidth roofline

tok/s_max = BW_eff / B_tok, where B_tok = bytes read per generated token (weights touched + KV cache read + activations, which are tiny).

| Bytes per token | BW = 40 GB/s | BW = 45 GB/s | BW = 51.2 (theoretical) |
|---|---|---|---|
| 0.4 GB | 100 | 112 | 128 |
| 0.5 GB | 80 | 90 | 102 |
| 1 GB | 40 | 45 | 51 |
| 2 GB | 20 | 22.5 | 25.6 |
| 3 GB | 13.3 | 15 | 17.1 |
| 4 GB | 10 | 11.2 | 12.8 |

**Reading:** 40–50 tok/s requires B_tok ≈ 0.8–1.1 GB. This is **not** achievable for any dense model above about 1.1 GB, even with perfect kernels.

### 3.2 Required reduction factor

R = (target tok/s × model bytes) ÷ BW_eff. This is the factor by which the *effective* bytes per generated token must fall.

| Model size | 40 tok/s @45 | 50 tok/s @45 | 40 tok/s @40 | 50 tok/s @40 |
|---|---|---|---|---|
| 2 GB | 1.8× | 2.2× | 2.0× | 2.5× |
| 3 GB | 2.7× | 3.3× | 3.0× | 3.75× |
| 4 GB | 3.6× | 4.4× | 4.0× | 5.0× |

All gains must compose to this factor *including* the efficiency gap between peak and achieved bandwidth.

### 3.3 Compute side: when decode stops being memory-bound

Assumptions: ~4.2 GHz sustained all-core clock (not measured; Windows reports 3801 MHz max in the inventory query, so this is optimistic), AVX2 only.

- fp32 peak: 2 FMA × 8 lanes × 2 flop × 8 cores × 4.2 GHz ≈ **1.1 TFLOP/s**. Machine balance at 45 GB/s ≈ 24 flop/byte.
- With 4-bit weights each token in a batch does 2 flop per weight, or about 4 flop per weight byte. On the fp32 path the crossover is about **6 tokens** per weight pass; on the int8 path (32 MAC/cycle/core) it is about 12 tokens.
- Both numbers **ignore the cost of unpacking nibbles and applying scales**, which is the real unknown on AVX2. The one measured AVX2 batching curve we found (Xeon E5-2683 v4, 70B IQ4_XS, ik_llama.cpp) goes from 1.42 tok/s at batch 1 to 4.89 at batch 8, then flat: about 3.4× [R]. Mainline llama.cpp on the same machine goes 1.39 → 2.56 (1.8×) [R]. These are independent sequences, not draft verification, and a different CPU.

**Implication:** verification of about 4–8 tokens per pass is plausibly near-free *if the kernel amortizes unpacking across the batch*, and not free if it doesn't. This is experiment E1.2.

### 3.4 Little's law and single-core bandwidth

BW_core = outstanding_misses × 64 B ÷ latency. With 64 misses and 71 ns, the upper bound is about 58 GB/s per core, above DDR4-3200 peak [D, from R-reported inputs]. So one Zen 3 core could in principle nearly saturate memory. The practical consequence is that **thread count has diminishing returns**: sources show generation stops scaling around 4 threads on other CPUs [R], and extra threads add synchronization cost (§4.1). Test 3, 4, 6 and 8 threads, with physical cores only.

### 3.5 Speculative decoding model

Standard result (Leviathan et al.) [R]:

- Expected tokens per cycle: **E(α,k) = (1 − α^(k+1)) / (1 − α)**
- Speedup vs plain AR: **S = E / (k·c + v)**, where c = draft cost ÷ target single-token cost and v = verify cost ÷ single-token cost (v ≥ 1; it grows with k when compute-bound).

Illustrative speedups for k = 4, with v = 1 + 0.03·k = 1.12 (an assumption, not a measurement):

| α (per-token acceptance) | c = 0.02 | c = 0.10 | c = 0.25 |
|---|---|---|---|
| 0.7 | 2.3× | 1.8× | 1.3× |
| 0.8 | 2.8× | 2.2× | 1.6× |
| 0.9 | 3.4× | 2.7× | 1.9× |

Break-even draft cost for a **1.5× speedup** at k = 4 with v = 1: c_max ≈ 0.13 (α = 0.6), 0.21 (0.7), 0.31 (0.8), 0.43 (0.9). A 1B draft for a 3B target has c ≈ 0.33 plus overheads, so it only just pays at α ≈ 0.8.

Ceilings: E ≤ 1/(1−α) as k→∞, and S ≤ 1/c.

**Equal-bytes comparison (the one that matters on a bandwidth-bound CPU).** Compare bytes per accepted token against the best plain AR model at equal quality, normalised so a 4-bit model = 1.0:

| Target precision / draft precision | α = 0.8, k = 4 | α = 0.9, k = 4 |
|---|---|---|
| 8-bit target + 2-bit self-draft | 1.19 (worse than plain 4-bit) | 0.98 (break-even) |
| 6-bit target + 2-bit self-draft | 1.04 | 0.85 |
| 4-bit target + 2-bit self-draft | 0.89 | 0.73 |
| 4-bit target + 1.58-bit (ternary) draft | 0.77 | 0.63 |

**Reading:** "self-speculation from lower-precision bits of the same weights" looks great against a BF16 baseline (ML-SpecQD: 1.86–2.03× vs BF16 [V]) but at equal bytes it is roughly break-even against plain 4-bit AR unless α ≥ 0.9 [D]. A ternary draft for a 4-bit target looks better on paper, but needs a trained draft whose α against that target has not been measured (the one CPU paper using a ternary draft is unreliable, §12).

### 3.6 Speculation × MoE / sparsity: the union problem

A k-token verify pass touches the union of the weights each token needs.

**MoE (illustrative; assumes 30% of single-token bytes are non-expert, uniform independent routing, which overstates the union because real routing is correlated):**

| Routing | B(k)/B(1) at k = 1, 2, 3, 4, 6, 8 |
|---|---|
| top-4 of 32 experts | 1.0, 1.6, 2.2, 2.6, 3.4, 4.0 |
| top-6 of 64 | 1.0, 1.6, 2.2, 2.7, 3.6, 4.4 |

With partial correlation (a fraction ρ of a token's experts shared with the previous token), B(4)/B(1) is 3.1 (ρ = 0), 2.5 (0.3), 2.0 (0.5), 1.6 (0.7). Speculation only pays on MoE if E(α,k) exceeds B(k)/B(1) plus draft cost. At k = 4, E must exceed roughly 1.6–3.1 (depending on ρ) just to break even, before paying for the draft [D]. Real expert-sharing across adjacent tokens (ρ) is **unmeasured** in the sources we reviewed. The MoE-speculation literature was not surveyed here, so published work may already quantify this (a gap in our review).

**Activation sparsity:** union density of k independent masks = 1 − (1 − p)^k. At p = 0.5 the union at k = 4 is 94% dense, so the sparsity saving is gone. At p = 0.15 it is 48%. Correlated masks do better. Again, unmeasured.

**Consequence [J]:** the stack "MoE × speculation × sparsity" is **not** multiplicative. Experiment E1.5 measures real union densities.

### 3.7 How much does activation sparsity save?

For a gated MLP with d_ff = 3d (attention 4d², MLP 9d² per layer), byte-fractions read:

| Sparsity s | FFN-only | All matrices |
|---|---|---|
| 40% | 0.72 (1.4×) | 0.60 (1.7×) |
| 50% | 0.65 (1.5×) | 0.50 (2.0×) |
| 70% | 0.52 (1.9×) | 0.30 (3.3×) |
| 75% | 0.48 (2.1×) | 0.25 (4.0×) |
| 85% | 0.41 (2.4×) | 0.15 (6.7×) |

These are byte upper bounds. They ignore cache-line and prefetcher effects (§4.4), which can erase them.

### 3.8 Output head (lm_head) share of bytes

The head matvec reads the whole vocab × hidden matrix **every token**, even when tied to the input embedding (the input lookup reads one row). Shares from model configs [R, config files opened by the agent; percentages are [D]]:

| Model | Head params | Share of model |
|---|---|---|
| Llama-3.2-1B | 263M | ~21% |
| Llama-3.2-3B | 394M | ~12% |
| Qwen3-1.7B | 311M | ~18% |
| Qwen3-4B | 389M | ~10% |
| SmolLM3-3B | 263M | ~9% |
| Gemma-3-1B | 302M | ~30% |
| Qwen3.5-2B (vocab 248,320) | ~509M | ~25% |
| Qwen3.5-4B | ~636M | ~16% |

At 4.5 bits per weight, Qwen3.5-2B's head alone costs about 0.29 GB per token, which is **about a quarter to a third of the entire 0.8–1.1 GB per-token budget** [D]. In the 1–2B class the head is not a rounding error.

### 3.9 KV cache at longer context

KV bytes per token = layers × 2 × kv_heads × head_dim × bytes. For Qwen3-1.7B (28 layers, 8 KV heads reported by the agent; head_dim = 128 assumed) in fp16 that is about 115 KB/token, so 0.47 GB at 4k context and 0.94 GB at 8k [D]. **At 8k context the KV read is as large as the 4-bit weights.** All "40–50 tok/s" claims therefore need a stated context length. We define the target at short context first (§8.1), then report a context sweep.

### 3.10 Per-token overhead budget

At 45 tok/s a token has 22.2 ms. llama.cpp issues a barrier after every graph node [R]. If a 28-layer model has about 400 nodes and a barrier costs 1–5 µs, barriers consume 0.4–2.0 ms (2–9% of the budget) [D, barrier cost assumed]. This is not measured on a desktop single-socket CPU anywhere we found. On server NUMA machines, one study reports threads "spend 20–48% of each token waiting at synchronization points" [R, abstract only, ternary models]. That is an upper-bound warning, not a Zen 3 measurement.

### 3.11 Lossless entropy coding of weights

To help, decoding must run faster than DRAM delivers the *compressed* stream. Reported figures: ZipNN single-thread decompress 1.65 GB/s (M1 Max), about 80 GB/s on a 16-worker Xeon 8480+ [R]. At 1.65 GB/s/core × 8 cores = 13 GB/s [D], far below the 40–45 GB/s of DRAM. And ZipNN reports that GGUF-quantized models "do not compress at all" [V, wording: "we found that other quantized models using GGUF do not compress at all"]. **Dead end for standard 4-bit blocks.**

---

## 4. State of the art

### 4.1 Inference engines and kernels

| Engine / finding | Evidence | Limit for us |
|---|---|---|
| llama.cpp online repack (interleaved Q4_0 layouts) | On Graviton3: 39.42 vs 16.95 tok/s [R]. **On an i9-13900K, 7B Q4_0, 16 threads: 15.80 with repack vs 20.79 without (a loss)**; i5-13600K Q4_0_8_8 −31% [R] | Repack is not a uniform win on x86, and nobody explains why or tests Zen 3. |
| llama.cpp threading | One `ggml_barrier` after every node; OpenMP or atomic spin [R] | Barrier cost per token for 2–4 GB models on desktops: not found. |
| llama.cpp CPU fusion | Only RMS_NORM+MUL fused; 1.00–1.07× end-to-end on EPYC 7742 [R] | Other elementwise ops (rope, SiLU×mul, residual) unfused. Small but unmeasured on Zen 3. |
| llamafile tinyBLAS | Prompt-only gains; "Generation unchanged (4 vs 4 tok/s)" [R] | Irrelevant to decode. |
| ik_llama.cpp | Ryzen 7950X, LLaMA-3.1-8B, tg128 at 2 threads: Q4_0 11.23→12.92, Q2_K_S 11.33→17.10, IQ4_XS 8.15→13.58 tok/s [R, author's benchmark] | Different CPU (Zen 4) and RAM; shows the kernel gap is real. |
| ik_llama.cpp BitNet-3B | AVX2: IQ2_BN (873.65 MiB) 38.34 / 56.29 / 53.44 / 53.46 tok/s at 2/4/8/16 threads; IQ1_BN (729.64 MiB) 22.13 / 40.14 / 61.79 / 60.79 [V]. The table doesn't name the CPU; the commentary implies a Ryzen 7950X, and says "we become memory bound" | Saturates at 4–8 threads. This is a weak 100B-token ternary model (§4.2). DDR config not stated. |
| bitnet.cpp | x86 2.37–6.17× over llama.cpp (Intel only); i7-13700H: 2.5B 46.33 tok/s vs 11.07 [R] | Intel hardware; Zen 3 not reported. |
| T-MAC (LUT kernels) | M2-Ultra BitNet-3B 71 tok/s on 8 cores; uses `_mm256_shuffle_epi8`; the authors say they cannot "guarantee significant speedup (especially for 4-bit token generation) on all x86 platforms" [R] | No AVX2 desktop numbers in text. |
| AI-PC AVX2 kernels | Core Ultra 9 285K (DDR5-7200, 98 GB/s): 2B model at 110 tok/s; GEMV within 10–20% of the int8 roofline [R] | Requires AVX-VNNI (`vpdpbssd`), **not on Zen 3**. |
| Arm roofline study | Pi 5: decode reached 84–86% of measured read ceiling [R] | Shows ≥85% is achievable on a simple CPU; x86 numbers not published. |
| llama.cpp dual-EPYC analysis | 18.3% of graph time outside mul_mat, 9.1% waiting at barriers for a small matrix [R] | Server NUMA. |
| vLLM CPU, xFasterTransformer, IPEX-LLM, ZenDNN llama.cpp backend | AVX-512/AMX or Zen 4+ only, or archived [R] | **Dead ends for Zen 3.** |

**What no source we opened addresses [R]:** (1) per-token barrier cost on a single-socket desktop; (2) a persistent-thread or barrier-free decode loop; (3) CPU lm_head optimization; (4) CPU sampling cost; (5) fusion of norm + rope + KV write; (6) why repack hurts on some x86 chips; (7) cache-resident sub-models; (8) any measured CPU speculative-decoding throughput in the llama.cpp docs.

### 4.2 Quantization

**Post-training quantization of small models.** The only published KL-divergence table for the full llama.cpp quant family is for Mistral-7B (2024) [R]:

| Quant | bits/weight | KLD (median) |
|---|---|---|
| IQ2_XS | 2.43 | 0.1146 |
| IQ2_M | 2.76 | 0.0702 |
| Q2_K | 3.00 | 0.0588 |
| IQ3_XXS | 3.21 | 0.0330 |
| IQ3_S | 3.52 | 0.0205 |
| Q3_K_M | 3.89 | 0.0171 |
| IQ4_XS | 4.32 | 0.0088 |
| Q4_K_M | 4.83 | 0.0075 |
| Q5_K_M | 5.67 | 0.0043 |

Going from 4.3 to 3.2 bits/weight roughly quadruples KLD; below ~3 bits it rises steeply. **KLD or perplexity tables for 1–4B models were not found**, and "modern, heavily trained small models are the hard case for PTQ" [R: Scaling Laws for Precision; Low-bit favors undertrained LLMs]. Treat IQ4_XS and Q3_K_M/IQ3_S as the practical floor for PTQ [J].

**Natively trained low-bit models.**

| Model | Result | Caveat |
|---|---|---|
| BitNet b1.58 2B4T | Average 54.19 vs Qwen2.5-1.5B 55.23 and Llama-3.2-1B 44.90; **0.4 GB non-embedding memory** vs 2.6 GB for Qwen2.5-1.5B; 29 ms/token CPU decode (hardware not named) [R] | **Embedding and head are not ternary and their bytes are not stated**, so total bytes per token exceeds 0.4 GB. Needs the dedicated runtime. |
| TriLM / Spectra | 3.9B TriLM "matches" 3.9B FloatLM and beats post-training quantized models at equal bit size above 1B [R] | 300B tokens; embeddings and head stay in half precision. |
| Tequila (ICLR 2026) | 1B 0.519 vs 0.558 BF16; 3B 0.576 vs 0.636 [R] | Ternary gap of 4–6 points remains at 10B QAT tokens. |
| ParetoQ | LLaMA-3B 8-task avg: FP16 65.2 / 1.58-bit 61.9 / 2-bit 63.2 / 3-bit 64.5 / 4-bit 65.4 [R] | No CPU numbers. |
| Gemma 3 QAT | 4B int4 = 2.6 GB (bf16 8 GB); "reduce the perplexity drop by 54%" at Q4_0 [R] | Weights only; no absolute PPL. |

**Codebook / trellis (AQLM, QuIP#, QTIP, VPTQ)** win on 2-bit quality (e.g. AQLM Llama-2-7B Wiki2 5.12 FP16 vs 6.59 at 2.02 bits, 6.14 fine-tuned [R]), but **all speed numbers are GPU or vs fp32**; no AVX2 evidence that codebook decode beats k-quant dequant at equal bandwidth [R]. `vpshufb` can do 16-entry lookups; 256-entry codebooks are gather-bound.

**Elastic/bit-plane formats** (Any-Precision LLM, MatQuant, PMPD, DP-LLM) exist but are demonstrated on GPUs and NPUs; none on CPU, and no cheap per-token "easy token" detector was found [R].

**KV-cache quantization:** KIVI 2-bit gives 2.6× less peak memory [R]; relevant only at longer contexts (§3.9).

### 4.3 Speculative and parallel decoding

| Method | Reported | Setup | Lossless |
|---|---|---|---|
| EAGLE-3 | τ ≈ 4.9–6.6; 3.4–5.5× | GPU, 8–70B | yes |
| EAGLE-2 | τ 4.5–4.65; 3.4–4.1× | GPU | yes |
| Medusa / Hydra++ | 2.2–3.6× / 2.5–2.7× | GPU, batch 1 | yes |
| PLD / prompt lookup | 2.4× on summarization (A100) but 1.11× on translation | GPU | yes |
| SuffixDecoding | up to 5.3× on agentic tasks | 8×H100 | yes |
| Lookahead | 1.5–2.3× (A100); ~1.1× on RTX 3090 Spec-Bench | GPU | yes |
| LayerSkip / SWIFT / Draft&Verify / Kangaroo | 1.3–2.2× | GPU | yes |
| DFlash (diffusion drafter) | τ 6.5 avg; ~5× | H200/B200, Qwen3-8B | yes |
| DeepSeek-V3 MTP | 85–90% second-token acceptance; 1.8× TPS | no hardware stated | yes |
| Gemma-4-E4B MTP (independent) | mean acceptance length 2.37–2.60; 1.9–2.2× | A10G, vLLM | yes |

All entries [R]. Acceptance depends strongly on task: chat and prose are lowest, code/math/structured text highest.

**On CPUs, what exists is thin and mostly modest:**
- **ML-SpecQD** [V]: Core Ultra 9 285K (DDR5-7200, measured 104 GB/s). A BF16 target with an MXFP4 draft cast from its own weights gets 1.86× (QA) and 2.03× (code) geomean, acceptance 71.2% / ~91%, 8 draft tokens, greedy. **Baseline is BF16, which is why bandwidth-bound speedups are large (see §3.5).**
- **CPU Xeon draft-model study (2610.28671):** reported 2.95× for llama.cpp speculative over autoregressive. Its AR baseline for a 3B model is 2.19 tok/s, and the paper is internally inconsistent (35 ms/token ≈ 28 tok/s elsewhere in the same paper). **We exclude it from evidence** (§12).
- **Other CPU/edge reports are LOW confidence** [R]: a blog gives 12.9→22.1 tok/s (1.72×) for a 3B Qwen2.5-Coder on an unnamed CPU (math 2.03×, code 1.96×, chat 1.01×); an MTP/n-gram study on a Strix Halo mini PC (Vulkan, not CPU) shows 1.1–2.3× depending on drafter.
- **Cases where speculation was slower than plain decoding** are documented on Apple silicon (3 of 5 configurations at 0.33–0.52×) and in llama.cpp on a throttled CPU and at long context [R]. KV rollback in llama.cpp cost 12–25 ms per cycle in one study.
- **llama.cpp supports** draft-model, EAGLE-3, DFlash, MTP, and several n-gram modes, with default draft max of 3, but its docs give no throughput numbers [R].
- **Verification cost curve on Zen 3 or any desktop AVX2 CPU with quantized weights: not found.** This is the single most useful missing measurement for the whole speculation line (§3.3).

**Diffusion LMs** convert memory-bound into compute-bound by design, but: on GPUs they are fast (Fast-dLLM 3.7–8.1×) and quality lags autoregressive models on code (LLaDA-8B-Instruct HumanEval 49.4 vs 59.8, MBPP 41.0 vs 57.6) [R]. The only CPU numbers are self-reported on a README: EPYC 4465P, LLaDA-8B Q4_K_M, 24–28 tok/s on short prompts but 0.6× llama.cpp on code and poems [R, LOW]. Nothing reaches 40 tok/s sustained at 2–4 GB.

### 4.4 Sparsity, MoE, lookup parameters

**Activation sparsity.**

| Method | Result | CPU evidence |
|---|---|---|
| TEAL (training-free) | Llama-3-8B avg 68.07 → 66.21 (40%) → 63.42 (50%); tested from 7B up [R] | None. GPU up to 1.8×. |
| LaRoSA | Llama-3-8B 70.05 → 67.19 at 50% [R] | None. A100 1.30× at 50%. |
| Prox (Jul 2026, training-free) | **Qwen3-1.7B** dense 61.4: at 50% TEAL 58.3, Prox 59.5; at **70% TEAL 41.8, Prox 56.5** [R] | None. A6000 1.51–1.99×. |
| SGA-Sparse (Nov 2026, **trained** gates, ~30B tokens) | Llama-3.2-1B: dense 54.9 → 54.7 at 75%, 54.1 at 85%; 3B: 62.6 → 61.5 / 61.2 [R] | None. Only an A100 FFN GEMV speedup. |
| ProSparse / TurboSparse | 87–90% FFN sparsity after ReLU-fication / dReLU with continued pretraining [R] | PowerInfer numbers are hybrid GPU+CPU. |

Training-free sparsity on 1–4B models loses about 2–3 points at 50% and collapses at 70–75% (TEAL on Qwen3-1.7B at 70% is 41.8 vs 61.4 dense). Trained sparsity can reach 75–85% but needs large training budgets.

**Sparsity vs block quantization (SpQt, arXiv 2511.04477) [V]:** at 50% activation sparsity, the share of a layer's weight bytes that can actually be skipped depends on quantization block width (Llama-2-7B / Llama-3-8B / Mistral-7B):

| Block width | Skippable weight bytes |
|---|---|
| 256 (K-quants) | 0.28 / 0.18 / 0.20% |
| 128 (GPTQ, AWQ) | 0.97 / 0.32 / 0.36% |
| 32 (Q8_0) | 1.95 / 1.40 / 1.13% |
| 4 | 9.8 / 8.7 / 8.8% |
| Zigzag layout | 49.1 / 48.8 / 48.8% |

With a re-laid-out format they report 1.45–2.15× over llama.cpp on **Apple and NVIDIA GPUs**, 7B–70B only, with +5.1% to +13.9% perplexity and Llama-3-8B GSM8K 42.3 → 35.0 in Q4_K at 50% sparsity. **No CPU kernel was evaluated.**

**Small MoE models** (total size fits 2–6 GB at 4-bit, small active parameters):

| Model | Total / active | Quality (official cards) | CPU speed (hardware as stated) |
|---|---|---|---|
| SmallThinker-4B-A0.6B | 4B / 0.6B (32 experts, top-4), ReGLU sparsity + sparse lm_head | MMLU 66.1, GSM8K 80.02, HumanEval 82.32 [V for MMLU]; Qwen3-1.7B MMLU 64.19 | **108.17 tok/s Q4_0 on i9-14900K** vs Qwen3-1.7B 62.24 [V]. Thread count, RAM and context not stated. **29.99 tok/s under a 1 GiB memory cap** [V]. Uses PowerInfer framework. |
| LFM2-8B-A1B | 8.3B / 1.5B | MMLU 64.84, GSM8K 84.38, IFEval 77.58 | **74.9 tok/s llama.cpp Q4_0 on a Ryzen AI 9 HX 370 laptop** (1K ctx; 69.1 at 4K) [V]. LFM2-2.6B dense 50.3. Laptop memory not stated. |
| MobileMoE-S/M/L (Meta) | 1.3B/0.27B, 2.8B/0.53B, 5.3B/0.92B | 14-benchmark base avg 46.5 / 55.4 / 59.8 vs OLMoE-1B-7B 52.4 | S: 130 / 112 / 61.7 tok/s at 512 / 1k / 2k ctx on a Galaxy S25 CPU (XNNPACK) [V]. Weights released; **license not stated on paper or collection page** [V]. |
| Granite-4.0-H-Tiny | 7B / 1B | MMLU 68.65, GSM8K 84.69 [R] | not found |

Caveats: the benchmark/vendor comparisons are not iso-quality. The CPU numbers are on faster-memory machines (DDR5 or LPDDR5X, mostly), so they do not transfer to a 45 GB/s DDR4 system without the byte-count arithmetic of §3 [J].

**Lookup-style parameters** (read as table rows rather than via matmuls):

| Method | Result | Memory-access cost |
|---|---|---|
| Gemma 3n / Gemma 4 PLE | E2B: 2.3B effective, 5.1B total; E4B: 4.5B effective, 8B total [R] | Only about 2B / 4B "core" weights need fast memory; embedding rows are read per token |
| DeepSeek Engram (Jan 2026) | At equal total params and FLOPs (26.7B total, 3.8B active): MMLU 57.4 → 60.4, BBH 50.9 → 55.9, HumanEval 37.8 → 40.8; optimal 20–25% of sparse budget to Engram [V] | A 100B-parameter host-memory table costs 1.9% (4B-dense) to 2.8% (8B-dense) throughput on an H800, all lookups over PCIe [V] |
| SCONE | OLMo-1B with 1B f-grams matches the 1.9B baseline (57.0 vs 56.8) [R] | Lookup 1.1–2.3 ms at batch 1 from NVMe; table can be 41 GB per 10M f-grams at dim 2048 |
| Memory layers (Meta) | 1.3B base NQ 7.76 → 20.78 (64M values) [R] | "almost entirely memory-bandwidth bound"; no inference-cost numbers |

All published evidence is GPU-hosted and at multi-billion-active scale. **Nothing at 1–2B active parameters with a DRAM table on CPU was found.**

**Alternative sequence architectures (Mamba/RWKV/delta-rule/conv hybrids):** sources tie their savings to KV and attention cost, not to weight bytes; every token still reads all layer weights [R, derived reading]. No evidence they help with bytes per token at short context. Their value is a different parameter mix (e.g. LFM2's speed advantage over Qwen3 at similar size, whose cause is not isolated) [R].

**Depth adaptivity** (LayerSkip, Mixture-of-Depths, router-based skipping): speed results are GPU or self-speculative; no CPU decode measurements; tolerance for 24–36-layer small models is not established [R].

### 4.5 Small-model frontier (base-model selection)

Model cards opened by the research agents [R] list the following late-2026 candidates. Benchmarks are self-reported and not comparable across cards.

| Model | Structure | Notes |
|---|---|---|
| Qwen3.5-2B / 4B | 24/32 layers, vocab 248,320, Gated DeltaNet hybrid | Head share 25% / 16% (§3.8) |
| MiniCPM5-2B | 2.52B total, 1.98B non-embedding, dense | Head ~21% |
| LFM3-1.7B (Oct 2026) | conv + sliding-window + global attention hybrid | |
| Gemma 4 E2B / E4B | PLE lookup parameters; vocab 262K | Large head matvec still full cost |
| SmolLM3-3B, Llama-3.2-1B/3B, Phi-4-mini | dense | |
| BitNet b1.58 2B4T | ternary | §4.2 |

An independent index reports Qwen3.5 small models at 9 / 16 / 27 (0.8B / 2B / 4B) and a high output-token usage for the 2B; reasoning-style models trade tokens for score, so **tok/s is not comparable to "time to a correct answer"** [R]. Third-party lists of other 2026 models were not verifiable and are omitted.

---

## 5. Assumptions we should challenge

| Assumption | Verdict |
|---|---|
| "A 2–4 GB model can run at 40–50 tok/s on this CPU." | **False for plain dense decode** [D]. Possible only if bytes read per token fall to about 1 GB (§3). |
| "Model size = bandwidth cost." | **False.** MoE, sparsity, lookup parameters and sparse heads all make file size ≫ bytes per token. Gemma 3n PLE rows and Engram-style tables are explicitly lookup-only. |
| "Cache tricks will help." | **Mostly false for batch-1 decode.** 16 MB of L3 is 0.4–0.8% of a 2–4 GB model, and every weight is reused at a distance of the whole model. Caches help only for KV/activations and for cross-token reuse (speculation). A possible exception is hot lm_head rows or hot experts (§7 H5). |
| "Speculative decoding gives 2–5× on CPUs." | **Unsupported.** GPU numbers don't transfer: verification is compute-bound at small k on AVX2 and drafts aren't free. Best CPU evidence we could trust is 1.86–2.03× vs a **BF16** baseline [V]. Against a 4-bit baseline the same trick is about break-even (§3.5). |
| "A bigger k or a bigger tree is better." | **Probably false on CPU.** Measured AVX2 batching saturates at batch 4–8 even with a good kernel [R, Xeon], and Sequoia chose trees of 64–128 on an A100 and 768 only for offloading [R]. |
| "MoE and speculation compound." | **Probably false** — union of experts (§3.6). To be measured. |
| "Sparsity and quantization compose." | **Only with a re-laid-out format.** With standard block quants, a 50%-sparse activation skips <2% of bytes [V]. |
| "Lossless weight compression reduces traffic." | **False for 4-bit blocks on this CPU** (§3.11). |
| "Huge pages will help on Windows." | **Probably ≤2%** (y-cruncher: "negligible to 2% at most") and awkward on Windows Home [R]. Low priority. |
| "The iGPU can help." | Out of scope (CPU-only), and it shares the same DRAM bus; no free bandwidth [D]. |
| "SSM/RWKV/hybrid architectures reduce weight reads." | **Not supported.** They mostly reduce KV cost [R]. |
| "More threads is faster." | **Not necessarily.** Several sources show decode flat or worse above 4–8 threads [R]; test physical cores. |
| "Intelligence is preserved if perplexity is." | Perplexity is a weak proxy. Several sources show task accuracy (GSM8K, IFEval, code) can fall while perplexity barely moves [R: SpQt, Unsloth note "perplexity is incorrect" as a metric]. Use KLD plus task suites (§8.3). |
| "The reference 5700G delivers ~50 GB/s." | **Unverified** (§2.3). The 88% figure is from a different chip. |

---

## 6. Opportunity map

Ranked by a rough product of (expected byte reduction) × (novelty) × (feasibility without GPU training). These are our judgements [J].

| # | Opportunity | Byte lever | Why open | Needs training? |
|---|---|---|---|---|
| A | Honest ceiling and kernel gap on Zen 3 (efficiency vs 45 GB/s) | (d) | No Zen 3 / 5700G llama-bench + counters data exists | No |
| B | Verification cost curve & unpack amortization on AVX2 | (c) | Not published for desktop AVX2 | No |
| C | Cost-aware speculation controller with a worst-case floor | (c) | Sources show slowdowns; controller literature on CPUs not found | No |
| D | Certified-exact (or bounded-error) sparse output head | (b) | Not found in any source; head is 10–30% of bytes | No (greedy); small calibration for sampling |
| E | CPU activation-sparsity kernel for block-quantized weights | (b) | SpQt shows the problem and a GPU fix; **no CPU kernel exists** | No for training-free; yes for ≥70% |
| F | Measuring expert/neuron union under k-token verification | (b)×(c) | Not found | No |
| G | Iso-byte model bake-off on this hardware (MoE, ternary, dense Q4) | (a)(b) | Existing numbers are on other machines with faster RAM | No |
| H | CPU-sized drafter with truncated vocabulary (FR-Spec-style head) | (c) | No CPU evidence for EAGLE/MTP-style heads on 2–4 GB models | Yes (small) |
| I | Lookup-parameter model at 1–2B active with a DRAM table | (b) | Engram/PLE evidence only at larger scale/GPU | Yes (large) |
| J | Precision-asymmetric self-speculation with ≥6-bit target and ≤2-bit draft | (a)(c) | Only breaks even in §3.5 unless α ≥ 0.9 | Possibly |

---

## 7. Hypotheses and experiments

Each hypothesis has a prediction, a falsification criterion, and an experiment. Numbers in "Prediction" are [J] derived from the arithmetic above and **will be wrong in places**; that is what the experiments are for.

### Tier 0 — measure before believing anything

**E0.1 — Achievable bandwidth.** Multi-threaded sequential-read microbenchmark over a ≥1 GB buffer (also copy), thread sweep 1…16, with the iGPU idle, a clean boot, and no other large processes. Also record read bandwidth with 2 / 4 / 6 / 8 threads and with SMT on/off.
*Prediction:* 38–46 GB/s peak with ≥4 threads. *Falsified if:* peak <35 GB/s (then every target in §3 gets harder) or >48 GB/s (the arithmetic is conservative).

**E0.2 — Baseline decode efficiency.** llama-bench (or equivalent) `tg` on 1B, 3B and 7B Q4_K_M / Q4_0 / IQ4_XS, thread sweep 3/4/6/8, mmap vs no-mmap, prompt and context sizes of 128 / 2048 / 8192. Report tok/s, the implied GB/s (file bytes × tok/s), and the fraction of E0.1.
*Prediction:* 60–85% of E0.1. *Why it matters:* defines the headroom available to pure kernel work (H1).

**E0.3 — Per-token latency distribution.** p50/p95/p99 of per-token decode time. Averages hide stalls from page faults, thermal throttling, and barrier jitter.

### Tier 1 — inference-only experiments on existing weights

**H1 (enabler, not a breakthrough). The gap between stock and roofline is recoverable.**
*Hypothesis:* a decode loop with persistent pinned threads, one barrier per layer or fewer (instead of per node), and fused elementwise ops reaches ≥90% of E0.1 bandwidth where stock llama.cpp reaches ≤75%.
*Prediction:* gain bounded to 1.1–1.3×. *Falsified if:* a stripped microbenchmark of the same matvec shapes already reaches ≥90% in stock llama.cpp (the gap is then elsewhere). *Experiment:* run stock engine vs a per-op microbenchmark of the same shapes (no engine) to attribute the loss to barriers, dequant compute, or memory access pattern.

**H2 — Verification amortizes unpack work on AVX2.**
*Hypothesis:* if a kernel unpacks each weight block once and applies it to k activation vectors, the time of a k-token verify on a 4-bit model stays within 1.3× of a single-token step up to k ≈ 6–8 on Zen 3; stock llama.cpp kernels reach this crossover earlier.
*Experiment (E1.2):* `batched-bench`-style sweep k = 1…16 for Q4_K, IQ4_XS, Q4_0, and a ternary format; record t(k)/t(1).
*Falsified if:* t(4)/t(1) > 1.6 for the best available kernel — then drafts of 4 are not worth it and k=2–3 is the practical limit.
*Why:* this single curve determines the achievable ceiling of every speculation idea (§3.5).

**H3 — A cost-aware speculation controller can guarantee a floor and capture most of the gain.**
*Hypothesis:* choosing among {no draft, n-gram/suffix lookup, small draft model, MTP/EAGLE if available} and setting k online from (a) the measured t(k) curve from H2 and (b) a rolling estimate of acceptance α, yields ≥0.97× plain-AR throughput worst case and ≥90% of the best fixed configuration per task.
*Prediction:* 1.0–1.2× on chat, 1.5–2.5× on code/structured output (with lookup drafters at c≈0.02) [J based on §4.3 sources].
*Falsified if:* the worst-case task falls below 0.9× AR, or if no adaptive policy beats the best fixed k by ≥5% on a mixed workload.
*Novelty:* cost-aware control on CPU with a hard floor was not found in the sources we reviewed; llama.cpp ships many drafters but, per its docs, no throughput evidence.

**H5 — Certified-exact sparse lm_head.**
*Hypothesis:* for greedy decoding, the output head can be evaluated exactly while reading only 5–25% of its rows on most tokens by clustering vocabulary rows and using a bound max_i w_i·h ≤ c·h + r‖h‖ (centroid c, radius r) to discard clusters, then computing exact logits for surviving clusters. This saves 8–25% of bytes per token in the 1–2B class (§3.8). It also concentrates reads on frequent-token clusters, which may stay in L3.
*Falsified if:* the bound is too loose in d = 2048–2560, i.e. >60% of rows survive on average, as can happen when logits are not sharply peaked. *Fallback:* a learned predictor head with a measured top-1/top-k miss rate (SmallThinker ships one; reported evidence is limited to its own model).
*Caveat:* certified exactness covers argmax. Sampling at temperature needs the softmax normalizer; a tail bound gives a bounded total-variation error, which is **not lossless**. Rejection sampling in speculation needs full probabilities, so H5 composes cleanly only with greedy verification.
*Novelty:* the research agent found no paper on exact top-k head pruning with a certified bound for LLM decoding, and no work on quantizing the head to 2–3 bits [R, "not found"].

**H6 — CPU activation sparsity with a cache-line-aware layout.**
*Hypothesis:* a column-unit layout (each unit = the quantized weights for one input channel across a row-band of ≥128 B, i.e. ≥2 cache lines) lets a Q4 GEMV skip zeroed input channels at near-linear byte savings on Zen 3, as SpQt's zigzag layout does in bytes (48.8–49.1% at 50% sparsity [V]).
*Prediction:* effective bandwidth falls from ~85% to ~60–75% of peak because skipping breaks sequential prefetch streams, so net speedup at 50% input sparsity is ~1.3–1.6× rather than 2×, and ≥1.5× at 70%.
*Falsified if:* speedup at 50% sparsity <1.2× on the matvec microbenchmark. This test needs **no model**: random masks at controlled density suffice, then real masks from a 1–2B model's activations.
*Quality side:* training-free sparsity on 1.7B models costs about 2–3 points at 50% [R], so the sparsity levels this can reach without training are limited to 40–50% [J].

**H7 — Speculation and sparsity/MoE are substitutes: measure the union.**
*Hypothesis:* on a real small MoE (e.g. SmallThinker-4B-A0.6B or LFM2-8B-A1B) and on a sparsified dense model, the number of distinct experts or neurons touched by a k=4 verify exceeds 2× the single-token count, so speculation yields ≤1.2× on MoE unless acceptance is very high.
*Experiment (E1.5):* log routing/activation masks over 1,000 generation steps; compute distinct-count vs k, per task type.
*Falsified if:* routing overlap between adjacent tokens (ρ) is ≥0.7, in which case B(4)/B(1) ≈ 1.6 and speculation on MoE still pays. *Why it matters:* determines whether the target is reachable by MoE *or* speculation, or by neither alone.

**H8 — Iso-byte bake-off on this hardware.**
*Hypothesis:* at least one existing small-active model already reaches 40+ tok/s on this machine at quality ≥ the chosen reference. Candidates: SmallThinker-4B-A0.6B (~0.34 GB active at 4.5 bits [D]), LFM2-8B-A1B (~0.84 GB active at 4.5 bits [D]; both figures exclude the output head unless it is sparse, and exclude KV), a BitNet-class ternary model on an AVX2 ternary kernel, and 1–2B dense Q4/Q3 models.
*Prediction:* SmallThinker-class MoE and ternary models reach 40+ tok/s at short context; LFM2-8B-A1B lands around 35–45; 3–4B dense stays ≤15.
*Falsified if:* the best candidate stays below 30 tok/s at short context, which would mean our bandwidth model is too optimistic.
*Why it matters:* if H8 succeeds, "40–50 tok/s" is a model-selection result, and the research budget should move to quality and to pushing past 50. It is the cheapest experiment with the highest chance of changing the plan.

**H4/J — Precision-asymmetric self-speculation** (target ≥6-bit, draft ≤2-bit from the same bit-planes).
*Hypothesis:* because the draft reads a subset of the target's bits, the draft needs no separate model, and the verify pass reads only the *remaining* bit-planes (the already-read bits are reused).
*Prediction from §3.5:* break-even vs plain 4-bit AR at α≈0.9, so it only wins if the 2-bit draft of a high-precision target achieves α ≥ 0.9 and the verify can skip re-reading draft bits. *Falsified if:* measured α < 0.85 at k=4. *Risk:* the data layout is a custom format, which complicates kernels (H1/H2).

### Tier 2 — small training (single rented GPU, hours-to-days; cost not established by our sources)

**H9 — CPU-sized drafter with a truncated vocabulary.** A one-layer feature-conditioned drafter (EAGLE/MTP style) for a 2–4B target, with a frequency-ranked draft vocabulary (FR-Spec: draft head compute −75%, distribution preserved [R]). Prediction: c ≈ 0.05–0.10 and α ≈ 0.75–0.85 on code, giving ≈2–2.7× (§3.5). *Falsified if:* c ≥ 0.2 after CPU-specific measurement, or α < 0.6 on chat.

**H6b — Trained gates for 70–85% FFN sparsity on a 1–3B model.** SGA-Sparse reports 54.9 → 54.7 (1B, 75%) after ~30B training tokens [R]. Compute budget is substantial, and it exposes the union problem (H7).

### Tier 3 — pretraining-scale

**H10 — Lookup-parameter small model.** A 1–2B-active backbone plus a 1–3 GB DRAM table (Engram/PLE-style). Engram shows +3.0 MMLU, +5.0 BBH at equal active parameters on a 26.7B-total, 3.8B-active model [V]; no evidence at our scale or on CPU. Lookup costs bytes ≈ rows × row size per token (kilobytes, vs ~1 GB of matmul weights), but the cache-miss latency of random DRAM rows (~70–140 ns idle/loaded on Zen 2 [R]) must be hidden by issuing lookups early. Requires pretraining; out of reach without external compute.

### Compositions to evaluate once the pieces exist

Required R is 1.8–5× (§3.2). A stack that hits the low end for a ≈2 GB model (the range below is an uncertain judgement, not a forecast):

| Component | Plausible factor | Source of estimate |
|---|---|---|
| Move from stock to roofline kernels (H1) | 1.1–1.3× | §3.10, §4.1 |
| Sparse exact head (H5) | 1.1–1.25× | §3.8 |
| Activation sparsity 40–50% training-free (H6) | 1.2–1.5× | §3.7 and SpQt |
| Speculation on structured workloads (H3) | 1.5–2.5× | §3.5, §4.3 |
| **Product if independent** | **~2.2–6×** | |

The product is an **upper-bound fantasy**: the union effect (H7) couples the last two rows, and the head saving does not help if the draft already skips it. Treat any such number as a hypothesis to test, not an expectation.

---

## 8. Methodology for credible results

### 8.1 Definitions to fix up front

- **Speed metric:** steady-state decode tok/s, batch 1, excluding prompt processing, measured at fixed context lengths of 128, 2048 and 8192 tokens. Also report prefill tok/s separately, since interactive use is often prompt-heavy.
- **Bytes-per-token metric:** report (decode tok/s × weights file bytes) and, where possible, hardware-counter DRAM bytes per token. For sparse/MoE models, compute touched bytes from the access log.
- **Efficiency metric:** achieved GB/s ÷ E0.1 peak.
- **Sampling mode:** report greedy and temperature = 0.7 separately. Speculation is only strictly lossless under proper rejection sampling; the head pruning in H5 is exact only for greedy.

### 8.2 Measurement hygiene

- Clean boot, close background applications (only 4.27 GiB was free at inventory time), Ultimate Performance plan (already active), AC power, iGPU idle, fixed prompts and seeds.
- Pin threads to physical cores; sweep thread counts; record clocks over time to detect throttling. AMD µProf may provide Windows counters; verify availability before relying on it. A Linux dual-boot or live USB would give access to perf, which Windows lacks; this is an open decision (§11).
- ≥10 runs per configuration of ≥256 generated tokens; report median and interquartile range, plus the p95 per-token latency.
- Keep an unmodified llama.cpp (latest) and ik_llama.cpp as baselines and record their build flags and commit.

### 8.3 Quality protocol ("without sacrificing intelligence")

- **Reference:** fix a reference model and precision (e.g. the BF16/Q8_0 weights of the same model) *before* experiments. Changes of model (MoE, ternary) are compared on benchmark suites against a stated dense reference, not against themselves.
- **Distribution fidelity:** KL divergence vs the reference on a fixed held-out text set (llama-perplexity `--kl-divergence`), plus top-1 agreement.
- **Task suite:** a small battery covering knowledge (MMLU-style), math (GSM8K), instruction following (IFEval), code (HumanEval/MBPP), and a long-context retrieval check, each with enough items to resolve a ≤1-point difference (paired bootstrap, 95% intervals).
- **Lossless claims:** for speculative decoding, verify identical outputs under greedy decoding, and statistical equality of token distributions under sampling. Do not accept "lossless" because a paper says so (one source here, CLLM, is explicitly not lossless).
- **Acceptance rule (proposal):** a technique is "intelligence-preserving" if every task score is within 1 point (or within the 95% interval) of the reference and the KLD is no worse than the reference quantization we are replacing.

### 8.4 Reporting

Every claim in the final write-up should have: configuration, build/commit, numbers with intervals, and the tag from §0. Negative results get recorded.

---

## 9. Proposed sequence (no implementation yet)

1. **Phase 0 (≈days):** E0.1–E0.3. Gate: if peak bandwidth <35 GB/s, re-scope the target downward.
2. **Phase 1 (≈1–2 weeks):** H8 bake-off and H2 verification curve. Gate: if any candidate already reaches 40 tok/s at the quality threshold, spend the budget on quality and on beating 50.
3. **Phase 2:** H1 attribution (where do the lost 15–40% go?), H5 and H6 microbenchmarks on random data, H7 logging.
4. **Phase 3:** integrate what survives, run H3 across task types.
5. **Phase 4 (only if funded):** H9/H6b/H10 training experiments.

Each phase ends with a go/no-go decision against the falsification criteria above.

---

## 10. Risks and unknowns

- **Bandwidth ceiling unknown for Cezanne** (§2.3); H1's headroom depends on it.
- **Reference-quality drift:** the small-model field moves quickly (2026 models are listed here); a "reference" chosen now may be stale in months.
- **Preprint reliability:** several sources have abstract/table mismatches or were excluded (§12). Results from one author's single machine should be reproduced before building on them.
- **Training-based hypotheses need external compute** and their cost is not established by our sources.
- **Windows:** perf counters, large pages and thread tooling are weaker than on Linux; the memory pressure on a 16 GB machine with a 4 GB model is real.
- **Short context bias:** all targets are short-context. At 8k context the KV read can equal the weights (§3.9), so a 50 tok/s result at 512 tokens is not a 50 tok/s product.
- **Interaction effects (H7)** could make the composed stack worse than its best component.
- **Not surveyed:** MoE-specific speculative decoding literature, CPU-side KV-cache quantization performance, and AMD-specific uProf capabilities on Windows.

---

## 11. Decisions we need from you

1. **Quality baseline:** which dense model (and precision) defines "intelligence" for this project, and how much loss is acceptable (§8.3 proposes ≤1 point)? Without this, switching to a MoE or ternary model can't be judged.
2. **Model freedom:** is changing the model class (MoE, ternary, lookup-parameter) allowed, or must the base be a fixed dense 2–4 GB model? The dense-only version of the goal is, by §3, infeasible for chat-style workloads [J].
3. **Training budget:** is renting GPU time acceptable for Tier 2/3, or is the project inference-only on this PC?
4. **Environment:** Windows only, or may we use Linux (dual boot / live USB) for `perf` and cleaner measurement?
5. **Workload:** is 40–50 tok/s needed on chat, or also acceptable on code/structured generation (where speculation works best)? Greedy or sampled?
6. **Context length:** the target context (512 vs 8k) changes the byte budget materially.

---

## 12. Source quality notes

**Independently re-opened and confirmed [V]:**
- SmallThinker: Table 5, "PC (i9 14900K) 108.17 148.56 62.24 36.88", Q4_0; **CPU is an i9-14900K** (our first report said 14900); no thread count, RAM or context stated; no 2.24 GiB file size found; 1 GiB cap run gives 29.99 vs 2.66 tok/s. (arXiv 2507.20984)
- SpQt table (arXiv 2511.04477): numbers match; no CPU kernel evaluated.
- ik_llama.cpp BitNet wiki: numbers match; **the table does not name the CPU**.
- ZipNN: GPTQ/AWQ 85–91% of original size; "other quantized models using GGUF do not compress at all"; no model names given. (arXiv 2411.05239)
- LFM2 report: decode numbers match; laptop CPU, llama.cpp Q4_0, memory not stated. (arXiv 2511.23404)
- ML-SpecQD: numbers match; DDR5-7200 at 104 GB/s on Core Ultra 9 285K. (arXiv 2503.13565)
- Engram: Table 1 matches; the abstract's MMLU delta (+3.4) differs from the table's +3.0. (arXiv 2601.07372)
- MobileMoE: numbers match; weights listed on a Hugging Face collection; **license not stated**. (arXiv 2605.27358)
- Chips and Cheese: "just above 50 GB/s... 5950X equipped with DDR4-3600... just above 88% of theoretical".

**Excluded or down-weighted:**
- arXiv 2610.28671 (CPU speculative decoding, Xeon Gold 5218): internally inconsistent (35 ms/token ≈ 28 tok/s vs a 2.19 tok/s "autoregressive" baseline for the same model class), single author, no explanation of the baseline. **Not used as evidence.**
- arXiv 2608.23841 (roofline): self-contradictory balance figures. LOW.
- Self-reported READMEs and blogs (diffuse-cpp, MemDraft, inventivehq): marked LOW where cited.
- AI-generated review/estimate pages for 5600G tok/s: excluded.
- Sources that returned 403/timeouts (TweakTown, HotHardware, AnandTech, TechPowerUp, OpenBenchmarking, AMD ZenDNN blog, several PDFs) contribute nothing here.

**Known internal contradictions in sources we cite:**
- ParetoQ: text says the 600M ternary model scores 58.7, table says 55.5.
- Tequila: text says BitNet used 4T tokens; its Table 2 lists 100B.
- LaRoSA: abstract claims +1.77 over TEAL, table gives 1.23.
- EAGLE-3: GPU naming inconsistent across the paper.
- PARD: abstract 3.67×, Table 1 3.63×.
- FairyFuse: the bandwidth figures do not reconcile.
- EntroLLM's 1.39-bit uint4 claim vs ZipNN's "GGUF does not compress" (different formats; EntroLLM's quantization scheme probably costs quality).

---

## 13. Sources

All were opened by at least one research agent. Items marked † were re-opened in the verification pass.

**Hardware / memory**
- Chips and Cheese, Zen 4 part 2, memory subsystem †: https://chipsandcheese.com/p/amds-zen-4-part-2-memory-subsystem-and-conclusion
- Chips and Cheese, Zen 2 fabric/DRAM: https://old.chipsandcheese.com/?p=33218
- Chips and Cheese, caching/energy (5800U, 5950X L3): https://chipsandcheese.com/p/caching-energy-efficiency-data-mobile-and-avx-512
- AMD Hot Chips Zen 3 slides: https://www.slideshare.net/AMD/zen-3-amd-2nd-generation-7nm-x8664-microprocessor-core
- KitGuru 5700G review: https://www.kitguru.net/components/cpu/luke-hill/amd-ryzen-7-5700g-apu-zen-3-vega-8-review/all/1/
- uops.info (Zen 3 FMA / vpmaddubsw / vpmaddwd): https://uops.info/html-instr/VFMADD231PS_YMM_YMM_YMM.html
- Windows large pages: https://learn.microsoft.com/en-us/windows/win32/memory/large-page-support
- y-cruncher large pages: https://numberworld.org/y-cruncher/guides/pages.html
- llama.cpp 5700G anecdote: https://github.com/ggml-org/llama.cpp/discussions/3847
- Arm roofline: https://learn.arm.com/learning-paths/cross-platform/llm-decode-roofline/diagnose/

**Engines / kernels**
- llama.cpp repack PR: https://github.com/ggml-org/llama.cpp/pull/9921
- llama.cpp barrier/threading source: https://raw.githubusercontent.com/ggml-org/llama.cpp/master/ggml/src/ggml-cpu/ggml-cpu.c
- llama.cpp speculative docs: https://github.com/ggml-org/llama.cpp/blob/master/docs/speculative.md
- ik_llama.cpp: https://github.com/ikawrakow/ik_llama.cpp ; discussion 164: https://github.com/ikawrakow/ik_llama.cpp/discussions/164 ; BitNet comparison †: https://github.com/ikawrakow/ik_llama.cpp/wiki/July-2024:-BitNet-performance-comparison
- bitnet.cpp: https://arxiv.org/abs/2410.16144 ; T-MAC: https://arxiv.org/abs/2407.00088 ; Vec-LUT: https://arxiv.org/html/2512.06443v2 ; AVX2 AI-PC kernels: https://arxiv.org/html/2508.06753v1
- llama.cpp dual-EPYC analysis: https://github.com/ggml-org/llama.cpp/discussions/11733
- jart tinyBLAS: https://jart.dev/matmul/

**Quantization / compression**
- Mistral-7B KLD table: https://gist.github.com/Artefact2/b5f810600771265fc1e39442288e8ec9
- BitNet b1.58 2B4T: https://arxiv.org/html/2504.12285 ; TriLM/Spectra: https://arxiv.org/html/2407.12327 ; Tequila: https://arxiv.org/html/2509.23809v2 ; ParetoQ: https://arxiv.org/html/2502.02631v2
- AQLM: https://arxiv.org/html/2401.06118 ; QuIP#: https://arxiv.org/abs/2402.04396 ; QTIP: https://arxiv.org/html/2406.11235
- Scaling Laws for Precision: https://arxiv.org/abs/2411.04330 ; Low-bit favors undertrained LLMs: https://arxiv.org/abs/2411.17691
- Any-Precision LLM: https://arxiv.org/html/2402.10517 ; MatQuant: https://arxiv.org/html/2502.06786
- ZipNN †: https://arxiv.org/html/2411.05239v2 ; DFloat11: https://arxiv.org/abs/2504.11651
- FR-Spec: https://arxiv.org/abs/2502.14856 ; VocabTailor: https://arxiv.org/html/2508.15229v2 ; KIVI: https://arxiv.org/abs/2402.02750

**Speculative / parallel decoding**
- Leviathan et al.: https://arxiv.org/abs/2211.17192 ; Chen et al.: https://arxiv.org/abs/2302.01318
- EAGLE-2: https://arxiv.org/html/2406.16858 ; EAGLE-3: https://arxiv.org/html/2503.01840 ; Medusa: https://arxiv.org/abs/2401.10774 ; Hydra: https://arxiv.org/html/2402.05109
- Lookahead: https://arxiv.org/html/2402.02057 ; PLD: https://github.com/apoorvumang/prompt-lookup-decoding ; SuffixDecoding: https://arxiv.org/html/2411.04975 ; Token Recycling: https://arxiv.org/html/2408.08696
- LayerSkip: https://arxiv.org/html/2404.16710 ; Sequoia: https://arxiv.org/html/2402.12374 ; SpecInfer: https://arxiv.org/html/2305.09781 ; Spec-Bench: https://arxiv.org/html/2401.07851
- ML-SpecQD †: https://arxiv.org/html/2503.13565v1 ; QSpec: https://arxiv.org/html/2410.11305 ; DFlash: https://arxiv.org/html/2602.06036v1 ; PARD: https://arxiv.org/html/2504.18583
- Gemma-4 MTP (independent evaluation): https://arxiv.org/html/2609.35188 ; "Lossless but Not Free": https://arxiv.org/abs/2607.17283
- LLaDA: https://arxiv.org/html/2502.09992 ; Fast-dLLM: https://arxiv.org/html/2505.22618v2 ; BD3-LM: https://arxiv.org/html/2503.09573
- (Excluded) CPU Xeon speculative study: https://arxiv.org/html/2610.28671

**Sparsity / MoE / lookup parameters**
- TEAL: https://arxiv.org/html/2408.14690v3 ; LaRoSA: https://arxiv.org/html/2507.01299v2 ; Prox: https://arxiv.org/html/2607.27591 ; SGA-Sparse: https://arxiv.org/abs/2611.11223
- SpQt †: https://arxiv.org/abs/2511.04477 (HTML v2: https://arxiv.org/html/2511.04477v2)
- ProSparse: https://arxiv.org/abs/2402.13516 ; TurboSparse: https://arxiv.org/html/2406.05955 ; PowerInfer: https://arxiv.org/abs/2312.12456 ; PowerInfer-2: https://arxiv.org/abs/2406.06282 ; LLM in a flash: https://arxiv.org/abs/2312.11514
- SmallThinker †: https://arxiv.org/abs/2507.20984 ; LFM2 report †: https://arxiv.org/html/2511.23404v1 ; LFM2-8B-A1B: https://huggingface.co/LiquidAI/LFM2-8B-A1B ; MobileMoE †: https://arxiv.org/html/2605.27358v1 ; OLMoE: https://arxiv.org/abs/2409.02060 ; Granite-4.0-H-Tiny: https://huggingface.co/ibm-granite/granite-4.0-h-tiny
- Engram †: https://arxiv.org/html/2601.07372v1 ; SCONE: https://arxiv.org/html/2502.01637 ; Memory layers at scale: https://arxiv.org/html/2412.09764 ; Gemma 3n/4 model cards: https://huggingface.co/google/gemma-4-E4B-it
- Fiddler: https://arxiv.org/abs/2402.07033 ; MoE-Infinity: https://arxiv.org/abs/2401.14361 ; HOBBIT: https://arxiv.org/abs/2411.01433
- Model cards for head-size configs: https://huggingface.co/Qwen/Qwen3-1.7B/raw/main/config.json , https://huggingface.co/Qwen/Qwen3.5-2B , https://huggingface.co/Qwen/Qwen3.5-4B , https://huggingface.co/unsloth/Llama-3.2-1B/raw/main/config.json , https://huggingface.co/HuggingFaceTB/SmolLM3-3B/raw/main/config.json
- Minitron: https://arxiv.org/abs/2407.14679
