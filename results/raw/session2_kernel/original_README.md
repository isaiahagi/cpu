# Exact sparse expert-up op for SmallThinker-4B-A0.6B in llama.cpp b13024 (milestone 1: exactness only)

Status: design, exactness rule and test plan written 2026-12-07 02:10 local, BEFORE any build or test run. No timing or speed measurement of any kind is part of this milestone.

## Idea (from `../exp_sparse/README.md`)
Each SmallThinker expert computes `down( ReLU(gate x) * (up x) )`. Where `gate x <= 0` the ReGLU output is exactly 0, so that neuron's up row does not need to be read. About 75% of expert neurons are off per token (MEASURED there). The replay benchmark there measured the plain (not repacked) Q4_0 layout; the expected gain is about 0.8 ms per token (CALCULATED there, not re-measured here).

## What the b13024 source says (checked before the design)
- `-ot ffn_up_exps=CPU` does NOT avoid the repack. `common/arg.cpp` (`parse_tensor_buffer_overrides`) only knows each device's default buffer type, so "CPU" means `ggml_backend_cpu_buffer_type()`. In `src/llama-model-loader.cpp` (`create_tensor`, override branch) an override to that type calls `select_weight_buft(..., buft_list_cpu)` ("when overriding to a CPU buffer, consider the extra buffer types"), which picks CPU_REPACK again. So a small loader change is needed.
- Custom op API exists: `ggml_custom_4d(ctx, type, ne0, ne1, ne2, ne3, args, n_args, fun, n_tasks, userdata)` with `fun(dst, ith, nth, userdata)`, called once per thread by `ggml_compute_forward_custom` (`ggml/src/ggml-cpu/ops.cpp`); `GGML_N_TASKS_MAX` uses all threads. A custom op gets no work buffer and has no barrier inside. The CPU backend's `supports_op` accepts a custom op that has a function.
- Plain Q4_0 MUL_MAT_ID (`ggml/src/ggml-cpu/ggml-cpu.c`): src1 is quantized with `type_traits_cpu[vec_dot_type].from_float` (Q8_0 for Q4_0; Q8_0 blocks of 32 values are independent, so whole-row and part-row quantization give the same bytes), then one `vec_dot(ne00, ..., nrc = 1)` per (weight row, token). The tiled path (`tiled/tiled.cpp`) does not take Q4_0. An id of -1 gives a zero row.
- ReGLU on the CPU (`ggml/src/ggml-cpu/vec.h`, `ggml_vec_reglu_f32`): `y = (gate > 0) ? gate * up : 0`. Where gate <= 0 the up value is never read, whatever it is.
- Repacked weights carry `tensor->extra` (`repack.cpp`, `init_tensor`); plain CPU tensors do not. The only CPU-side graph fusion is RMS_NORM + MUL, so the MoE nodes are not fused.

## Design
1. Loader: a new tensor flag `TENSOR_NO_REPACK` (`src/llama-model-loader.h`, `.cpp`). After the buffer type of a weight is chosen, if it is a CPU extra buffer type (CPU device, not host: repack, AMX, KleidiAI), the CPU device's plain buffer type is used instead. `src/models/smallthinker.cpp` sets this flag on `ffn_up_exps` when `LLAMA_SPARSE_UP` is not 0. Gate and down stay repacked.
2. Graph: `src/llama-graph.cpp`, `build_moe_ffn`, separate gate/up path. When `LLAMA_SPARSE_UP` is 1 or 2 and the layer qualifies (SmallThinker, ReLU gating, separate gate and up tensors, no biases, no weight or input scale, no Hadamard rotation and no LoRA on up, no MoE cache), gate is computed FIRST (stock MUL_MAT_ID), then `up = sparse_up(up_exps, x, gate, ids)`, a custom op. ReGLU, down, weighting and the expert sum are unchanged. If a layer does not qualify, the stock path runs (on the plain up weights) and a warning is logged once.
3. The op (CPU, any number of tokens): `up[j, k, t] = vec_dot(row j of expert ids[k, t], Q8_0(x[:, t]))` where `gate[j, k, t] > 0` (mode 1) or for every row (mode 2), else `0.0f`. The predicate is the same as ReGLU's. x is quantized with ggml's own `from_float` of the weight's `vec_dot_type`, and the dot product is ggml's own `vec_dot` (both from `ggml_get_type_traits_cpu`), as in the plain MUL_MAT_ID. So every computed element should equal the stock plain-layout value bit for bit (E0 below checks this), and no value depends on how the work is split over threads.
   - Work split: items in a fixed order (expert, row, token-slot pair). Every thread builds the same per-expert lists (a few thousand integers) and takes one contiguous range of items. Small calls (at most 32,768 items, so decode and batches up to about 10 tokens): the ranges hold equal numbers of ACTIVE items (exact count first). Larger calls: equal numbers of items. Each thread quantizes the x rows it needs into its own thread-local buffer (a custom op has no barrier to share one).
4. Switch `LLAMA_SPARSE_UP` (read once per process):
   - `0` or unset: stock graph, up repacked (same as the unpatched program).
   - `1`: sparse op, up in the plain layout.
   - `2`: the same op computing ALL rows (dense reference in the same layout), for E1.
   - `3`: stock MUL_MAT_ID on the plain (not repacked) up weights, for the extra check E0.

## Exactness rule (written before any test; followed as written)
Same patched binary for every run. Model `models/SmallThinker-4B-A0.6B-Instruct.Q4_0.gguf`, 8 threads.
- KL runs: `llama-perplexity -f models/variants/kld_text.txt -c 512 -b 512 --chunks 24 -t 8` (the setup of `benchmarks/phase3/kld_compare.py`), base logits files written to `out/` (not to `models/variants`).
- Greedy runs: `llama-completion -f prompt.txt -n 512 --temp 0 --seed 42 --ignore-eos -no-cnv --no-display-prompt -c 4096 -t 8`; the generated text is stdout.

Note on reading the KL output, known from the source before testing: `--kl-divergence-base` stores each token's log-probabilities as uint16 (scale and offset per token, `perplexity.cpp`, `log_softmax`). So even bit-identical logits are compared against a rounded copy, and the KL line of an identical run need not print exactly 0.000000 (and "same top" could in principle miss on a near-tie). Run P2 (mode 2 against its own base file) is the control that shows what bit-identical logits print.

**E1 (must pass): sparse (1) against dense in the same op (2).** All of:
- E1-KL: P3 (mode 1 against the mode-2 base) prints Mean KLD 0.000000 and Same top p 100.000 %, as the user's rule asks. Because of the uint16 note above, the check that decides is: every result line of P3 (the per-chunk table and the whole statistics block) is identical, character for character, to the same lines of the control P2. If the control itself does not print 0.000000 / 100.000 %, that is reported, and the character-identity with the control decides.
- E1-PPL: "Mean PPL(Q)" of P3 equals that of P2 in all printed digits, and the "Final estimate" PPL of the mode-1 base run P4 equals that of the mode-2 base run P1 in all printed digits (and every per-chunk value).
- E1-bin: the base logits files of mode 1 (P4) and mode 2 (P1) are byte-identical (SHA-256).
- E1-gen: the 512-token greedy texts of mode 1 (G2) and mode 2 (G1) are byte-identical.
- If any part fails: find out why before anything else. No rounding, no hiding.

**E2 (report, expected tiny): sparse (1) against the stock repacked path (0) of the same binary.** Reported: P6 (mode 1 against the mode-0 base): Mean KLD with its error, 99.9% and maximum KLD, Same top p, Mean PPL(Q) against the mode-0 PPL (base run P5 "Final estimate"); greedy G2 against G3: identical or the byte offset and text where they first differ. No pass/fail: the repacked kernel adds in a different order, so small differences are expected.

**E0 (extra, informative): dense op (2) against ggml's own plain MUL_MAT_ID (3).** P7 (mode 3 against the mode-2 base) result lines identical to the control P2, and G4 (mode 3) byte-identical to G1 (mode 2). If it holds, the op reproduces ggml's math bit for bit and every E2 difference comes from the repacked kernel. If it does not hold, it is reported and explained; E1 does not depend on it.

**E1-threads (extra):** G5 (mode 1 with 3 threads instead of 8, which moves every work-split boundary) byte-identical to G2. If it differs, mode 2 with 3 threads is run before any conclusion (ggml itself may not be thread-count invariant).

Smoke runs (32 tokens per mode) come first; they only check that the program runs and are not used for E0/E1/E2.

Amendment 02:20, after the first smoke runs and before any E run: `-lv 4` (log verbosity) is added to every command, because at the default verbosity libllama's INFO lines (the logged LLAMA_SPARSE_UP mode, which up op is in use, the model buffer sizes) are not printed. It changes no computation. The first smoke outputs are kept as `out/S*.prev1.*` (`run_tests.py` keeps the earlier outputs of any rerun step as `STEP.prevK.*`).

## Test plan (one heavy step at a time, BelowNormal priority, `TIMING_LOCK.txt` read before each step)
| step | program | LLAMA_SPARSE_UP | what |
|---|---|---|---|
| P1 | perplexity | 2 | base file `out/kld_base_m2.bin` |
| P2 | perplexity | 2 | control: against `kld_base_m2.bin` |
| P3 | perplexity | 1 | E1-KL, E1-PPL: against `kld_base_m2.bin` |
| P4 | perplexity | 1 | base file `out/kld_base_m1.bin` (E1-bin, E1-PPL) |
| P5 | perplexity | 0 | base file `out/kld_base_m0.bin` |
| P6 | perplexity | 1 | E2: against `kld_base_m0.bin` |
| P7 | perplexity | 3 | E0: against `kld_base_m2.bin` |
| G1 | completion | 2 | greedy 512 tokens |
| G2 | completion | 1 | greedy 512 tokens (E1-gen against G1) |
| G3 | completion | 0 | greedy 512 tokens (E2 against G2) |
| G4 | completion | 3 | greedy 512 tokens (E0 against G1) |
| G5 | completion | 1, 3 threads | E1-threads against G2 |

Each base file is about 1.86 GB (24 chunks x 255 tokens x 151,940 values x 2 bytes).

## Files
- `sparse_up.diff`: the change as a unified diff against the pristine b13024 source (paths relative to the source root, `git apply -p1`; the b13024 zip has CRLF line endings and so does the diff). Touches 5 files: `src/llama-graph.cpp`, `src/llama-graph.h`, `src/llama-model-loader.cpp`, `src/llama-model-loader.h`, `src/models/smallthinker.cpp`.
- `prepare_source.ps1`: copies `tools/src/llama.cpp-b13024` to `src/llama.cpp-b13024-sparse` and applies `sparse_up.diff` with `git apply` (no repository needed).
- `apply_sparse.py`: the same change made with anchored edits that must each match exactly once (this is how the copy here was made); `make_diff.py` wrote `sparse_up.diff` from that copy and checked that it applies to the pristine tree and reverses on the copy (`git apply --check`, no file changed).
- `build_sparse.ps1`: Ninja + MSVC, RelWithDebInfo, static, AVX2, CPU repack on (same configuration as `../exp_prune/build_pruned.ps1`), into `build/`.
- `run_tests.py`: runs the steps above, reads the lock before each, writes raw outputs to `out/` (`*.out` = stdout, `*.log` = stderr) and `out/results.json`.

## Results
Status 2026-12-07 about 02:30: E0, E1, E2 NOT RUN yet. After the smoke runs, every shell command was refused by the session's command-safety check ("no verdict", a transient service failure, 9 times in a row), so no further program could be started. Nothing below is an E result.

Smoke runs v1 (02:17, before the `-lv 4` amendment; raw `out/S0..S3.out/.log/.rc`, which a rerun keeps as `out/S*.prev1.*`): all four modes ran with exit code 0 and gave readable text (32 greedy tokens). MEASURED, smoke only (not E1/E2 evidence, 32 tokens, no mode line in the logs yet): the texts of modes 1, 2 and 3 read the same (compared by reading the files, not by hash); mode 0 (stock repacked up) differs from them after about 20 tokens ("In the heart of every modern computer ..." against "Imagine a world without computers ..."). Mode 0 against 1/2/3 is the E2 comparison, where small differences were expected; whether this is a near-tie flip or something larger is what P6 (KL) will show.

To run everything (one heavy step at a time, BelowNormal, lock read before each step), from the project root:
`.venv\Scripts\python.exe session2\kernel_sparse\run_tests.py S0 S1 S2 S3 G1 G2 G3 G4 G5 P1 P2 P3 P4 P5 P6 P7`
then read `out/results.json` (sections E1, E2, E0, E1_threads, evidence). If G5 differs from G2, also run step G6.

## Build (2026-12-07 02:12-02:17, BelowNormal, lock said NOT a timing run)
`build_sparse.ps1` built llama-bench, llama-perplexity, llama-completion and llama-server with exit code 0 (raw log `build/build_sparse.log`). No compiler warning points at a changed line (the warnings in the log are in unchanged files or MSVC headers).

Disclosure: the llama-server target has a build step "Provisioning UI assets" that, with the default `LLAMA_USE_PREBUILT_UI=ON` (top-level `CMakeLists.txt`), DOWNLOADED the prebuilt chat web UI archive (`dist.tar.gz`) from a Hugging Face bucket during the build (log lines `-- UI: downloading from ...`, `archive verified and extracted`, `embedded 295 assets`). It is embedded only in llama-server.exe; llama-perplexity and llama-completion do not use it. The same step is in the template build (`../build/build_pruned.log` shows the same lines). It was not intended; a future build can avoid it with `-DLLAMA_USE_PREBUILT_UI=OFF` (or by not building llama-server). That flag was NOT tried here, so its effect on the server build is untested.

## Not tested / known risks (to be completed after the tests)
- Speed is not measured in this milestone (no llama-bench, no tokens/s).
- Prompt processing with plain up weights: the batch path of the op calls `vec_dot` per (row, token) like ggml's plain MUL_MAT_ID, without the repacked GEMM kernels, so prompt processing is expected to be slower in modes 1 and 2 than in mode 0. Not measured.
- With mmap (the default load mode) the plain up weights are read from the mapped model file, while repacked weights live in an allocated buffer. This may matter for later timing; it does not change values.
- Per call, every thread rebuilds the same small per-expert lists and (for decode) counts the active rows itself, because a custom op has no barrier. Cost not measured.
- Each thread keeps a thread-local scratch (quantized x rows, pair lists). It grows to the largest batch seen (about 0.8 MB per thread at 512 tokens) and is not freed before the thread ends: bounded, not a leak.
- Batches above 32,768 items are split by item count, not by active count, so the threads' shares of real work can differ somewhat. Values do not depend on the split.
- Only SmallThinker uses the op (other architectures keep the stock path even with LLAMA_SPARSE_UP set). Not exercised: LoRA, MoE cache, ids of -1 (handled like MUL_MAT_ID, but never produced by this model's router).
- The zero written for an inactive row is never read by ReGLU (`gate <= 0` gives 0 whatever up is), so E1 cannot detect a missing zero write; it does detect any active row that is skipped or wrong.

## Extra check X1 (exploratory, no rule; purpose written 2026-12-07 04:03:57, BEFORE running it)
E2 came out larger than 'tiny' (sparse vs stock repacked: mean KL 0.005231, same top 96.683%). To see what a pure rounding-order change does to this model, X1 runs the stock repacked path (LLAMA_SPARSE_UP=0) with 3 threads against the 8-thread mode-0 base file out/kld_base_m0.bin (same binary, same weights layout; only the work split and so the summation order changes). Reported only; no verdict is attached and nothing above depends on it.

## Results E0/E1/E2 (written 2026-12-07 04:05:58 by the computer clock; run by the coordinating session under a 'NOT a timing run' lock, 03:52 to 04:05; raw out/*.out, out/*.log, out/results.json, run_tests_stdout.txt; rule = 'Exactness rule' above, written before any test)
All MEASURED. Model: the original Q4_0 file. llama-perplexity on the 12,288-token KL text (24 windows of 512, batch 512, 8 threads); greedy llama-completion 512 tokens on prompt.txt.
- **E1 PASS (sparse op, mode 1, against the dense op in the same layout, mode 2).** E1-KL: P3 prints Mean KLD -0.000000 and Same top p 100.000%, and all 63 result lines of P3 are identical, character for character, to the control P2 (dense against its own base, which prints the same; the -0.000000 and the maximum 0.000060 come from the 16-bit base file, as in the control). E1-PPL: Mean PPL(Q) 11.058955 in both; the base runs P4 (mode 1) and P1 (mode 2) give the same final estimate 11.0590 +/- 0.43655 and the same 24 chunk values. E1-bin: the base logits files of mode 1 and mode 2 are byte-identical. E1-gen: G2 = G1, byte-identical 2,580-byte texts (SHA256 c38a0d4e...8fdf).
- **E1-threads: the sparse op stays exact at 3 threads.** G5 (mode 1, 3 threads) differs from G2 (mode 1, 8 threads) from byte 1,278, so by the rule G6 (mode 2, 3 threads) was run: G6 = G5 byte for byte (2,597 bytes). The thread-count difference is in ggml's own computation (the dense op changes with the thread count too), not in the sparse op; at either thread count the sparse and dense ops give the same text.
- **E0 PASS (dense op, mode 2, against ggml's own MUL_MAT_ID on the plain up weights, mode 3).** P7 result lines identical to the control P2 (63 lines); G4 = G1 byte for byte. The op reproduces ggml's plain-path math bit for bit.
- **E2 (report): larger than 'tiny'.** Sparse op (mode 1) against the stock repacked path (mode 0) of the same binary: mean KL **0.005231 +- 0.000179**, median 0.001685, 99th percentile 0.0539, maximum 0.436, **same top 96.683 +- 0.229%**, RMS dp 1.685%. Own perplexity estimates: mode 1 11.0590, stock path 11.0251 (+0.31%, CALCULATED; the KL-mode ratio 1.00421 also contains the 16-bit base effect of about 1.0011). Greedy text: G2 differs from G3 (stock path) from byte 93. By E0, this difference is between ggml's plain and repacked Q4_0 paths for the up weights, not something the sparse op adds. Mode 0 is the stock program: its own estimate 11.0251 equals the pristine MSVC build's.
- **X1 (exploratory, purpose written before it ran): the stock repacked path at 3 threads against its own 8-thread base:** mean KL -0.000000, maximum 0.000061, same top 100.000%, PPL(Q) 11.025067 (raw out/X1.out). In this setting the stock path does not change with the work split, so the 0.0052 of E2 is not a work-split rounding effect: the plain and repacked paths compute different numbers here. Cause not investigated (candidates, not checked: how each path quantizes the activations to 8 bits, accumulation order inside the repacked kernel).
- **Meaning for milestone 2 (timing):** the sparse skip is exact against the dense plain-path op, but NOT against the stock program: against stock it carries a change of mean KL 0.0052 and same top 96.7% (more than the tiered head's 0.0042 / 99.49%). A speed claim for the sparse op must state that cost, or the op must reproduce the repacked kernel's numbers (work on the repacked layout). Decision for the main session before any timing.
- Disk: three base files of 1,859,794,772 bytes each in out/ (kld_base_m0/m1/m2.bin); can be deleted after review.

## Extra check V: which up op ran (purpose and rule written 2026-12-07 04:15:49, BEFORE running it)
Found while preparing the publish note: none of the E logs contains the patch's one-time lines (`llama_sparse_up_mode: LLAMA_SPARSE_UP = N (...)`, `build_moe_ffn: up of the MoE layers computed by the ... up op`, or either fallback warning), although `-lv 4` was added for them. Reason, from reading the b13024 source (not run): `common/fit.cpp` first loads the model and builds a graph to measure memory, and while it does so it turns libllama INFO and WARN lines into DEBUG lines (`common_fit_log_scope`, log level ERROR when verbosity < 5); `common/log.cpp` maps DEBUG to verbosity 5, which `-lv 4` does not print. The patch prints each line once per process (a static and `std::call_once`), and the first call happens inside that fit step, so the lines can never appear at `-lv 4`. Indirect evidence that mode 1 ran the sparse op is in the E logs (`llama_perf_context_print`, not a controlled timing): prompt processing of the 12,288 tokens took 41.5 s in mode 1 (P4) against 51.4 s in mode 2 (P1) and 51.5 s in mode 3 (P7); a mode 1 that fell back to MUL_MAT_ID would run mode 3's code.
Check V runs llama-completion with the E2-style arguments of G1 to G5 but `-n 8` and `-lv 5` (so the DEBUG lines print), once per mode 0, 1, 2, 3, under a lock that says NOT a timing run. Raw `out_check/V0..V3.out/.log`, `out_check/meta.json`.
Rule (written before running): PASS if (a) the V1 log shows `LLAMA_SPARSE_UP = 1 (sparse up op)` and `computed by the sparse up op`, (b) the V2 log shows `LLAMA_SPARSE_UP = 2 (dense up op)` and `computed by the dense up op`, (c) the V3 log shows `LLAMA_SPARSE_UP = 3` and no `computed by` line, (d) the V0 log shows `LLAMA_SPARSE_UP = 0 (stock)` and no `computed by` line, and (e) no log shows `does not qualify` or `MoE cache is in use`. If (a) or (e) fails for mode 1, E1 does not show what it claims and is reported as void. If only (b) fails, E1 compares the sparse op with ggml's plain MUL_MAT_ID instead of with the dense op, which is reported.

## Result of check V (written 2026-12-07 04:16:55; MEASURED; lock 'NOT a timing run' 04:16:06 to 04:16:18; raw out_check/V0..V3.out/.log, out_check/meta.json, extract out_check/V_lines.txt)
**PASS on all five points.** V1: `LLAMA_SPARSE_UP = 1 (sparse up op)` and `up of the MoE layers computed by the sparse up op`; V2: `LLAMA_SPARSE_UP = 2 (dense up op)` and `computed by the dense up op`; V3: `LLAMA_SPARSE_UP = 3 (stock MUL_MAT_ID, plain up weights)` and no op line; V0: `LLAMA_SPARSE_UP = 0 (stock)` and no op line; no log has a fallback warning. Exit code 0 in all four; same llama-completion binary as the E runs (SHA256 b70024e4...46c9, as in out/results.json). In every log these lines come before `common_fit_params: successfully fit params` (V1: lines 190 and 754, fit ends at line 1943), so they are printed during the fit step, which confirms why `-lv 4` hid them in the E runs. All four 8-token texts are the same (`## The Digital Memory Vault: How`). A first attempt at 04:15:57 started no program (the script gave Windows a relative program path it did not resolve; fixed to an absolute path, same arguments; its empty V0 files were overwritten). Environment: LLAMA_ARG_SPEC_TYPE=ngram-simple (user setting; llama-completion does not read it) and LLAMA_SPARSE_UP per step.
Meaning: the E runs used the same binary and the same switch, so mode 1 in E1 ran the sparse op and mode 2 the dense op, as the test plan says. This check is on the program's own log lines in fresh runs, not on the E runs themselves; the E-run evidence remains indirect (the prompt-processing times above).

## Note added 2026-12-07 04:20:57 (X1 command, log verbosity)
- X1 was not run through `run_tests.py`, so `steps.jsonl` has no line for it. Its command, from the session's console: `LLAMA_SPARSE_UP=0`, working folder `session2\kernel_sparse`, BelowNormal priority, `build\bin\llama-perplexity.exe -m ..\..\models\SmallThinker-4B-A0.6B-Instruct.Q4_0.gguf -f ..\..\models\variants\kld_text.txt -c 512 -b 512 --chunks 24 -t 3 --kl-divergence-base out\kld_base_m0.bin --kl-divergence`, stdout to `out\X1.out`, stderr to `out\X1.log`. It had no `-lv 4`, so its log is 6 lines; its exit code was printed to the console only (the result file is complete).
- The comment on `LOGV` in `run_tests.py` and the amendment of 02:20 say that `-lv 4` shows the mode and op lines. It does not (check V above): they are printed once, during the fit step, which hides them below verbosity 5. `run_tests.py` is left unchanged so that its SHA256 still matches the one in the session log; the `mode_logged` and `op_logged` fields of `out/results.json` are null for this reason, and `mean_kld`, `mean_ppl_q`, `mean_ppl_base` are null because its patterns expect one space after the `±` sign, while llama-perplexity prints three (`0.005231 ±   0.000179`). So `ppl_q_P3_vs_P2: equal: true` compares null with null and shows nothing; the equal perplexity of P3 and P2 rests on their 63 identical result lines, which include `Mean PPL(Q)`. The values cited above come from the raw `.out` files.
- The three base files were hashed at 04:07:44 (`out/kld_base_sha256.txt`) and then deleted (main session's approval). `kld_base_m0.bin` (mode 0, this binary) has the same SHA256 as `base_stock.bin` of the unmodified MSVC build (`../exp_tier/kld_bin_sha256.txt`): mode 0 is the stock program, byte for byte in its logits.
