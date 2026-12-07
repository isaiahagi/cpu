# exp_b0: one timing window, the built sparse up op (B0) and the server's n-gram setting (S0)

Asked by the main session on 2026-12-07 (decisions after `package_notes/NEXT_STEPS.md`). Part two of two; part one is `exp_nr_quant` (KL only).

The window runs under a lock that says "TIMING". I message the main session when it starts and when it ends, and run nothing in between; the main session stays silent too.

Labels: MEASURED, CALCULATED, CLAIMED, SOURCE-READ.

## B0 cells (llama-bench, original Q4_0 file)

Every launch is `llama-bench -p 0 -n 128 -r 3 -o json` with the thread count of its cell. Value = median of the 3 repeats, in generated tokens per second. Programs:
- SP: the sparse build, `session2/kernel_sparse/build/bin` (b13024 plus `sparse_up.diff`, MSVC);
- ST: the unmodified MSVC build, `session2/build/stock/bin`.

| cell | program | `LLAMA_SPARSE_UP` | threads | extra |
|---|---|---|---|---|
| b_m0_t4 | SP | 0 (stock path) | 4 | |
| b_m1_t4 | SP | 1 (sparse op) | 4 | |
| b_m2_t4 | SP | 2 (dense op) | 4 | |
| b_m0_t3 | SP | 0 | 3 | |
| b_m1_t3 | SP | 1 | 3 | |
| b_m2_t3 | SP | 2 | 3 | |
| b_m0nr_t4 | SP | 0 | 4 | `--repack 0` (all repackable weights plain) |
| b_st_t4 | ST | unset | 4 | (ties mode 0 to the unmodified build) |

`LLAMA_SPARSE_UP`, `LLAMA_PRUNED_HEAD` and `LLAMA_ARG_REPACK` are removed from every launch's environment, then `LLAMA_SPARSE_UP` is set as in the table. The LLAMA_ and GGML_ variables each launch saw are recorded.

## S0 cells (llama-server, original Q4_0 file)

- Program: the official b13024 release, `tools/llama.cpp-b13024/llama-server.exe` (what a user of this PC runs).
- Launch settings: `-t 4 -c 4096 -np 1 --host 127.0.0.1 --no-webui`, plus `--spec-type` with the cell's value. `LLAMA_ARG_SPEC_TYPE` is also set to that value in the launch environment. The user-level variable on this PC is `ngram-simple`, so the "none" cell overrides it twice.
- Cells:
  - s_none: `--spec-type none`;
  - s_simple: `ngram-simple`;
  - s_mod: `ngram-mod`.
  ngram-map-k is left out to keep S0 within about 10 minutes.
- In each launch, the runner waits for `/health`, sends one short warm-up request (not counted), then the three prompts below in a random order. Each prompt goes to `/v1/chat/completions` with `temperature 0`, `seed 42`, `max_tokens 256`, `cache_prompt false`.
- Recorded per request: `timings.predicted_per_second` (decode speed, the value), `predicted_n`, `draft_n`, `draft_n_accepted` (SOURCE-READ: `tools/server/server-common.cpp`, lines 164 to 166), and the text with its SHA256. The server's own log is stored per launch.
- Prompts (fixed now; `prompts.json`):
  - essay: a free short essay;
  - code: rewrite given Python code in full with one small change;
  - json: structured JSON output.

## Order

5 blocks.
- At the start of each block: one warm-up llama-bench launch per program (SP with mode 0, ST), not counted.
- Then all 8 B0 cells and all 3 S0 server launches, in one random order per block (seed 2026120705).
- `python -I b0_window.py plan` prints the order without running anything.

## Rules (written before the data)

**B0 decision** (gates the main session's 30-question tests in mode 1). B0 passes if all hold:
- b_m1_t4 is at least 0.40 ms per token faster than b_m0_t4 (CALCULATED from the means);
- the 95% Welch interval of the difference in tokens/s excludes 0;
- the ranges of the 5 launches do not overlap.

0.40 ms is about half of the replay's 0.762 ms, the least I consider worth a quality cost of KL 0.005231. If b_m1_t3 against b_m0_t3 passes while 4 threads do not, that is reported, but the decision stays with 4 threads.

**Reported, no rule:**
- m1 against m2: the skip's gain inside the op;
- m2 against m0: the plain layout's cost;
- m0nr against m0: what `--repack 0` costs in speed;
- m0 against ST: binary parity; expected equal;
- 3 against 4 threads for each mode.

**S0 decision** (main session's rule), for each prompt type: speculation counts as a lever if all hold:
- s_simple is at least 10 percent faster than s_none;
- the 95% Welch interval of the difference excludes 0;
- every s_simple text equals the s_none text of that prompt.

If s_simple is slower than s_none on a prompt type with the interval excluding 0, that is reported as a slowdown of the PC's default setting for that type. s_mod is reported the same way, with no decision.

Greedy speculative decoding verifies drafts in batches. A text difference can therefore come from batch arithmetic rather than a bug. Any difference is reported with its first differing character.

## Not done here

No quality runs, no downloads, nothing outside these cells. A cell that fails to launch is recorded and the window goes on without it; the failure is reported.
