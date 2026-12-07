# session2: n-gram self-speculation in llama-server (which setting helps which kind of prompt, and with the pruned head)

**Result: with n-gram self-speculation, the official b13024 `llama-server` writes about 2 to 2.5 times as many tokens per second on three of the six prompt types, whose answers copy long stretches of the prompt (MEASURED):**
- **112 to 139 tokens/s on the code prompt and the Luau prompt, against 56 to 57 without speculation. On both, the model did not make the requested change. It reproduced its input: the Python code unchanged up to the 256-token cap, and the Luau script byte for byte. These are pure-copy answers, the best case for drafting.**
- **121 to 122 tokens/s on a summary that quotes its text (ngram-mod only; ngram-simple changed this text).**

**Answers that make a requested change gained less (MEASURED):**
- **The one code-prompt answer that did make the requested rename (session2's v2 build, pruned head off) gained 1.15 times: 63.39 against 55.22 tokens/s, with 50 percent of drafts accepted.**
- **A JSON edit, which changes values and copies the rest, gained 1.3 to 1.5 times: 73 to 83 tokens/s against 56.**
- **On the refactor prompt, whose official answers made four of the six requested renames, speculation gained at most 7 percent and lost up to 38 percent (below).**
- **On the code and Luau prompts the official program made no edit, so its gain on those edits was not measured.**

**Elsewhere it does nothing or hurts (MEASURED):**
- **On a free essay nothing is drafted and nothing changes.**
- **On a rename-only refactor, the setting every `llama-server` on this PC uses unless told otherwise (ngram-simple, key 12, draft 48) is 5.8 percent slower. ngram-simple with key 8 and draft 48 is 38.4 percent slower.**
- **With the pruned output head (`results/session2_prune.md`) the gain mostly disappears, and on two prompts speculation made it slower.**

So the project's 100 tokens/s goal is reached here only for answers that copy long stretches of their context: two answers that echoed their input and one summary that quotes its text. It is not a general speed of the model, and not a measured speed for code editing. Ordinary chat was not measured here. In the project's 30-question runs on SmallThinker, 15 to 26 percent of written tokens came from accepted drafts (MEASURED in those runs, `results/raw/quality_draft_counts.json`), so question answering lies between the essay row and the copy rows.

Machine: Ryzen 7 5700G, 16 GB DDR4-3200, Windows 11, CPU only. Model: SmallThinker-4B-A0.6B Q4_0 (Q6_K output head), the original file `models/SmallThinker-4B-A0.6B-Instruct.Q4_0.gguf`. Program: the official b13024 release `tools/llama.cpp-b13024/llama-server.exe`, except the composition cells (session2's v2 build with the pruned file). Run on 2026-12-07: S0 at 05:28 to 05:39 (in the timing window of `results/session2_b0.md`), S1a at 05:49 to 05:58, S1b at 06:01 to 06:19.

Labels: MEASURED (run here, raw file named), CALCULATED (arithmetic from measured inputs), CLAIMED (someone else says so), SOURCE-READ (read in source code, nothing run).

## Five things to know before using these numbers

**1. What the speed counts.**
- The value is the server's own `timings.predicted_per_second`, as returned with each answer (MEASURED, `launches.jsonl`).
- Accepted draft tokens count as written tokens. In b13024 every token of an accepted draft adds to the count (SOURCE-READ, llama.cpp b13024 source, `tools/server/server-context.cpp` line 5024). The value is (tokens written − 1) divided by the generation time; the first token comes from the prompt pass and is not counted (SOURCE-READ, same source, `tools/server/server-common.h` lines 507 to 528). All 369 requests of S0 and S1 match this formula to rounding (CALCULATED from `predicted_n` and `predicted_ms`).
- Prompt processing is not included. The numbers are decode speed, not end-to-end time.
- Setup (MEASURED): one server slot, at most 256 tokens per answer, greedy (`temperature 0`), 4 threads, one prompt per prompt type, 4 requests per cell in S1b (3 in the composition cells, 5 in S0).
- The six prompts are narrow examples written for this test.
  - "code" means one Python prompt that asks for a one-variable rename (`total` to `running_sum`), not code in general.
  - "luau" means one Roblox script prompt that asks for a small feature (each player may collect at most 5 times).
  - On both, the official answers, with and without speculation, did not do the task: the code answer is the input code unchanged up to the 256-token cap, and the Luau answer is the input script byte for byte (MEASURED, `launches.jsonl`: the code prompt in S0 and S1, the Luau prompt in S1). The tables therefore label these rows "code prompt (the answer echoed the input)" and "Luau prompt (the answer echoed the script)".

**2. "Text unchanged" is a measured comparison, not a proof.**
- It means: the answer is byte-identical to the answer without speculation, from the same program and file, on the same prompt (MEASURED, text SHA256 in `launches.jsonl`).
- In exact arithmetic, greedy speculation cannot change the text: a drafted token is kept only if it is the token the model would have chosen anyway.
- In practice it did. Every ngram-simple setting changed the summary answer, in every request: 4 of 4 for each of the three S1b settings, and every screening request. The answers add " (120 words)" at character 985, where the answer without speculation ends (204 tokens against 198). So that gain is labelled "text changed", not a lever (MEASURED).
- On the official program, ngram-mod kept every text: both settings, 30 requests each (6 in screening, 24 in confirmation) (MEASURED). On session2's v2 build (MSVC) its defaults changed two texts, in 3 of 3 requests each (MEASURED). With the pruned head off, the summary gained the same " (120 words)" at character 985. With the head on, the Luau text changed from character 317. So keeping the text is not a property of ngram-mod.
- Why the text changes was not tested. A guess: the step that checks a draft computes several positions in one batch, and its rounding can differ from one-token decoding, which can flip a close choice. No probabilities were recorded, so whether character 985 is a close choice is itself not measured.

**3. Where it hurts (MEASURED, S1b, 4 requests per cell).**
- Refactor prompt (rename six identifiers), against 56.10 tokens/s without speculation:
  - ngram-simple, key 8, draft 48 (`sim_k8_d48`): 34.55 tokens/s, **−38.4 percent** (95 percent interval −40.5 to −36.3). It drafted 2,496 tokens and 12 percent were accepted.
  - ngram-simple, key 12, draft 48 (`sim_k12_d48`): 52.86 tokens/s, **−5.8 percent** (−8.3 to −3.2). 29 percent of drafted tokens were accepted.
- Both count as harmful by the rule (interval below zero, ranges not overlapping).
- `sim_k12_d48` is b13024's ngram-simple default. On this PC the user-level variable `LLAMA_ARG_SPEC_TYPE=ngram-simple` is set (`benchmarks/session2/README.md`, "Build notes"). So this setting is on in every `llama-server` run on this PC that does not pass `--spec-type`, including the project's own server runs, whose drafts `results/raw/quality_draft_counts.json` counts.

**4. With the pruned head, by prompt (MEASURED, S1b, v2 server, pruned file, ngram-mod defaults, 3 requests per cell).**
- **Luau:**
  - With the head on, speculation drafted 192 tokens and accepted 0.
  - The text changed against the head-on answer without speculation (from character 317).
  - 59.57 tokens/s against 65.80 without speculation.
- **JSON edit:**
  - With the head on, speculation fell to 51.55 tokens/s against 65.11 without it.
  - 87 of 666 drafted tokens were accepted (13 percent), against 54 percent with the head off.
- **Code:**
  - The best composition, 103.53 tokens/s, is below speculation alone on the original file with the official program: 138.49 with `sim_k12_d48` and 133.02 with the same ngram-mod setting.
  - Its drafts were accepted (87 percent), but the head-on code answer itself is wrong. It renamed the function `summarize_orders` to `summarize_order`, wrote the dictionary keys `"quantity"` and `"discount"` as `"Quantity"` and `"Discount"` (the code would raise a KeyError), and skipped the requested rename (the official answer did not make the rename either).
  - With and without speculation the head-on answers are the same, so the text check passed.
- **What is measured about the reason** (`check_kept.md`, official `llama-tokenize` and the pruned file's `pruned_head.ids`, MEASURED):
  - 10.3 percent of the Luau prompt's tokens and 13.3 percent of the official answer's tokens are outside the pruned file's 65,536 kept tokens. With the head on, the program cannot write those tokens.
  - Besides `Coins` and `FirstChild`, they include the tab-indented tokens `\tlocal` (5 times) and `\tlast` (2 times), so even correctly copied lines use tokens the pruned head cannot write. These two counts come from a post-hoc re-run of the same tokenization as `check_kept.md` (same tokenizer call and metadata), which lists only 8 example tokens per prompt.
- **Likely reason** (post-hoc check, not tested by restoring the tokens): the drafts copy the prompt's tokens, and a draft that holds a token the pruned head cannot write cannot be accepted, so the check costs time and returns little.

**5. What a user does.**
- Turn it on per server with `--spec-type ngram-simple` (or `ngram-mod`, `ngram-map-k`) on the command line, or for every server with the environment variable `LLAMA_ARG_SPEC_TYPE`. If both are set, the command line wins: all 71 server logs of this experiment show the server's warning that `--spec-type` overrides the variable (MEASURED).
- Turn it off with `--spec-type none`, or by clearing the variable.
- Ollama's bundled `llama-server` used the setting too, in one run (MEASURED from that run's log; Ollama's source was not read):
  - The project's log of an Ollama run, `results/proof/ollama-llama3.2-3b.log.txt`, shows Ollama starting its `llama-server.exe` without `--spec-type` (line 25).
  - That server then adds ngram-simple with key 12 and draft 48 (lines 196 to 198). That run, a 90-token answer to a short question, drafted nothing (line 247).
  - In b13024 the default is no speculation (SOURCE-READ, `common/common.h` line 395), so the variable is the likely source. Ollama's bundled server may be another version, and the run was not repeated with the variable cleared.
- A server tokens/s figure on a PC with this variable needs two things recorded with it: the prompt type and the speculation setting.

## Setting names

| short name | plain words | arguments |
|---|---|---|
| none | no speculation | `--spec-type none` |
| `sim_kN_dM` | ngram-simple, key length N tokens, draft length up to M tokens | `--spec-type ngram-simple --spec-ngram-simple-size-n N --spec-ngram-simple-size-m M` |
| `mapk_kN_dM` | ngram-map-k, key length N, draft length up to M | `--spec-type ngram-map-k --spec-ngram-map-k-size-n N --spec-ngram-map-k-size-m M` |
| `mod_kN_dX_minY` | ngram-mod, key length N, draft length up to X, drafts shorter than Y dropped | `--spec-type ngram-mod --spec-ngram-mod-n-match N --spec-ngram-mod-n-max X --spec-ngram-mod-n-min Y` |

- `sim_k12_d48` (ngram-simple, key 12, draft 48) is b13024's ngram-simple default and this PC's setting.
- `mod_k24_d64_min48` (ngram-mod, key 24, draft up to 64, at least 48) is b13024's ngram-mod default.

## Idea

`llama-server` can draft tokens without a second model, by copying from text it has already seen. It then checks the whole draft in one batch. The model computes every drafted position at once and keeps the drafted tokens up to the first one that differs from its own greedy choice. When the answer repeats long stretches of its context (code edits, rewrites, quotes), several tokens come out of one step. When it does not, the draft is rejected and the check costs time.

The three n-gram types in b13024 (SOURCE-READ, `common/ngram-map.cpp`, `common/speculative.cpp`):
- **ngram-simple** looks up the last N tokens (the key) in the text so far and copies up to M tokens that followed them (the draft). It drafts nothing when M < N.
- **ngram-map-k** does the same with per-key statistics.
- **ngram-mod** builds a draft token by token from a hash table of N-token keys, up to X tokens, and drops any draft shorter than Y. Its table persists across the requests of a server slot.

## S0: the first observation (MEASURED, raw `results/raw/session2_b0/`)

S0 ran in the timing window of `results/session2_b0.md`. Its launches and the window report are in `results/raw/session2_b0/` (`launches.jsonl`, `report_b020261207T052820.md`). Its 15 server logs are in `results/raw/session2_speculation/server_logs/` (names starting `b0`).

Rule (written before the data, `results/raw/session2_b0/original_README.md`): ngram-simple counts as a lever for a prompt type if all hold:
- it is at least 10 percent faster than none;
- the 95 percent Welch interval of the difference excludes 0;
- every text equals the none text.

5 requests per cell, one per launch, in the blocked and randomized window. The settings were b13024's defaults: ngram-simple, key 12, draft 48, and ngram-mod, key 24, draft 64, minimum 48.

| prompt | none | ngram-simple | ngram-mod | drafted / accepted (simple) | texts equal to none |
|---|---|---|---|---|---|
| essay | 60.54 (SD 1.01) | 59.66 (SD 1.81) | 59.25 (SD 2.65) | 0 / 0 | 5 of 5 (both types) |
| code prompt (the answer echoed the input) | 55.35 (SD 1.13) | **136.10** (SD 0.72) | 131.58 (SD 2.80) | 1,195 / 1,195 | 5 of 5 (both types) |
| JSON output | 59.44 (SD 1.02) | 59.07 (SD 1.13) | 58.49 (SD 1.93) | 0 / 0 | 5 of 5 (both types) |

The decisions:
- Code: LEVER, +145.9 percent (interval +143.3 to +148.5). All 15 code answers (5 per setting) are the input code unchanged up to the 256-token cap; the requested rename was not made.
- Essay: not a lever, −1.4 percent (−5.2 to +2.3).
- JSON output: not a lever, −0.6 percent (−3.3 to +2.0).

S1 asks which setting helps which kind of prompt, whether any setting is harmful, and whether the gain combines with the pruned head.

## S1 design (from the original README, `results/raw/session2_speculation/original_README.md`)

Fixed setup:
- `llama-server -t 4 -c 4096 -np 1 --host 127.0.0.1 --port 18089 --no-webui` plus the setting's arguments.
- `LLAMA_ARG_SPEC_TYPE` is set in each launch's environment to the setting's type, and the type is also passed as `--spec-type` (the none cells pass `--spec-type none`).
- Each launch waits for `/health` and sends one warm-up request, which is not counted. It then sends the six prompts once each, in random order, to `/v1/chat/completions` (`temperature 0`, `seed 42`, `max_tokens 256`, `cache_prompt false`). There is one request per prompt per launch, because ngram-mod's table persists across a slot's requests. The six prompts of a launch (and the warm-up) still share that table, so an ngram-mod request can draft from an earlier prompt of the same launch; their order is random per launch, which spreads this over the cells.
- Recorded per request: `timings.predicted_per_second` (the value), `predicted_n`, `predicted_ms`, `prompt_n`, `draft_n`, `draft_n_accepted`, and the text with its SHA256. The machine load is read before each launch, and the server's log is stored.

Prompt types (`benchmarks/session2/exp_s1/prompts.json`, written by `make_prompts.py`):
- code: S0's code prompt, unchanged (rewrite given Python code with one variable renamed; the official answers echoed the code instead);
- refactor: rename six identifiers across two Python functions (the official answers made four of them, the function and its three parameters, and kept the local variables `m` and `k`);
- luau: add a small feature to a given Roblox Luau server script (the official answers echoed the script instead);
- json_edit: change three values in a given JSON document;
- summary: summarize a given text and quote three sentences;
- essay: S0's free essay, unchanged (control).

**Window S1a, screening:** 18 launches, one each:
- none ×3;
- ngram-simple with keys 4, 8 and 12 against drafts 8, 16, 32 and 48, without key 12 with draft 8 (it can never draft);
- ngram-map-k at its default (key 12, draft 48) and at key 4, draft 16;
- ngram-mod at its default and at key 16, draft up to 32, minimum 4.

The launches ran in 3 sub-blocks of 6, each with one none.

**Selection for S1b** (fixed in the README before S1a, run by `s1_window.py select` before S1b):
- Per prompt type, take the two settings with the highest screening speed among those whose text equals the screening none text.
- Confirm none, `sim_k12_d48`, and at most 4 other picks, ranked by how many prompt types picked them, then by their best ratio over none.
- Composition setting: among the settings with unchanged text on all six types, the one with the highest geometric mean ratio over none.

**Window S1b, confirmation and composition:**
- The confirmation settings run 4 launches each, one per block.
- The composition cells run on session2's v2 server (b13024 plus `patches/llama-b13024-pruned-tiered-head-v2.patch`, MSVC) with the pruned file (65,536 kept tokens, list v2). Four cells, 3 launches each:
  - head on, none;
  - head on, composition setting;
  - head off (`LLAMA_PRUNED_HEAD=0`), none;
  - head off, composition setting.
- Order random inside each block.

## Rules (quoted from the original README; written before the data)

> Per prompt type, in S1b against none (4 requests each):
> - **Lever:** at least 10 percent faster than none, the 95% Welch interval of the difference excludes 0, and every text equals the none text.
> - **Harmful:** slower than none with the interval excluding 0 and the ranges of the two cells not overlapping.
> - Otherwise **neutral**.
> A setting whose text differs from none on a prompt type is reported with the first differing character. It is not a lever for that type, whatever its speed.
>
> **Composition**, per prompt type: text identity is p_on_best against p_on_none and p_off_best against p_off_none. The gains multiply if both hold:
> - the speculation ratio with the pruned head on (p_on_best / p_on_none) is at least 0.9 times the ratio with it off (p_off_best / p_off_none);
> - both texts are unchanged.
> The pruned head's own ratio (p_on_none / p_off_none) is reported too.
>
> Screening numbers are single requests. They choose what to confirm and are reported as screening only; no decision rests on them.

When the rules were written:
- The session log (not published) records the SHA256 of the README, `prompts.json`, `make_prompts.py` and `s1_window.py` at 05:49:12. The first S1a launch started at 05:49:23 (`launches.jsonl`).
- The published copies have the same SHA256 values: `a021389149abee80...`, `ec6f24094cc83a95...`, `b9579d6e8e249749...` and `89bcaa92939a41c4...` (full values in `benchmarks/session2/DISCLOSURES.md` item 30).
- `selection.json` was written at 06:00:26 (its own `written` field), and its SHA256 was logged at 06:00:41. The first S1b launch started at 06:01:07.
- The analysis scripts `analyze_s1.py` and `check_kept.py` were written after both windows. Nothing below rests on them except where they are named.

## Results

### Validity (MEASURED, raw `results/raw/session2_speculation/launches.jsonl`)

- Both windows ran under the project's lock ("TIMING"), which the runner removed at the end. The project's other session (which coordinates the project) got messages when each window started and ended, and nothing else ran in between. This rests on the two sessions' records; the load readings agree with it.
- 54 launches, 324 requests. No launch error, and every request returned timings.
- All 71 server logs of the experiment show the server's warning that the command-line `--spec-type` overrides `LLAMA_ARG_SPEC_TYPE`: the 54 measured logs, published, and the 17 from the smoke test, not published.
- No other LLAMA_ or GGML_ variable was set, apart from `LLAMA_PRUNED_HEAD=0` in the head-off cells.
- At the default log verbosity the server logs do not print whether the pruned head was on. Head on or off rests on the recorded environment, the speed (65 to 71 tokens/s with the head on against 55 to 60 off, without speculation) and the text differences.
- Machine load before launches:
  - S1a: median 11 percent. Launches 0, 7 and 15 began above 30 percent (45, 47 and 34). Screening only.
  - S1b: median 5 percent. Launch 0 began at 57 percent (`sim_k12_d16`), and launch 3's load was not read (`mod_k16_d32_min4`).
  - With both S1b launches left out, every decision stays the same (`results/raw/session2_speculation/analysis_s1.md`, section C).

### Screening and selection (S1a, single requests; `results/raw/session2_speculation/report_s1a20261207T054921.md`)

- Picks:
  - code and luau: `sim_k8_d48`, `sim_k12_d48`;
  - refactor: `sim_k12_d16`, `mod_k24_d64_min48`;
  - json_edit: `sim_k12_d16`, `sim_k4_d8`;
  - summary: `mod_k24_d64_min48`, `mod_k16_d32_min4`;
  - essay: `sim_k12_d16`, `sim_k8_d48`.
- Confirmed in S1b: none, `sim_k12_d48`, `sim_k8_d48`, `sim_k12_d16`, `mod_k24_d64_min48` and `mod_k16_d32_min4`. `sim_k4_d8` was dropped by the cap.
- Composition setting: `mod_k24_d64_min48`. In screening, only ngram-mod (both settings) and `mapk_k4_d16` kept the text on all six prompts.
- Seen in screening only:
  - every ngram-simple setting and `mapk_k12_d48` changed the summary text;
  - the four ngram-simple settings with key 4 also changed the essay text, from character 1088 ("address climate challenges" became "enhance their quality of life");
  - `sim_k4_d48` ran the refactor prompt at 23.6 tokens/s against about 55 (1,209 tokens drafted, 133 accepted);
  - `mapk_k12_d48` drafted nothing on the code prompt.

### Decisions (S1b, MEASURED, 4 requests per cell; `results/raw/session2_speculation/report_s1b20261207T060105.md`)

Mean tokens/s, then the difference over none in percent and the decision by the rule:

| prompt | none | ngram-simple k12 d48 (`sim_k12_d48`, this PC's setting) | ngram-simple k8 d48 (`sim_k8_d48`) | ngram-simple k12 d16 (`sim_k12_d16`) | ngram-mod k24 d64 min48 (`mod_k24_d64_min48`, default) | ngram-mod k16 d32 min4 (`mod_k16_d32_min4`) |
|---|---|---|---|---|---|---|
| code prompt (the answer echoed the input) | 56.54 | 138.49, +144.9% LEVER | 138.56, +145.0% LEVER | 112.44, +98.9% LEVER | 133.02, +135.2% LEVER | 126.77, +124.2% LEVER |
| refactor | 56.10 | 52.86, −5.8% HARMFUL | 34.55, −38.4% HARMFUL | 58.85, +4.9% neutral | 60.06, +7.1% neutral | 56.11, +0.0% neutral |
| Luau prompt (the answer echoed the script) | 57.17 | 131.37, +129.8% LEVER | 137.66, +140.8% LEVER | 113.80, +99.1% LEVER | 117.75, +106.0% LEVER | 117.16, +105.0% LEVER |
| json_edit | 56.27 | 82.72, +47.0% LEVER | 74.24, +31.9% LEVER | 82.90, +47.3% LEVER | 73.37, +30.4% LEVER | 73.42, +30.5% LEVER |
| summary | 56.69 | 127.73, text changed | 133.42, text changed | 112.46, text changed | 122.24, +115.6% LEVER | 121.20, +113.8% LEVER |
| essay | 59.70 | 59.07, −1.1% neutral | 59.69, −0.0% neutral | 57.83, −3.1% neutral | 60.60, +1.5% neutral | 59.74, +0.1% neutral |

- Every LEVER has a 95 percent interval whose lower end is at least +28 percent.
- The code and Luau levers are measured on answers that copy their input in full (point 1), the best case for drafting. They are not speeds of a real code edit.
- The two HARMFUL cells are described in point 3 above.
- On essay no setting drafted a token.
- Geometric mean ratio over none across the six prompt types (CALCULATED, `analysis_s1.md` section B):

  | setting | geometric mean | note |
  |---|---|---|
  | ngram-simple k12 d48 (`sim_k12_d48`) | 1.609 | changed the summary text; harmful on refactor |
  | ngram-mod k24 d64 min48 (`mod_k24_d64_min48`) | 1.567 | |
  | ngram-mod k16 d32 min4 (`mod_k16_d32_min4`) | 1.530 | |
  | ngram-simple k12 d16 (`sim_k12_d16`) | 1.508 | changed the summary text |
  | ngram-simple k8 d48 (`sim_k8_d48`) | 1.498 | changed the summary text; harmful on refactor |

- On these six prompts, b13024's ngram-mod default was a lever on four types and neutral on two. It was never harmful, and it kept every text on the official program.

### Composition with the pruned head (S1b, MEASURED, 3 requests per cell; v2 server, pruned file, ngram-mod k24 d64 min48)

| prompt | head off, none | head off, ngram-mod | head on, none | head on, ngram-mod | speculation ratio, head off | speculation ratio, head on | decision by the rule |
|---|---|---|---|---|---|---|---|
| code | 55.22 | 63.39 | 65.61 | 103.53 | 1.148 | 1.578 | gains multiply |
| refactor | 54.84 | 57.92 | 66.36 | 64.44 | 1.056 | 0.971 | gains multiply (speculation did almost nothing) |
| luau | 55.55 | 111.99 | 65.80 | 59.57 | 2.016 | 0.905 | no: text changed with the head on |
| json_edit | 55.27 | 68.68 | 65.11 | 51.55 | 1.243 | 0.792 | no: 0.792 < 0.9 × 1.243 |
| summary | 55.61 | 111.00 | 66.43 | 75.89 | 1.996 | 1.142 | no: text changed with the head off (" (120 words)") |
| essay | 59.59 | 60.09 | 70.83 | 71.26 | 1.008 | 1.006 | gains multiply (no drafts) |

- With the head off, the v2 build's code answer is the one code-prompt answer in the sweep that made the requested rename (speculation ratio 1.148). Its Luau answer echoed the script, as on the official program (ratio 2.016).

- The pruned head's own ratio (head on against off, no speculation) is 1.178 to 1.210 on the six prompts.
- By the rule the gains multiply on three types, but on two of them speculation did nothing.
- Descriptively, the pruned head with ngram-mod was slower than ngram-mod alone on the official program on four types (`analysis_s1.md` section E). These are different programs whose texts differ, so this is not a decision:

  | prompt | change | 95% interval |
  |---|---|---|
  | code | −22% | −25 to −20 |
  | luau | −49% | −55 to −44 |
  | json_edit | −30% | −31 to −29 |
  | summary | −38% | −41 to −35 |

  It was faster only where speculation does little: refactor +7 percent, essay +18 percent.

What the head-on answers wrote, against the head-off answers of the same program (MEASURED, post-hoc reading of `launches.jsonl`, `analysis_s1.md` section F; one prompt per type, 3 requests per cell). The pruned head miscopied identifiers on four prompts (Luau, the JSON edit and the two Python prompts) and changed the summary's wording:
- Luau: the script says `FindFirstChild("Coins")`. The head-on answer wrote `FindFirstChild("Coin")` without speculation and `FindFirstChild("playerstats")` with it. The head-on answer without speculation also:
  - indents with spaces instead of the script's tabs;
  - renames `getCoins` to `getCoinPlayer`, and then indexes the function (`getCoinPlayer[player]`) instead of calling it;
  - writes `script:FindFirstChild("pad")` for `script.Parent` and `hit:FindFirstChild("character")` for `hit.Parent`;
  - calls `Players:FindPlayerFromCharacter`, which is not a Roblox API (the script calls `Players:GetPlayerFromCharacter`);
  - drops the `PlayerRemoving` cleanup;
  - like the official answer, does not add the requested feature.
- JSON edit: the head-on answers renamed seven keys that the official and head-off answers copy exactly: `max_players` became `max_users`, `round_length_seconds` `round_duration`, `friendly_fire` `friendly`, `voice_chat` `voice`, `difficulty` `diff`, `bonus_per_capture` `capture` and `admins` `managers`. They also added a key, `"harbor_diff": "hard"`. This held in all 6 head-on requests.
- Python code prompt: `summarize_order` for `summarize_orders`, `"Quantity"` and `"Discount"` for the keys `"quantity"` and `"discount"`, and the requested rename of `total` not done (all 6 head-on requests; the official answer did not make the rename either).
- Python refactor: `monthly_payout` where the task asked for `monthly_payment`, and the second function `schedule` left out: 142 tokens against 247 (all 6 head-on requests).
- Summary: wording changed ("The librarians" became "The staff").
- On the JSON, Python and summary prompts the head-on answers are identical with and without speculation, so the rule's text check passed although the answers are wrong copies. Only on Luau did speculation change the head-on text.

The kept-set check (made after the windows; `check_kept.py`, raw `results/raw/session2_speculation/check_kept.md`; MEASURED with the official `llama-tokenize` and the pruned file's `pruned_head.ids`):

| prompt | prompt tokens outside the kept set | official answer tokens outside the kept set |
|---|---|---|
| code | 4 of 305 (1.3%) | 4 of 256 (1.6%) |
| refactor | 5 of 317 (1.6%) | 3 of 246 (1.2%) |
| luau | 26 of 253 (10.3%) | 26 of 196 (13.3%) |
| json_edit | 10 of 295 (3.4%) | 8 of 231 (3.5%) |
| summary | 3 of 226 (1.3%) | 2 of 197 (1.0%) |
| essay | 0 | 0 |

- Among them:
  - on luau: `Coins` (id 69602), `FirstChild` (id 85661), and the tab-indented `\tlocal` and `\tlast` (counted in a post-hoc re-run of the same tokenization; `check_kept.md` lists only 8 example tokens per prompt);
  - on json_edit: `_players`, `_fire` and `difficulty`;
  - on the code prompt: `_orders`, `quantity` and `discount`;
  - on the refactor: `_payment`.
- On the two Python prompts 1.2 to 1.6 percent of the tokens are outside.
- The membership is measured. That these tokens caused the miscopies and the rejected drafts is likely but was not tested by restoring the tokens (point 4).
- The miscopied identifiers and keys are a quality problem of the pruned head with or without speculation. The kept list was counted on English instructions, GSM8K, Python and llama.cpp sources (`results/session2_prune.md`). Python was one of them, so the miscopied names are identifiers that were rare in those four sources, not only names from other languages. That page now carries a note.

Also seen (MEASURED):
- With the head off, the v2 server (MSVC) answered the code and essay prompts differently from the official release (Clang). This is the known build difference (`benchmarks/session2/README.md`, "Build notes"), and the reason the composition rule compares within one program.
- Its code answer is the only code-prompt answer in the sweep that made the requested rename. Under ngram-mod it drew 50 percent draft acceptance and gained 1.15 times (63.39 tokens/s against 55.22). On the official program, whose answer echoed the input, the same setting gained 2.35 times (133.02 against 56.54).

## What this means

1. For answers that copy long stretches of the prompt, n-gram self-speculation in the official server is the largest speed lever measured in this project: 2 to 2.5 times the decode speed, above 100 tokens/s.
   - Here those were two answers that reproduced their input instead of making the requested change (the code and Luau prompts), which is the best case for drafting, and one summary that quotes its text.
   - Answers that made a requested change gained less: the one code-prompt answer that made the rename 1.15 times (session2's v2 build), the JSON edit 1.3 to 1.5 times, and the refactor (four of six renames made) between −38 and +7 percent.
   - On the code and Luau prompts the official program made no edit, so its gain on those edits was not measured.
2. For free text it does nothing. For edits that change many small things (the refactor) it can cost a little (−5.8 percent with this PC's setting) or a lot (−38.4 percent with key 8, draft 48).
3. On these six prompts, b13024's ngram-mod default behaved better than the PC's ngram-simple default. It was never harmful and kept every text on the official program (30 requests per setting), but on session2's v2 build it changed two texts (point 2). The PC's setting has a slightly higher geometric mean, but it changed one text and slowed one type. Changing the PC's setting is the owner's decision and was not done.
4. Server tokens/s figures on this PC depend on the prompt type and on `LLAMA_ARG_SPEC_TYPE`. Record both with any server measurement.
5. Do not combine the pruned head with copy-based speculation. On the copy-heavy prompts the pair was slower than speculation alone, and the pruned head itself miscopies identifiers and JSON keys outside its kept list, in Python as well as Luau and JSON.

## Not tested

- Real use: these are six prompts written for this test, one request each per launch. They span copy-heavy to free text, but they are not a sample of real requests.
- The requested code and Luau edits on the official program: on these two prompts the model reproduced its input instead of making the change. Speculation on a code-prompt answer that makes the rename was measured once, on session2's v2 build with the pruned head off (1.15 times).
- Longer answers (256-token cap), sampled output (greedy only), more than one slot, `cache_prompt true`, end-to-end time including prompt processing.
- Other thread counts (4 only), other programs, other models.
- Draft-model speculation (a second, smaller model): not tried.
- Why speculation changed the summary and essay texts (point 2), and why the head-on drafts were rejected (point 4).
- The tiered head (`results/session2_tier.md`), which keeps every token through its low-bit tail. It would not have the kept-set problem, but it was not run with speculation.

## Files

| package path | original | what |
|---|---|---|
| `benchmarks/session2/exp_s1/s1_window.py` | `exp_s1/s1_window.py` | runner: plan, smoke, screen (S1a), select, confirm (S1b), report |
| `benchmarks/session2/exp_s1/make_prompts.py` | `exp_s1/make_prompts.py` | writes `prompts.json` (copies S0's code, essay and warm-up prompts) |
| `benchmarks/session2/exp_s1/prompts.json` | `exp_s1/prompts.json` | the warm-up and the six prompts |
| `benchmarks/session2/exp_s1/analyze_s1.py` | `exp_s1/analyze_s1.py` | post-hoc description (text identity, geometric means, sensitivity, acceptance, absolute speeds, text differences) |
| `benchmarks/session2/exp_s1/check_kept.py` | `exp_s1/check_kept.py` | post-hoc kept-set check (official `llama-tokenize`, `pruned_head.ids`) |
| `benchmarks/session2/exp_b0/b0_window.py`, `prompts.json` | `exp_b0/` | the runner and prompts of the window that held S0 (`results/session2_b0.md`) |
| `results/raw/session2_speculation/` | `exp_s1/` | `original_README.md`, `launches.jsonl` (54 launches, 324 requests with texts), both reports, `selection.json`, `confirm_stdout.txt`, `analysis_s1.md`, `check_kept.md` |
| `results/raw/session2_speculation/server_logs/` | `exp_s1/server_logs/`, `exp_b0/server_logs/` | the server logs of the 54 measured S1 launches and the 15 S0 launches. Each holds one file path, the model file's, with the project folder shown as `<project>\` |
| `results/raw/session2_b0/` | `exp_b0/` | S0's launches and the window report (shared with B0) |

## How to reproduce

Set up the folder layout first (`benchmarks/session2/README.md`). Inputs:
- the original file;
- for the composition cells, the pruned file `session2/models_prune/st-prune2-65536.gguf` (`tools/gguf_add_pruned_head.py` with `results/raw/session2_prune/keep2_65536.txt`, see `results/session2_prune.md`) and the v2 server from `benchmarks/session2/exp_tier/build_tiered2.ps1` (builds to `session2/build/tiered2`).

Keep the PC idle during the windows (about 10 and 19 minutes). The runners take and delete the project's `TIMING_LOCK.txt`.

```powershell
# from the project root; any Python 3 (the runs used Python 3.13; standard library only)
python -I session2\exp_s1\make_prompts.py session2
python -I session2\exp_s1\s1_window.py plan
python -I session2\exp_s1\s1_window.py smoke
python -I session2\exp_s1\s1_window.py screen                  # S1a, prints its run id
python -I session2\exp_s1\s1_window.py select <S1a run id>     # writes selection.json
python -I session2\exp_s1\s1_window.py confirm                 # S1b
python -I session2\exp_s1\analyze_s1.py <S1a run id> <S1b run id>
python -I session2\exp_s1\check_kept.py <S1b run id>
```
