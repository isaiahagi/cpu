# exp_s1: speculation sweep on llama-server (two timing windows)

Asked by the main session on 2026-12-07 after S0 (`exp_b0/RESULTS.md`): on the code-rewrite prompt, ngram-simple sped decoding from 55.35 to 136.10 tok/s with the text unchanged. S1 asks which n-gram setting helps which kind of prompt, whether any setting is harmful, and whether the gain composes with the pruned head.

Labels: MEASURED, CALCULATED, CLAIMED, SOURCE-READ. Each window runs under a lock that says "TIMING". The main session gets "starts" and "ended" messages, and nobody runs anything in between.

## Fixed setup

- Program: the official b13024 `tools/llama.cpp-b13024/llama-server.exe` with the original Q4_0 file. Exception: the composition cells, below.
- Launch settings: `-t 4 -c 4096 -np 1 --host 127.0.0.1 --port 18089 --no-webui`, plus the setting's own arguments.
- `LLAMA_ARG_SPEC_TYPE` (set to `ngram-simple` at user level on this PC) is set in each launch's environment to the setting's type. The type is also passed as `--spec-type`; the "none" cells pass `--spec-type none`. The LLAMA_ and GGML_ variables each launch saw are recorded.
- Each launch:
  - waits for `/health`, then sends one short warm-up request (not counted);
  - sends the six prompts of `prompts.json` once each, in a random order, to `/v1/chat/completions` (`temperature 0`, `seed 42`, `max_tokens 256`, `cache_prompt false`).
- One request per prompt per launch, because ngram-mod's table persists across the requests of a slot (SOURCE-READ, `common/speculative.cpp`). A repeated prompt in one launch would draft from its own earlier answer.
- Recorded per request: `timings.predicted_per_second` (the value), `predicted_n`, `prompt_n`, `draft_n`, `draft_n_accepted`, and the text with its SHA256.
- Machine load is read before each launch. The server's log is stored per launch.

## Prompt types (`prompts.json`, written by `make_prompts.py`)

- code: S0's code rewrite, unchanged (rewrite given code with one variable renamed);
- refactor: rename six identifiers across two functions (less copying);
- luau: add a small feature to a given Roblox Luau script (partial copying);
- json_edit: change three values in a given JSON document;
- summary: summarize a given text, quoting three sentences (some copying);
- essay: S0's free essay, unchanged (control).

## Settings

What the knobs mean (SOURCE-READ, b13024 `common/ngram-map.cpp`, `common/speculative.cpp`):
- ngram-simple looks up the last n tokens (key) and drafts up to m following tokens (draft).
- ngram-map-k does the same with per-key statistics.
- ngram-mod chains a draft token by token from a hash of `n_match`-grams, up to `n_max`, and drops any draft shorter than `n_min`.

| setting | arguments |
|---|---|
| none | `--spec-type none` |
| sim_k{N}_d{M} | `--spec-type ngram-simple --spec-ngram-simple-size-n N --spec-ngram-simple-size-m M` |
| mapk_k{N}_d{M} | `--spec-type ngram-map-k --spec-ngram-map-k-size-n N --spec-ngram-map-k-size-m M` |
| mod_k{N}_d{X}_min{Y} | `--spec-type ngram-mod --spec-ngram-mod-n-match N --spec-ngram-mod-n-max X --spec-ngram-mod-n-min Y` |

`sim_k12_d48` is the PC's setting (b13024's ngram-simple defaults).

## Window S1a: screening (18 launches, one each)

- none, 3 launches.
- ngram-simple, 11 settings: key 4, 8 and 12 against draft 8, 16, 32 and 48, without k12_d8. ngram-simple never drafts when the draft length is below the key length (`copy_max < n_draft_min` returns no draft, SOURCE-READ), so k12_d8 would be none plus overhead.
- ngram-map-k, 2 settings: the default k12_d48, and k4_d16.
- ngram-mod, 2 settings: the default k24_d64_min48, and k16_d32_min4. `n_match` 16 is the smallest value that does not trigger the source's "poor quality" warning.

Order: 3 sub-blocks of 6 launches, each with one none launch and 5 of the 15 settings. The settings are shuffled and split by seed 2026120706, and the order inside each sub-block is random.

## Selection for window S1b (fixed now; run by `s1_window.py select` on S1a's data, before S1b)

- Reference text per prompt type: the screening none texts. If the three differ, that is reported, and any of them counts as unchanged.
- Eligible per prompt type: the settings whose screening text equals the reference.
- Picks: the two eligible settings with the highest screening tok/s for each prompt type.
- Confirmation set:
  - none;
  - sim_k12_d48 (always, the PC's setting);
  - at most 4 other picked settings, ranked by how many prompt types picked them, then by their best ratio over none. Picks dropped by the cap are reported.
- Composition setting: among the settings with unchanged text on all six prompt types, the one with the highest geometric mean ratio over none across the six.

## Window S1b: confirmation and composition (36 launches)

- Confirmation: the (at most) 6 confirmation settings, 4 launches each, one per block, 4 blocks.
- Composition, on the session2 v2 server (`session2/build/tiered2/bin/llama-server.exe`) with the pruned file `session2/models_prune/st-prune2-65536.gguf`:
  - p_on_none: pruned head on, `--spec-type none`;
  - p_on_best: pruned head on, the composition setting;
  - p_off_none: `LLAMA_PRUNED_HEAD=0`, `--spec-type none`;
  - p_off_best: `LLAMA_PRUNED_HEAD=0`, the composition setting.
  3 launches each, in blocks 0 to 2. `LLAMA_PRUNED_HEAD` is removed from every other launch's environment.
- Order: random inside each block (seed 2026120707).

## Rules (written before the data)

Per prompt type, in S1b against none (4 requests each):
- **Lever:** at least 10 percent faster than none, the 95% Welch interval of the difference excludes 0, and every text equals the none text.
- **Harmful:** slower than none with the interval excluding 0 and the ranges of the two cells not overlapping.
- Otherwise **neutral**.
A setting whose text differs from none on a prompt type is reported with the first differing character. It is not a lever for that type, whatever its speed.

**Composition**, per prompt type: text identity is p_on_best against p_on_none and p_off_best against p_off_none. The gains multiply if both hold:
- the speculation ratio with the pruned head on (p_on_best / p_on_none) is at least 0.9 times the ratio with it off (p_off_best / p_off_none);
- both texts are unchanged.
The pruned head's own ratio (p_on_none / p_off_none) is reported too.

Screening numbers are single requests. They choose what to confirm and are reported as screening only; no decision rests on them.

## Not done here

No quality runs, no downloads, no other programs. A launch that fails is recorded and the window goes on.
